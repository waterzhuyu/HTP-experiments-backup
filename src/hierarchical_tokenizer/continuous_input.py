"""Matched-position quantized-vector versus pre-quantization residual inputs."""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from .language_model import chat_prompt_ids
from .understanding import type_prompt


def residual_views(latent,layer_vectors):
    q=torch.stack(layer_vectors,dim=1)
    previous=torch.cat([torch.zeros_like(q[:,:1]),q.cumsum(1)[:,:-1]],dim=1)
    return q,latent[:,None,:]-previous


def fit_normalization(train_features):
    # Identical statistics for both arms; no validation features enter the fit.
    q=np.concatenate([r['quantized'] for r in train_features],axis=0).astype(np.float64)
    r=np.concatenate([r['residual'] for r in train_features],axis=0).astype(np.float64)
    pooled=np.concatenate([q,r],axis=0);mean=pooled.mean(0)
    rms=np.sqrt(((pooled-mean)**2).mean(axis=(0,2)))
    if not np.isfinite(rms).all() or np.any(rms<1e-8):raise ValueError('Degenerate feature normalization')
    return dict(mean=mean.astype(np.float32),rms=rms.astype(np.float32))


def normalized_vectors(feature,normalization,kind):
    if kind not in {'quantized','residual'}:raise ValueError(kind)
    values=(feature[kind]-normalization['mean'])/normalization['rms'][None,:,None]
    return torch.as_tensor(values.reshape(-1,64),dtype=torch.float32)


def make_projector(hidden_size,seed=31042):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        projector=nn.Linear(64,hidden_size,bias=False)
        nn.init.normal_(projector.weight,mean=0.,std=.02/8.)
    return projector


def pattern_positions(input_ids,labels,token_ids,codes,prefixes):
    if input_ids.ndim!=2 or input_ids.shape[0]!=1:raise ValueError('Continuous input expects microbatch1')
    pattern_ids={value for token,value in token_ids.items() if any(token.startswith('<'+p+'_') for p in prefixes)}
    actual=input_ids[0].tolist();positions=[i for i,t in enumerate(actual) if t in pattern_ids]
    expected=[token_ids[f'<{prefix}_{int(code)}>'] for row in codes for prefix,code in zip(prefixes,row,strict=True)]
    if [actual[i] for i in positions]!=expected:raise ValueError('Pattern positions/codes do not align')
    if labels is not None and any(int(labels[0,i])!=-100 for i in positions):
        raise ValueError('Continuous vectors must never enter supervised answer positions')
    return torch.tensor(positions,device=input_ids.device,dtype=torch.long)


def continuous_forward(model,batch,feature,normalization,kind,token_ids,prefixes):
    positions=pattern_positions(batch['input_ids'],batch.get('labels'),token_ids,feature['codes'],prefixes)
    vectors=normalized_vectors(feature,normalization,kind).to(batch['input_ids'].device)
    embeds=model.get_input_embeddings()(batch['input_ids'])
    projected=model.continuous_projector(vectors).to(embeds.dtype)
    if len(projected)!=len(positions):raise ValueError('Continuous vector count differs')
    embeds=embeds.index_copy(1,positions,projected[None])
    return model(inputs_embeds=embeds,**{k:v for k,v in batch.items() if k!='input_ids'})


@torch.no_grad()
def continuous_nll(model,rows,features,normalization,kind,ids,prefixes,pad):
    from .language_codec import pad_supervised
    model.eval();loss=0.;tokens=0
    for row,feature in zip(rows,features,strict=True):
        batch={k:v.cuda() for k,v in pad_supervised([row],pad).items()}
        count=int((batch['labels'][:,1:]!=-100).sum())
        loss+=float(continuous_forward(model,batch,feature,normalization,kind,ids,prefixes).loss)*count;tokens+=count
    return dict(answer_token_nll=loss/tokens,answer_tokens=tokens,samples=len(rows))


@torch.no_grad()
def evaluate_continuous_type(model,tokenizer,train_rows,val_rows,features,normalization,kind,ids,prefixes):
    model.eval();classes,counts=np.unique([int(r['condition']['trip_type']) for r in train_rows],return_counts=True)
    candidates=[tokenizer.encode(str(int(c)),add_special_tokens=False) for c in classes]
    if any(len(v)!=1 for v in candidates):raise ValueError('Numeric class is not atomic')
    candidates=torch.tensor([v[0] for v in candidates],device=next(model.parameters()).device)
    prediction=[];target=[]
    for row,feature in zip(val_rows,features,strict=True):
        if row['index']!=feature['index']:raise ValueError('Trip index mismatch')
        x=torch.tensor([chat_prompt_ids(tokenizer,type_prompt(row))],device=candidates.device)
        logits=continuous_forward(model,dict(input_ids=x,attention_mask=torch.ones_like(x)),feature,normalization,kind,ids,prefixes).logits[0,-1,candidates]
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite logits')
        prediction.append(int(classes[int(logits.argmax())]));target.append(int(row['condition']['trip_type']))
    def scores(pred):
        return dict(macro_f1=float(f1_score(target,pred,average='macro',zero_division=0)),
            accuracy=float(accuracy_score(target,pred)),balanced_accuracy=float(balanced_accuracy_score(target,pred)))
    return dict(scores=scores(prediction),train_majority=scores([int(classes[counts.argmax()])]*len(target)),
        samples=len(target),train_classes=classes.tolist(),train_class_counts=counts.tolist(),
        validation_class_counts={int(c):int(n) for c,n in zip(*np.unique(target,return_counts=True),strict=True)},
        validation_unseen_class_count=int(sum(y not in classes for y in target)),
        inference='Full observed U trajectory; only prompt pattern positions replaced; TRAIN numeric candidates; type absent from prompt',
        continuous_input=kind),prediction,target
