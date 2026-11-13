"""CPU linear/2-layer classification probes, with TRAIN-only fitting.

Component only: no real-data launcher and no H1 conclusion. The formal runner
must establish the stage0 gate, verified features and independently frozen task
labels. Prefix, retrieval, teachers and regression are separate interfaces.
"""
from dataclasses import dataclass,asdict
import hashlib
import math

import numpy as np
import torch
from torch import nn

from .h1_features import FULL_TRIP_TASKS


def integer_vector(values,name):
    a=np.asarray(values)
    if (a.ndim!=1 or not len(a) or a.dtype.kind not in 'iu' or np.any(a<0)
        or np.any(a>np.iinfo(np.int64).max)):
        raise ValueError(name+' must be a nonempty nonnegative integer vector')
    return a.astype(np.int64,copy=True)


def align_labels(feature_ids,label_ids,labels):
    ids=integer_vector(feature_ids,'feature IDs');target_ids=integer_vector(label_ids,'label IDs')
    y=integer_vector(labels,'class labels')
    if len(y)!=len(target_ids) or len(np.unique(ids))!=len(ids) or len(np.unique(target_ids))!=len(target_ids):
        raise ValueError('Duplicate or mismatched sample identities')
    if set(ids.tolist())!=set(target_ids.tolist()):raise ValueError('Feature/label IDs differ; no silent intersection')
    lookup=dict(zip(target_ids.tolist(),y.tolist(),strict=True))
    return np.asarray([lookup[i] for i in ids],dtype=np.int64)


@dataclass
class ProbeSplit:
    role: str
    task: str
    view: str
    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def validate(self):
        if self.role not in ('train','validation','test'):raise ValueError('Unknown split role')
        if self.task not in FULL_TRIP_TASKS or self.view!='full_native':
            raise ValueError('This interface only supports full-native classification tasks')
        ids=integer_vector(self.ids,'trip IDs');y=integer_vector(self.y,'labels');x=np.asarray(self.x)
        if len(np.unique(ids))!=len(ids) or len(y)!=len(ids):raise ValueError('Invalid split identity/target population')
        if x.ndim!=2 or x.shape[0]!=len(ids) or x.shape[1]<1 or x.dtype.kind!='f' or not np.isfinite(x).all():
            raise ValueError('Feature matrix must be finite floating point and match IDs')
        return self


def classification_split(feature_result,feature_name,label_ids,labels):
    """Join independent label rows by exact trip ID, never by row position."""
    p=feature_result['provenance']
    if p.get('kind')!='verified_full_native_rq_features':raise ValueError('Use the authenticated feature loader')
    ids=integer_vector(feature_result['traj_ids'],'trip IDs')
    split=ProbeSplit(p['split'],p['task'],p['view'],ids,
        np.asarray(feature_result['features'][feature_name]).copy(),align_labels(ids,label_ids,labels))
    if p['samples']!=len(ids):raise ValueError('Feature provenance population differs')
    return split.validate()


@dataclass(frozen=True)
class ProbeConfig:
    seed: int=42
    epochs: int=50
    batch_size: int=1024
    learning_rate: float=1e-3
    weight_decay: float=1e-4
    hidden: int=128
    max_grad_norm: float=1.0

    def validate(self):
        if self.seed!=42:raise ValueError('Current protocol is single seed42')
        if any(type(x) is not int or x<1 for x in [self.epochs,self.batch_size,self.hidden]):
            raise ValueError('Positive integer probe budgets required')
        if any(not math.isfinite(x) for x in [self.learning_rate,self.weight_decay,self.max_grad_norm]):
            raise ValueError('Nonfinite optimizer configuration')
        if self.learning_rate<=0 or self.weight_decay<0 or self.max_grad_norm<=0:
            raise ValueError('Invalid optimizer configuration')


def class_indices(labels,classes):
    classes=integer_vector(classes,'declared classes')
    if len(classes)<2 or len(np.unique(classes))!=len(classes):raise ValueError('Declare at least two unique classes')
    y=integer_vector(labels,'labels');lookup={c:i for i,c in enumerate(classes)}
    if any(v not in lookup for v in y):raise ValueError('Label outside frozen class ontology')
    return np.asarray([lookup[v] for v in y],dtype=np.int64)


def classification_metrics(logits,labels,classes):
    """Fixed-class macro-F1; absent classes contribute zero, never disappear."""
    scores=np.asarray(logits);classes=integer_vector(classes,'classes');target=class_indices(labels,classes)
    if scores.shape!=(len(target),len(classes)) or not np.isfinite(scores).all():
        raise ValueError('Invalid prediction shape/values')
    # Stable ties follow declared class order, identical for all feature groups.
    rank=np.argsort(-scores,axis=1,kind='stable');pred=rank[:,0]
    confusion=np.zeros((len(classes),len(classes)),dtype=np.int64)
    np.add.at(confusion,(target,pred),1)
    tp=np.diag(confusion);denominator=confusion.sum(0)+confusion.sum(1)
    f1=np.divide(2*tp,denominator,out=np.zeros(len(classes),dtype=np.float64),where=denominator>0)
    return dict(samples=len(target),class_ids=classes.tolist(),accuracy=float(np.mean(pred==target)),
        macro_f1=float(f1.mean()),per_class_f1=f1.tolist(),confusion_matrix=confusion.tolist(),
        support=confusion.sum(1).tolist(),accuracy_at_5=float(np.mean(np.any(rank[:,:min(5,len(classes))]==target[:,None],axis=1))),
        top5_k=min(5,len(classes)),tie_rule='Stable declared class order',
        f1_rule='Unweighted mean across all predeclared classes; zero denominator ->0; no class or sample dropping.')


def standardize(x,mean,scale):
    values=np.asarray(x)
    if values.ndim!=2 or values.shape[1]!=len(mean) or values.dtype.kind!='f' or not np.isfinite(values).all():
        raise ValueError('Feature dimensionality or values changed')
    transformed=((values.astype(np.float64)-mean)/scale).astype(np.float32)
    if not np.isfinite(transformed).all():raise ValueError('Nonfinite standardized features')
    return torch.from_numpy(transformed)


@dataclass
class FittedProbe:
    model: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    classes: np.ndarray
    task: str
    metadata: dict

    def predict(self,features,batch_size=8192):
        if type(batch_size) is not int or batch_size<1:raise ValueError('Positive integer prediction batch required')
        x=standardize(features,self.mean,self.scale)
        if not len(x):raise ValueError('Empty prediction population')
        self.model.eval()
        with torch.no_grad():return torch.cat([self.model(b) for b in x.split(batch_size)]).numpy()


def fit_classifier(train,validation,*,classes,kind,config=ProbeConfig()):
    """Fit on TRAIN, select on VAL; no TEST argument or TEST-based decision.

    Ontology is provided by the task protocol, not inferred from VAL/TEST.
    Both heads use the same optimizer, epoch budget, TRAIN standardizer and
    per-epoch shuffle seed. Earliest epoch wins an exact VAL macro-F1 tie.
    """
    config.validate();train.validate();validation.validate()
    if train.role!='train' or validation.role!='validation':raise ValueError('Fit requires TRAIN and VALIDATION roles only')
    if train.task!=validation.task or train.view!=validation.view:raise ValueError('Task/view mismatch')
    if train.x.shape[1]!=validation.x.shape[1]:raise ValueError('Feature dimension mismatch')
    if len(np.intersect1d(train.ids,validation.ids)):raise ValueError('TRAIN/VAL trip overlap')
    classes=integer_vector(classes,'classes');y=class_indices(train.y,classes);class_indices(validation.y,classes)
    if kind not in ('linear','mlp'):raise ValueError('Unknown probe kind')
    mean=np.asarray(train.x,dtype=np.float64).mean(0)
    scale=np.asarray(train.x,dtype=np.float64).std(0,ddof=0);scale[scale==0]=1.
    x=standardize(train.x,mean,scale);vx=standardize(validation.x,mean,scale);y=torch.from_numpy(y)
    old_deterministic=torch.are_deterministic_algorithms_enabled()
    old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            width=x.shape[1]
            linear=lambda a,b:nn.Linear(a,b,device='cpu',dtype=torch.float32)
            model=(linear(width,len(classes)) if kind=='linear' else
                nn.Sequential(linear(width,config.hidden),nn.ReLU(),linear(config.hidden,len(classes))))
            optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay,
                betas=(.9,.999),eps=1e-8)
            generator=torch.Generator(device='cpu').manual_seed(config.seed)
            best=None;best_score=-math.inf;best_epoch=None;history=[];total_steps=0
            for epoch in range(1,config.epochs+1):
                order=torch.randperm(len(x),generator=generator);model.train();loss_sum=0.
                for idx in order.split(config.batch_size):
                    optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x[idx]),y[idx])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite probe training loss')
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm,error_if_nonfinite=True)
                    optimizer.step();loss_sum+=float(loss.detach())*len(idx);total_steps+=1
                model.eval()
                with torch.no_grad():scores=torch.cat([model(b) for b in vx.split(config.batch_size)]).numpy()
                metrics=classification_metrics(scores,validation.y,classes)
                order_ids=np.asarray(train.ids,dtype='<i8')[order.numpy()]
                history.append(dict(epoch=epoch,train_loss=loss_sum/len(x),validation=metrics,
                    train_examples=len(order),optimizer_steps=total_steps,
                    train_order_sha256=hashlib.sha256(order_ids.tobytes()).hexdigest()))
                if metrics['macro_f1']>best_score:
                    best_score=metrics['macro_f1'];best_epoch=epoch
                    best={key:value.detach().clone() for key,value in model.state_dict().items()}
            model.load_state_dict(best);model.eval()
    finally:torch.use_deterministic_algorithms(old_deterministic,warn_only=old_warn)
    return FittedProbe(model,mean,scale,classes,train.task,
        dict(kind=kind,config=asdict(config),device='cpu',class_ids=classes.tolist(),
            train_class_counts=np.bincount(y.numpy(),minlength=len(classes)).tolist(),
            train_rows=len(x),validation_rows=len(vx),input_dimension=x.shape[1],
            trainable_parameters=sum(p.numel() for p in model.parameters()),
            best_epoch=best_epoch,best_validation_macro_f1=best_score,epochs_executed=config.epochs,
            optimizer_steps=total_steps,examples_seen=len(x)*config.epochs,history=history,
            standardization='TRAIN mean/population std per dimension; zero-std scale1; FP64 statistics, FP32 probe tensors',
            loss='Unweighted mean cross entropy per minibatch; no class weights, resampling or auxiliary loss',
            selection='Maximum fixed-class VAL macro-F1; earliest epoch on ties; all scheduled epochs run; TEST never consulted',
            limitation='Full-native classification component only, not an H1 result or two-city stage0 gate.'))
