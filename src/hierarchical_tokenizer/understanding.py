"""Trip-type task for the first fixed-budget H4 interference pilot.

The generation corpus contains trip_type as an allowed G condition. The U
prompt must be reconstructed from an explicit allowlist and must never reuse
the generation prompt, which would directly expose its answer.
"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from .language_codec import supervised_sequence
from .language_model import chat_prompt_ids


def type_prompt(row):
    c=row['condition']
    return ('Infer the trip type from the observed trajectory. Output only the numeric class.\n'
        f"City: {c['city']}\nDeparture: {c['start_time']}\nDay type: {c['day_type']}\nTrajectory: {row['answer']}")


def prepare_type_rows(tokenizer,rows,max_context):
    result=[]
    for row in rows:
        answer=tokenizer.encode(str(int(row['condition']['trip_type'])),add_special_tokens=False)
        if len(answer)!=1:raise ValueError('Numeric class must be one native token')
        sample=supervised_sequence(chat_prompt_ids(tokenizer,type_prompt(row)),answer,tokenizer.eos_token_id)
        if len(sample['input_ids'])>max_context:raise ValueError('Type context exceeded; no truncation allowed')
        result.append(sample)
    return result


def mix_rows(g_rows,u_rows,task,seed=42,generation_fraction=.5):
    if len(g_rows)!=len(u_rows):raise ValueError('G/U trip populations differ')
    n=len(g_rows)
    if task=='g':return g_rows,['g']*n
    if task=='u':return u_rows,['u']*n
    if task!='joint' or not 0<generation_fraction<1:raise ValueError('Invalid mixture')
    # Exactly n examples (not 2*n), preserving all trip IDs. Task assignment
    # uses an independent NumPy generator, not the SFT shuffle/global RNG.
    order=np.random.default_rng(seed).permutation(n);ng=int(round(n*generation_fraction))
    mask=np.zeros(n,dtype=bool);mask[order[:ng]]=True
    return [g if flag else u for g,u,flag in zip(g_rows,u_rows,mask,strict=True)],['g' if flag else 'u' for flag in mask]


@torch.no_grad()
def evaluate_type(model,tokenizer,train_rows,val_rows):
    model.eval();classes,counts=np.unique([int(r['condition']['trip_type']) for r in train_rows],return_counts=True)
    ids=[tokenizer.encode(str(int(c)),add_special_tokens=False) for c in classes]
    if any(len(v)!=1 for v in ids):raise ValueError('Numeric class is not atomic')
    candidates=torch.tensor([v[0] for v in ids],device=next(model.parameters()).device)
    prediction=[];target=[]
    for row in val_rows:
        prompt=chat_prompt_ids(tokenizer,type_prompt(row));x=torch.tensor([prompt],device=candidates.device)
        logits=model(input_ids=x,attention_mask=torch.ones_like(x)).logits[0,-1,candidates]
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite type logits')
        prediction.append(int(classes[int(logits.argmax())]));target.append(int(row['condition']['trip_type']))
    def metrics(pred):
        return dict(macro_f1=float(f1_score(target,pred,average='macro',zero_division=0)),
            accuracy=float(accuracy_score(target,pred)),balanced_accuracy=float(balanced_accuracy_score(target,pred)))
    return dict(scores=metrics(prediction),train_majority=metrics([int(classes[counts.argmax()])]*len(target)),
        samples=len(target),train_classes=classes.tolist(),train_class_counts=counts.tolist(),
        validation_class_counts={int(c):int(n) for c,n in zip(*np.unique(target,return_counts=True),strict=True)},
        validation_unseen_class_count=int(sum(y not in classes for y in target)),
        inference='One-step argmax over numeric class tokens from TRAIN labels; full observed trajectory input; no supplied trip type'),prediction,target
