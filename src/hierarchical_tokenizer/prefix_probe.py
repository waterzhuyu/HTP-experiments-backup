"""Raw-crop-before-encode destination/next-road probes; no LM or GPS decode."""
import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import shapely
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import dump_json,revision,sha256
from .generation_metrics import haversine
from .language_data import load_tokenizer_run
from .probe import extract
from .segments import truncate_record


def make_prefixes(records):
    prefixes=[];destination=[];following=[];last=[];gps=[]
    for record in records:
        n=max(1,int(np.floor(.8*len(record['gps']))))
        prefix=truncate_record(record,n)
        prefixes.append(prefix);destination.append(int(record['opath'][-1]));last.append(int(prefix['opath'][-1]))
        occurrence=int(prefix['occurrence'][-1]);cpath=record['cpath']
        following.append(int(cpath[occurrence+1]) if occurrence+1<len(cpath) else -1)
        gps.append(record['gps'][-1])
    return prefixes,dict(destination=np.asarray(destination),next_road=np.asarray(following),last=np.asarray(last),gps=np.asarray(gps))


def score(top,y,centres,endpoint=None):
    result=dict(acc1=float(np.mean(top[:,0]==y)),acc5=float(np.mean(np.any(top[:,:5]==y[:,None],axis=1))),samples=len(y))
    if endpoint is not None:result['destination_error_m']=float(np.mean(haversine(centres[top[:,0]],endpoint))*1000)
    return result


def classify(tx,ty,vx,vy,centres):
    result={};models={}
    for task in ['destination','next_road']:
        train_mask=ty[task]>=0;val_mask=vy[task]>=0;y=ty[task][train_mask];target=vy[task][val_mask]
        if not len(y) or not len(target):raise ValueError('Empty task split')
        classes,counts=np.unique(y,return_counts=True);freq=classes[np.lexsort((classes,-counts))][:5]
        endpoint=vy['gps'][val_mask] if task=='destination' else None
        scores=dict(last_observed_road=score(vy['last'][val_mask,None],target,centres,endpoint),
            train_frequency=score(np.tile(freq,(len(target),1)),target,centres,endpoint))
        models[task]={}
        for arm in ['R','P','R_P','R_T','R_T_P']:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',
                max_iter=2000,tol=1e-4,random_state=42))
            model.fit(tx[arm][train_mask],y)
            prob=model.predict_proba(vx[arm][val_mask]);labels=model[-1].classes_
            rank=labels[np.argsort(-prob,axis=1,kind='stable')[:,:5]]
            scores[arm]=score(rank,target,centres,endpoint);models[task][arm]=model
        result[task]=dict(scores=scores,train_samples=int(train_mask.sum()),validation_samples=int(val_mask.sum()),
            train_target_classes=len(classes),validation_seen_target_fraction=float(np.isin(target,classes).mean()),
            last_road_already_target_fraction=float(np.mean(vy['last'][val_mask]==target)),
            R_P_minus_R_acc1_pp=100*(scores['R_P']['acc1']-scores['R']['acc1']),
            R_T_P_minus_R_T_acc1_pp=100*(scores['R_T_P']['acc1']-scores['R_T']['acc1']))
    return result,models


def run(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    model,cache,cfg=load_tokenizer_run(args.run,torch.device(args.device))
    metadata=dict(experiment_id=out.name,status='running',git_revision=rev,seed=42,device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),tokenizer_run=args.run,tokenizer_config=cfg,
        checkpoint_sha256=sha256(Path(args.run)/'best.pt'),cache_sha256=sha256(cfg['cache']),
        split='same 1024 TRAIN / 256 user-heldout validation; exploratory; official test excluded',
        raw_crop='retain first floor(0.8*N) GPS observations, aligned arrays and cpath only through last observed occurrence; recompute blocks/features/duration from raw prefix',
        task='destination=last observed road of full trip; next_road=next cpath occurrence after last observed prefix occurrence; absent next road excluded only from next-road task',
        tokenizer_frozen=True,GPS_decode=False,LLM_training=False,
        leakage_limit='Upstream map matching used whole trips; this controls encoder/prefix input leakage, not the map-matching pipeline',
        classifier='TRAIN-only StandardScaler+balanced LogisticRegression C1/lbfgs/max_iter2000/tol1e-4/seed42',
        pre_registered_gate='exploratory H1/H2 content probe, no original HTP gate claimed')
    dump_json(out/'run.json',metadata)
    try:
        train,ty=make_prefixes(cache['data']['train'][:cfg['train_size']]);val,vy=make_prefixes(cache['data']['validation'][:cfg['val_size']])
        tx,_=extract(model,train,cache,cfg,torch.device(args.device));vx,_=extract(model,val,cache,cfg,torch.device(args.device))
        centres=np.array([np.asarray(shapely.from_wkt(w).coords).mean(0) for w in cache['road_wkt']])
        scores,models=classify(tx,ty,vx,vy,centres)
        with open(out/'models.pkl','wb') as f:pickle.dump(models,f)
        np.savez_compressed(out/'features.npz',**{f'{s}_{k}':v for s,x in [('train',tx),('validation',vx)] for k,v in x.items()})
        result=dict(tasks=scores,elapsed_seconds=time.monotonic()-started,mean_prefix_points=float(np.mean([len(r['gps']) for r in val])),
            pooling='mean cpath Node2Vec (incl EMPTY) / nonempty block full-RQ q64; T=log1p(prefix point count, cpath count, seconds, mean/std dt)',
            destination_location='mean of static predicted road polyline vertices in lon/lat; haversine to true final observed GPS',
            top5='at most 5 TRAIN-supported road classes; last-road baseline supplies only one, so acc5=acc1')
        dump_json(out/'metrics.json',result);dump_json(out/'run.json',dict(metadata,status='completed',elapsed_seconds=result['elapsed_seconds']))
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(metadata,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');run(p.parse_args())
