"""Fixed-budget CPU training of detail heads on frozen oracle decoder features."""
import argparse
import json
import math
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
import shapely
from scipy.stats import wasserstein_distance
import torch
from torch import nn
from .common import dump_json,revision,sha256
from .detail_head import LocalDetailHead,tangent_basis
from .generation_metrics import distribution_metrics
from .geometry import project,reconstruct,road_line


def pack(rows):
    blocks=[b for r in rows for b in r['blocks']]
    reset=np.concatenate([np.r_[True,np.zeros(len(b['hidden'])-1,dtype=bool)] for b in blocks])
    return (torch.from_numpy(np.concatenate([b['hidden'] for b in blocks])),
        torch.from_numpy(np.concatenate([b['target_local'] for b in blocks])),
        torch.from_numpy(np.concatenate([b['gap_ratio'] for b in blocks])),torch.from_numpy(reset))


def within_block_acf(blocks,lags=(1,2,3,4,5)):
    result={}
    for lag in lags:
        a=[x[:-lag] for x in blocks if len(x)>lag];b=[x[lag:] for x in blocks if len(x)>lag]
        if not a:result[str(lag)]=dict(pairs=0,correlation=None);continue
        a=np.concatenate(a);b=np.concatenate(b)
        value=float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-10 and np.std(b)>1e-10 else None
        result[str(lag)]=dict(pairs=len(a),correlation=value)
    return result


def lateral_offsets(gps,line,city):
    xy=project(gps,city);points=shapely.points(xy)
    distance=shapely.line_locate_point(line,points)
    nearest=shapely.get_coordinates(shapely.line_interpolate_point(line,distance))
    basis=tangent_basis(np.asarray(line.coords),distance/line.length)
    return np.einsum('ni,nij->nj',xy-nearest,basis)[:,1]


def detail_metrics(real,predicted,blocks_real,blocks_pred,classes,road_wkt,city):
    distribution=distribution_metrics(real,predicted,road_wkt,city)
    distribution['metric_alignment']='Oracle native point counts, original time anchors and full-trip source codes; no LLM generation; generated GPS rounded6 only for HTP8'
    distribution['road_metric_caveat']='Both records use the same supplied original opath; road density/pattern and point-count agreement are enforced by this diagnostic'
    a=np.concatenate(blocks_real);b=np.concatenate(blocks_pred)
    acf_a=within_block_acf(blocks_real);acf_b=within_block_acf(blocks_pred)
    error={k:abs(acf_a[k]['correlation']-acf_b[k]['correlation'])
        if acf_a[k]['correlation'] is not None and acf_b[k]['correlation'] is not None else None for k in acf_a}
    by_class={}
    for cls in sorted(set(classes)):
        x=np.concatenate([v for c,v in zip(classes,blocks_real,strict=True) if c==cls])
        y=np.concatenate([v for c,v in zip(classes,blocks_pred,strict=True) if c==cls])
        by_class[cls]=dict(points=len(x),sparse=len(x)<30,real_variance_m2=float(np.var(x)),predicted_variance_m2=float(np.var(y)),
            real_mean_m=float(np.mean(x)),predicted_mean_m=float(np.mean(y)),lateral_wasserstein_m=float(wasserstein_distance(x,y)))
    return dict(distribution=distribution,signed_lateral_wasserstein_m=float(wasserstein_distance(a,b)),
        lateral_real_mean_m=float(np.mean(a)),lateral_predicted_mean_m=float(np.mean(b)),
        lateral_real_variance_m2=float(np.var(a)),lateral_predicted_variance_m2=float(np.var(b)),
        within_block_acf_real=acf_a,within_block_acf_predicted=acf_b,acf_absolute_error=error,road_class=by_class)


@torch.no_grad()
def evaluate(head,rows,road_wkt,city,road_types,seed):
    head.eval();lines={};real=[];sampled=[];baseline=[];l_real=[];l_sample=[];l_base=[];classes=[]
    mean_square=sample_square=base_square=local_square=0.;npoints=0;nll_sum=0.;sigmas=[]
    generator=torch.Generator().manual_seed(seed)
    for row in rows:
        x,y,gap,reset=pack([row]);mu,sigma=head(x);draw=head.sample(x,gap,reset,generator)
        if sigma is not None:
            nll_sum+=float(head.loss(x,y,gap,reset))*len(x);sigmas.append(sigma.numpy()*30)
        local_square+=float(((mu-y)*30).square().sum())
        pos=0;trip_real=[];trip_sample=[];trip_baseline=[];opath=[];times=[]
        for block in row['blocks']:
            n=len(block['hidden']);road=block['road'];npoints+=n
            if road not in lines:lines[road]=road_line(road_wkt[road],city)
            mean_offset=np.einsum('nij,nj->ni',block['basis_pred'],mu[pos:pos+n].numpy()*30)
            draw_offset=np.einsum('nij,nj->ni',block['basis_pred'],draw[pos:pos+n].numpy()*30);pos+=n
            gps_mean=reconstruct(block['fraction_pred'],mean_offset,road,lines,city)
            gps_sample=reconstruct(block['fraction_pred'],draw_offset,road,lines,city)
            gps_base=reconstruct(block['fraction_pred'],block['baseline_offset_m'],road,lines,city)
            actual=block['reference_gps'];xy=project(actual,city)
            mean_square+=float(((project(gps_mean,city)-xy)**2).sum())
            sample_square+=float(((project(gps_sample,city)-xy)**2).sum())
            base_square+=float(((project(gps_base,city)-xy)**2).sum())
            l_real.append(lateral_offsets(actual,lines[road],city));l_sample.append(lateral_offsets(gps_sample,lines[road],city))
            l_base.append(lateral_offsets(gps_base,lines[road],city));classes.append(road_types[road])
            trip_real.append(actual);trip_sample.append(gps_sample);trip_baseline.append(gps_base)
            opath.extend([road]*n);times.append(block['time'])
        shared=dict(index=row['index'],opath=np.asarray(opath),time=np.concatenate(times))
        real.append(dict(shared,gps=np.concatenate(trip_real)));sampled.append(dict(shared,gps=np.concatenate(trip_sample)))
        baseline.append(dict(shared,gps=np.concatenate(trip_baseline)))
    proposed=detail_metrics(real,sampled,l_real,l_sample,classes,road_wkt,city)
    old=detail_metrics(real,baseline,l_real,l_base,classes,road_wkt,city)
    values=np.concatenate(sigmas) if sigmas else None
    metrics=dict(proposed=proposed,frozen_cartesian_baseline=old,mean_gps_rmse_m=math.sqrt(mean_square/npoints),
        sample_gps_rmse_m=math.sqrt(sample_square/npoints),frozen_cartesian_gps_rmse_m=math.sqrt(base_square/npoints),
        local_mean_offset_rmse_m=math.sqrt(local_square/npoints),points=npoints,trips=len(rows),
        normalized_nll_per_coordinate=nll_sum/npoints if sigmas else None,
        meter_nll_per_coordinate=nll_sum/npoints+math.log(30) if sigmas else None,
        rho=head.correlation().tolist(),sigma_quantiles_m=np.quantile(values,[0,.01,.5,.99,1]).tolist() if sigmas else None,
        sigma_lower_bound_fraction=float(np.mean(values<=.30001)) if sigmas else None,
        sigma_upper_bound_fraction=float(np.mean(values>=99.999)) if sigmas else None,
        sample_seed=seed,alignment='Oracle source codes/native counts/parities/time anchors, full256 VAL, frozen route/fraction; not LLM generation')
    return metrics,sampled


def run(cfg):
    rev=revision();started=time.monotonic();torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed'])
    torch.use_deterministic_algorithms(False)
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False);source=Path(cfg['features'])
    feature_run=json.loads((source/'run.json').read_text());feature_metrics=json.loads((source/'metrics.json').read_text())
    if feature_run['status']!='completed' or sha256(source/'features.pkl')!=feature_metrics['features_sha256']:
        raise ValueError('Frozen feature cache incomplete or changed')
    with open(source/'features.pkl','rb') as f:data=pickle.load(f)
    if data['city']!=cfg['city']:raise ValueError('Detail feature city differs')
    frame=pd.read_csv(cfg['road_info'])
    if frame.geometry.tolist()!=data['road_wkt']:raise ValueError('Road classes misaligned')
    column='road_type' if cfg['city']=='chengdu' else 'highway_type';road_types=frame[column].fillna('unknown').astype(str).tolist()
    resolved=dict(cfg,git_revision=rev,status='running',features_sha256=feature_metrics['features_sha256'],feature_run=feature_run,
        road_info_sha256=sha256(cfg['road_info']),road_class_column=column,device='cpu',torch_version=torch.__version__,deterministic_algorithms=False,
        precision='float32',scheduler='none',checkpoint_selection='final epoch; no validation selection',
        head_configuration=dict(input_dim=64,hidden_dim=256,output_dim=2,mean_init='zero',sigma_initial_m=5.,sigma_min_m=.3,sigma_max_m=100.,rho_initial=.1,rho_max=.99))
    dump_json(out/'run.json',resolved)
    try:
        trunk=nn.Linear(64,256);trunk.load_state_dict(data['source_trunk'])
        model=LocalDetailHead(cfg['head'],trunk,cfg['seed'])
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'])
        train=data['train'][:cfg['train_size']];validation=data['validation'][:cfg['val_size']]
        if len(train)!=cfg['train_size'] or len(validation)!=cfg['val_size']:raise ValueError('Requested detail samples unavailable')
        resolved['trainable_parameters']=sum(p.numel() for p in model.parameters());dump_json(out/'run.json',resolved)
        shuffle=torch.Generator().manual_seed(cfg['seed']);steps=0
        for epoch in range(cfg['epochs']):
            model.train();order=torch.randperm(len(train),generator=shuffle).tolist();losses=[]
            for i in range(0,len(order),cfg['batch_size']):
                batch=pack([train[j] for j in order[i:i+cfg['batch_size']]])
                optimizer.zero_grad(set_to_none=True);loss=model.loss(*batch)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite detail loss')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
                if not torch.isfinite(grad):raise RuntimeError('Nonfinite detail gradient')
                optimizer.step();steps+=1;losses.append(float(loss.detach()))
            row=dict(epoch=epoch+1,optimizer_steps=steps,training_loss=float(np.mean(losses)),seconds=time.monotonic()-started)
            with open(out/'history.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        torch.save(dict(model=model.state_dict(),config=resolved),out/'head.pt')
        metrics,generated=evaluate(model,validation,data['road_wkt'],cfg['city'],road_types,cfg['sample_seed'])
        metrics.update(optimizer_steps=steps,checkpoint_sha256=sha256(out/'head.pt'),elapsed_seconds=time.monotonic()-started)
        with open(out/'sampled.pkl','wb') as f:pickle.dump(generated,f)
        dump_json(out/'metrics.json',metrics);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=metrics['elapsed_seconds']))
        print(json.dumps({k:metrics[k] for k in ['mean_gps_rmse_m','sample_gps_rmse_m','rho','elapsed_seconds']}),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(json.loads(Path(a.config).read_text()))
