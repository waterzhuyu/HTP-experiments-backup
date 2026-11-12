"""Replay frozen LLM token outputs through local detail heads without oracle lengths."""
import argparse
import json
import os
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import torch
from .common import dump_json,revision,sha256
from .detail_head import LocalDetailHead,tangent_basis
from .detail_train import lateral_offsets,within_block_acf
from .generation_metrics import distribution_metrics
from .geometry import road_line,reconstruct,project
from .language_data import load_tokenizer_run
from .segments import parse_blocks
from .token_decoder import decode_trajectory


@torch.no_grad()
def decode_detail(text,model,road_wkt,city,head,generator):
    hidden=[];increments=[]
    h=model.decoder.register_forward_hook(lambda module,args,out:hidden.append(out[0]))
    p=model.percent_head.register_forward_hook(lambda module,args,out:increments.append(out.squeeze(-1)))
    try:baseline=decode_trajectory(text,model,road_wkt,city,'road')
    finally:h.remove();p.remove()
    if len(hidden)!=1 or len(increments)!=1:raise ValueError('Expected one decoder call')
    live=[b for b in parse_blocks(text,model.quantizer.n_embed,model.code_prefixes) if b[1] is not None]
    gps=[];lines={};head.eval()
    for k,((road,_,_),n) in enumerate(zip(live,baseline['point_counts'],strict=True)):
        x=hidden[0][k,:n].to(next(head.parameters()).device);reset=torch.zeros(n,dtype=torch.bool,device=x.device);reset[0]=True
        # Token-generated points have the city cadence; blocks reset the AR process.
        draw=head.sample(x,torch.ones(n,device=x.device),reset,generator).cpu().numpy()*30
        fraction=increments[0][k,:n].cumsum(0).cpu().numpy()
        if road not in lines:lines[road]=road_line(road_wkt[road],city)
        basis=tangent_basis(np.asarray(lines[road].coords),fraction)
        gps.append(reconstruct(fraction,np.einsum('nij,nj->ni',basis,draw),road,lines,city))
    proposed=dict(baseline,gps=np.concatenate(gps))
    if not np.isfinite(proposed['gps']).all():raise ValueError('Nonfinite detail GPS')
    return proposed,baseline


def lateral_summary(records,road_wkt,city,road_types):
    lines={};blocks=[];classes=[]
    for row in records:
        roads=np.asarray(row['opath']);gps=np.asarray(row['gps'])
        starts=np.r_[0,np.flatnonzero(roads[1:]!=roads[:-1])+1];ends=np.r_[starts[1:],len(roads)]
        for start,end in zip(starts,ends,strict=True):
            road=int(roads[start])
            if road not in lines:lines[road]=road_line(road_wkt[road],city)
            blocks.append(lateral_offsets(gps[start:end],lines[road],city));classes.append(road_types[road])
    values=np.concatenate(blocks)
    by_class={}
    for cls in sorted(set(classes)):
        v=np.concatenate([b for c,b in zip(classes,blocks,strict=True) if c==cls])
        by_class[cls]=dict(points=len(v),sparse=len(v)<30,mean_m=float(np.mean(v)),variance_m2=float(np.var(v)))
    return values,dict(points=len(values),mean_m=float(np.mean(values)),variance_m2=float(np.var(values)),
        within_road_run_acf=within_block_acf(blocks),road_class=by_class)


def metrics(real,predicted,road_wkt,city,road_types):
    a,sa=lateral_summary(real,road_wkt,city,road_types);b,sb=lateral_summary(predicted,road_wkt,city,road_types)
    errors={}
    for lag in sa['within_road_run_acf']:
        x=sa['within_road_run_acf'][lag]['correlation'];y=sb['within_road_run_acf'][lag]['correlation']
        errors[lag]=abs(x-y) if x is not None and y is not None else None
    return dict(distribution=distribution_metrics(real,predicted,road_wkt,city),
        signed_lateral_wasserstein_m=float(wasserstein_distance(a,b)),lateral_real=sa,lateral_generated=sb,acf_absolute_error=errors,
        alignment='Unaligned distributions; ACF within contiguous same-road observation runs, separately in each population; no pointwise GPS RMSE')


def load_head_checkpoint(path):
    # Own SHA-verified checkpoints store torch.__version__ inside resolved config.
    # Keep tensor-only loading; allow only this known string subclass metadata.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path,map_location='cpu',weights_only=True)


def _run(cfg):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(cfg['seed'])
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False)
    source=Path(cfg['source']);sr=json.loads((source/'run.json').read_text());sm=json.loads((source/'metrics.json').read_text())
    hr=Path(cfg['head_run']);hcfg=json.loads((hr/'run.json').read_text());hm=json.loads((hr/'metrics.json').read_text())
    meta=sr['corpus_metadata'];corpus=Path(sr['corpus'])
    if sr['status']!='completed' or sr.get('task','g')!='g' or hcfg['status']!='completed':raise ValueError('Completed G/head sources required')
    if hcfg['city']!=cfg['city'] or hcfg['head']!=cfg['head'] or hcfg['feature_run']['corpus_sha256']!=sr['corpus_sha256']:
        raise ValueError('Head training source differs')
    if sha256(hr/'head.pt')!=hm['checkpoint_sha256'] or sha256(corpus/'corpus.pkl')!=sr['corpus_sha256']:raise ValueError('Source changed')
    if meta['mode']!='road':raise ValueError('Road decoder required')
    model,cache,_=load_tokenizer_run(meta['tokenizer_run'],torch.device(cfg.get('device','cpu')))
    if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256']:raise ValueError('Tokenizer changed')
    frame=pd.read_csv(cfg['road_info'])
    if frame.geometry.tolist()!=cache['road_wkt'] or sha256(cfg['road_info'])!=hcfg['road_info_sha256']:raise ValueError('Static road map changed')
    col='road_type' if cfg['city']=='chengdu' else 'highway_type';road_types=frame[col].fillna('unknown').astype(str).tolist()
    head=LocalDetailHead(cfg['head'],model.dxy_head[0],cfg['seed'])
    head.load_state_dict(load_head_checkpoint(hr/'head.pt')['model']);head.eval()
    with open(source/'generated.pkl','rb') as f:generated=pickle.load(f)
    if len(generated)!=64 or any(not x['valid'] for x in generated):raise ValueError('Exactly64 valid frozen G samples required')
    resolved=dict(cfg,status='running',git_revision=rev,source_run=sr,head_training_run=hcfg,
        generated_sha256=sha256(source/'generated.pkl'),head_sha256=sha256(hr/'head.pt'),
        seed=42,device=cfg.get('device','cpu'),head_device='cpu',cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        precision='float32',torch_version=str(torch.__version__),optimizer_steps=0,
        source_baseline_tolerance_m=.01,reference_scope='Full native validation records are accessed only after text-only GPS decoding')
    dump_json(out/'run.json',resolved)
    try:
        predictions=[];baselines=[];drift=[];generator=torch.Generator().manual_seed(cfg['sample_seed'])
        for row in generated:
            p,b=decode_detail(row['generated_text'],model,cache['road_wkt'],cfg['city'],head,generator)
            old=row['decoded']
            for key in ['point_counts','opath','relative_time','emitted_route']:
                if not np.array_equal(b[key],old[key]):raise ValueError('Replay baseline token support differs')
            d=np.linalg.norm(project(b['gps'],cfg['city'])-project(old['gps'],cfg['city']),axis=1)
            drift.append(float(d.max()))
            if drift[-1]>.01:raise ValueError('Replay/source baseline coordinate drift exceeds1cm')
            predictions.append(p);baselines.append(b)
        # Ground truth is read for scoring only; it is not a decoder argument.
        records={int(r['index']):r for r in cache['data']['validation']};real=[records[x['index']] for x in generated]
        values=dict(proposed=metrics(real,predictions,cache['road_wkt'],cfg['city'],road_types),
            frozen_cartesian_baseline=metrics(real,baselines,cache['road_wkt'],cfg['city'],road_types),
            successful=len(predictions),requested=64,source_baseline_max_drift_m=max(drift),
            mean_generated_tokens=sm['generation']['mean_generated_tokens'],source_mean_generation_seconds=sm['generation']['mean_generation_seconds'],
            original_llm_runtime_not_remeasured=True,sample_seed=cfg['sample_seed'],elapsed_seconds=time.monotonic()-started)
        with open(out/'generated.pkl','wb') as f:pickle.dump(predictions,f)
        dump_json(out/'metrics.json',values);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=values['elapsed_seconds']))
        print(json.dumps({k:values[k] for k in ['successful','source_baseline_max_drift_m','elapsed_seconds']}),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


def run(cfg):
    rev=revision();out=Path(cfg['output']);started=time.monotonic()
    if out.exists():raise FileExistsError('Experiment directory already exists: '+str(out))
    try:return _run(cfg)
    except BaseException as exc:
        out.mkdir(parents=True,exist_ok=True)
        path=out/'run.json';record=json.loads(path.read_text()) if path.exists() else dict(cfg,git_revision=rev)
        dump_json(path,dict(record,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(json.loads(Path(a.config).read_text()))
