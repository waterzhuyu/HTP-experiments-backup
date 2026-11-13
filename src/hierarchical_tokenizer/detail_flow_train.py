"""Fixed-budget flow-head capacity reference using existing frozen detail features."""
import argparse
import json
import math
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
import torch
from .common import dump_json,revision,sha256
from .detail_flow import TemporalFlowHead,pack_sequences
from .detail_train import detail_metrics,lateral_offsets
from .geometry import project,reconstruct,road_line


@torch.no_grad()
def evaluate(model,rows,road_wkt,city,road_types,cfg):
    model.eval();lines={};real=[];sampled=[];baseline=[];lreal=[];lpred=[];lbase=[];classes=[]
    mean_square=sample_square=base_square=0.;npoints=0
    generator=torch.Generator().manual_seed(cfg['sample_seed']);mean_generator=torch.Generator().manual_seed(cfg['mean_seed'])
    for row in rows:
        x,_,mask=pack_sequences([row]);draw=model.sample(x,mask,generator).numpy()
        mean=model.antithetic_mean(x,mask,mean_generator,cfg['mean_pairs']).numpy()
        gr=[];gs=[];gb=[];roads=[];times=[]
        for k,block in enumerate(row['blocks']):
            n=len(block['hidden']);road=block['road'];npoints+=n
            if road not in lines:lines[road]=road_line(road_wkt[road],city)
            def gps(offset):return reconstruct(block['fraction_pred'],np.einsum('nij,nj->ni',block['basis_pred'],offset*30),road,lines,city)
            gm=gps(mean[k,:n]);g=gps(draw[k,:n]);old=reconstruct(block['fraction_pred'],block['baseline_offset_m'],road,lines,city)
            actual=block['reference_gps'];xy=project(actual,city)
            mean_square+=float(((project(gm,city)-xy)**2).sum());sample_square+=float(((project(g,city)-xy)**2).sum())
            base_square+=float(((project(old,city)-xy)**2).sum())
            lreal.append(lateral_offsets(actual,lines[road],city));lpred.append(lateral_offsets(g,lines[road],city));lbase.append(lateral_offsets(old,lines[road],city))
            classes.append(road_types[road]);gr.append(actual);gs.append(g);gb.append(old);roads.extend([road]*n);times.append(block['time'])
        shared=dict(index=row['index'],opath=np.asarray(roads),time=np.concatenate(times))
        real.append(dict(shared,gps=np.concatenate(gr)));sampled.append(dict(shared,gps=np.concatenate(gs)));baseline.append(dict(shared,gps=np.concatenate(gb)))
    values=dict(proposed=detail_metrics(real,sampled,lreal,lpred,classes,road_wkt,city),
        frozen_cartesian_baseline=detail_metrics(real,baseline,lreal,lbase,classes,road_wkt,city),
        mean8_gps_rmse_m=math.sqrt(mean_square/npoints),sample_gps_rmse_m=math.sqrt(sample_square/npoints),
        frozen_cartesian_gps_rmse_m=math.sqrt(base_square/npoints),points=npoints,trips=len(rows),
        conditional_mean='Monte Carlo8 antithetic estimate, not analytic conditional mean',density_nll=None,
        density_nll_note='No log-density ODE evaluated; FM training MSE is not an NLL',
        alignment='Oracle source codes/native counts/parities/time anchors; fixed fraction; not LLM generation',
        sample_seed=cfg['sample_seed'],mean_seed=cfg['mean_seed'])
    if not all(np.isfinite(r['gps']).all() for r in sampled):raise ValueError('Nonfinite flow GPS')
    return values,sampled


def compare_ar1(metrics,baseline):
    m=metrics['proposed'];b=baseline['proposed'];p=m['distribution']['physical'];bp=b['distribution']['physical']
    rel=lambda x,y:(x-y)/max(abs(y),1e-9)
    values=dict(lateral=rel(m['signed_lateral_wasserstein_m'],b['signed_lateral_wasserstein_m']),
        pr=rel(p['pr_wasserstein_m'],bp['pr_wasserstein_m']),speed=rel(p['speeds_js_fixed'],bp['speeds_js_fixed']),
        stop=rel(p['max_stop_js_fixed'],bp['max_stop_js_fixed']),mean_gps=rel(metrics['mean8_gps_rmse_m'],baseline['mean_gps_rmse_m']))
    a=m['acf_absolute_error']['1'];z=b['acf_absolute_error']['1'];values['acf1']=rel(a,z) if a is not None and z is not None else None
    gates={k:values[k]<=.05 for k in ['lateral','pr','speed','stop','mean_gps']}
    gates['acf1']=values['acf1'] is not None and values['acf1']<=-.05
    return dict(relative_changes=values,gates=gates,gate_passed=all(gates.values()),
        baseline='same-city640-step AR(1), oracle feature evaluation; different head architecture/init/objective',
        conditional_mean_caveat='Flow mean is an8-draw antithetic estimate, AR mean analytic; single inference RNG, no statistical significance')


def run(cfg):
    rev=revision();out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    resolved=dict(cfg,status='running',git_revision=rev,device='cpu',precision='float32',torch_version=str(torch.__version__),
        deterministic_algorithms=False,scheduler='none',checkpoint_selection='final epoch; no validation selection')
    dump_json(out/'run.json',resolved)
    try:
        torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(False)
        source=Path(cfg['features']);fr=json.loads((source/'run.json').read_text());fm=json.loads((source/'metrics.json').read_text())
        if fr['status']!='completed' or sha256(source/'features.pkl')!=fm['features_sha256']:raise ValueError('Frozen features changed')
        with open(source/'features.pkl','rb') as f:data=pickle.load(f)
        if data['city']!=cfg['city']:raise ValueError('Feature city differs')
        frame=pd.read_csv(cfg['road_info'])
        if frame.geometry.tolist()!=data['road_wkt']:raise ValueError('Road class alignment differs')
        column='road_type' if cfg['city']=='chengdu' else 'highway_type';classes=frame[column].fillna('unknown').astype(str).tolist()
        baseline=Path(cfg['baseline']);br=json.loads((baseline/'run.json').read_text());bm=json.loads((baseline/'metrics.json').read_text())
        for key in ['city','seed','train_size','val_size','epochs','batch_size','learning_rate','weight_decay','gradient_clip']:
            if br[key]!=cfg[key]:raise ValueError('AR1 comparison training budget mismatch: '+key)
        if br['features_sha256']!=fm['features_sha256'] or br['status']!='completed' or br['head']!='ar1':raise ValueError('AR1 source differs')
        model=TemporalFlowHead(cfg['seed'],cfg['width'],cfg['ode_steps'],cfg['sigma_min'])
        resolved.update(feature_run=fr,features_sha256=fm['features_sha256'],road_info_sha256=sha256(cfg['road_info']),
            baseline_run=br,baseline_metrics_sha256=sha256(baseline/'metrics.json'),trainable_parameters=sum(p.numel() for p in model.parameters()),
            architecture='Masked noncausal Conv1d67→64 k3 / SiLU / Conv64→64 k3 / SiLU / Conv64→2 k1; receptive field5; no cross-block convolution',
            initialization='First two Conv layers default Kaiming uniform/bias; output zeros; independentseed42; no inherited dxy trunk')
        dump_json(out/'run.json',resolved)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'])
        train=data['train'][:cfg['train_size']];val=data['validation'][:cfg['val_size']]
        if len(train)!=cfg['train_size'] or len(val)!=cfg['val_size']:raise ValueError('Insufficient samples')
        shuffle=torch.Generator().manual_seed(cfg['seed']);noise=torch.Generator().manual_seed(cfg['training_noise_seed']);steps=0
        for epoch in range(cfg['epochs']):
            model.train();order=torch.randperm(len(train),generator=shuffle).tolist();losses=[]
            for i in range(0,len(order),cfg['batch_size']):
                x,y,mask=pack_sequences([train[j] for j in order[i:i+cfg['batch_size']]])
                optimizer.zero_grad(set_to_none=True);loss=model.loss(x,y,mask,noise)
                if not torch.isfinite(loss):raise ValueError('Nonfinite FM loss')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
                if not torch.isfinite(grad):raise ValueError('Nonfinite FM gradient')
                optimizer.step();steps+=1;losses.append(float(loss.detach()))
            row=dict(epoch=epoch+1,optimizer_steps=steps,training_loss=float(np.mean(losses)),seconds=time.monotonic()-started)
            with open(out/'history.jsonl','a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        torch.save(dict(model=model.state_dict(),config=resolved),out/'head.pt')
        metrics,sampled=evaluate(model,val,data['road_wkt'],cfg['city'],classes,cfg)
        if metrics['frozen_cartesian_baseline']!=bm['frozen_cartesian_baseline']:raise ValueError('Frozen Cartesian reference differs')
        metrics.update(optimizer_steps=steps,checkpoint_sha256=sha256(out/'head.pt'),elapsed_seconds=time.monotonic()-started,
            paired_ar1=compare_ar1(metrics,bm))
        with open(out/'sampled.pkl','wb') as f:pickle.dump(sampled,f)
        dump_json(out/'metrics.json',metrics);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=metrics['elapsed_seconds']))
        print(json.dumps(metrics['paired_ar1']),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);run(json.loads(Path(p.parse_args().config).read_text()))
