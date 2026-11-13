"""Two real GPU updates for engineering validation, NEVER a formal E3 result.

Use the eight longest full-TRAIN trips, original pretrained RQ weights, all
trainable parameters, BF16 autocast/FP32 weights, AdamW1e-4/wd.01/betas(.9,.999)
eps1e-8, clip1, no scheduler, seed42, two steps. Save/reload independently.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import shapely
import torch

from .common import dump_json,revision,sha256
from .gpu_guard import claim_gpus
from .h1_view_sources import _frozen_model
from .stage2_native_data import NativeStage2Dataset,collate_native
from .stage2_rqvae import Stage2BlockRQVAE


def idle(gpu):
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    state={int(p[0]):tuple(map(int,p[1:])) for line in raw.splitlines() if (p:=line.split(','))}
    if gpu not in state or state[gpu][0]>100 or state[gpu][1]>1:
        raise RuntimeError('GPU no longer idle; refusing CUDA allocation: '+str(state.get(gpu)))
    return state[gpu]


def execute(args,r):
    r['initial_idle']=idle(args.gpu)
    dataset=NativeStage2Dataset(f'artifacts/stage2_native/{args.city}_20261114_attempt1',
                               'train',view='full_native',ambiguity_policy='earliest')
    source=dataset.source;cfg=source['cfg'];mbr=cfg['mbr']
    lengths=np.array([len(x['gps_seq']) for x in dataset.records])
    selected=np.argsort(-lengths,kind='stable')[:8]
    rows=[dataset[int(i)] for i in selected]
    rn=pd.read_csv(source['data']/'rn/edge_info.csv')
    geos=[]
    for wkt in rn.geometry:
        geo=np.array(shapely.from_wkt(wkt).coords,dtype=np.float64)
        geo[:,0]=(geo[:,0]-mbr['min_lon'])/(mbr['max_lon']-mbr['min_lon'])
        geo[:,1]=(geo[:,1]-mbr['min_lat'])/(mbr['max_lat']-mbr['min_lat'])
        geos.append(torch.tensor(geo,dtype=torch.float32))
    geo_lengths=torch.tensor([len(x) for x in geos])
    bank=torch.nn.utils.rnn.pad_sequence(geos,batch_first=True)
    batch=collate_native(rows,variant=args.variant,mbr=mbr,z_score=source['prepared']['normalization'],
                         road_geo=bank,road_geo_lens=geo_lengths)['model_inputs']
    r.update(full_train_population_verified=len(dataset),selected_train_positions=selected.tolist(),
        selected_raw_rows=[int(dataset.indices[i]) for i in selected],selected_lengths=lengths[selected].tolist(),
        source_checkpoint_sha256=source['cr']['checkpoint_sha256'],source_training_revision=source['training']['git_revision'],
        resolved_config=cfg,train_normalization=source['prepared']['normalization'],
        source_sha256=source['evidence'].hashes,selection='Stable longest8 full-TRAIN trips, repeated for exactly2 engineering updates; not a quality experiment')
    base=_frozen_model(source,torch.device('cpu')).requires_grad_(True)
    before_encoder=base.encoder.conv_in.weight.detach().clone()
    before_book=base.rq_quant.codebooks[0].codebook.weight.detach().clone()
    r['launch_idle_recheck']=idle(args.gpu)
    dump_json(args.output/'run.json',r)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=Stage2BlockRQVAE(base).train().to('cuda:0')
    batch={k:v.to('cuda:0') for k,v in batch.items()}
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    torch.cuda.reset_peak_memory_stats();gpu_started=time.monotonic();steps=[]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(**batch)
        if not torch.isfinite(out['loss']):raise FloatingPointError('Nonfinite training loss')
        out['loss'].backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize()
        steps.append(dict(step=step+1,loss=float(out['loss'].detach()),grad_norm_before_clip=float(norm),
                          blocks=int(out['codes'].shape[0]),points=int(out['point_mask'].sum())))
        print(json.dumps(steps[-1]),flush=True)
    r['encoder_max_update']=float((base.encoder.conv_in.weight.detach().cpu()-before_encoder).abs().max())
    r['first_codebook_max_update']=float((base.rq_quant.codebooks[0].codebook.weight.detach().cpu()-before_book).abs().max())
    if min(r['encoder_max_update'],r['first_codebook_max_update'])<=0:
        raise AssertionError('Expected encoder and RQ codebook parameter updates')
    state={k:v.detach().cpu() for k,v in base.state_dict().items()}
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError('Nonfinite saved model state')
    torch.save(state,args.output/'model.pt')
    torch.save(dict(optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),steps=2),args.output/'optimizer_rng.pt')
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):reference=model(**batch)
    reload_base=_frozen_model(source,torch.device('cpu'))
    reload_base.load_state_dict(torch.load(args.output/'model.pt',map_location='cpu',weights_only=True),strict=True)
    reloaded=Stage2BlockRQVAE(reload_base).eval().to('cuda:0')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):replay=reloaded(**batch)
    for key in ['codes','percent','dxy','point_mask']:
        torch.testing.assert_close(reference[key],replay[key],rtol=0,atol=0)
    torch.cuda.synchronize()
    r.update(status='completed',steps=steps,optimizer_steps=2,reload_exact=True,state_tensors=len(state),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        gpu_seconds=time.monotonic()-gpu_started,
        output_sha256={n:sha256(args.output/n) for n in ['model.pt','optimizer_rng.pt']})
    r['gpu_hours']=r['gpu_seconds']/3600
    source['evidence'].recheck()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--variant',choices=['E3-b','E3-c'],required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rev=revision();started=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        raise ValueError('Explicit single physical GPU visibility required')
    args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage2_gpu_engineering_check',status='running',
        formal_hypothesis_result=False,city=args.city,variant=args.variant,seed=42,git_revision=rev,
        started_utc=datetime.now(timezone.utc).isoformat(),gpu=args.gpu,output=str(args.output),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        precision='BF16 autocast, FP32 weights',optimizer=dict(name='AdamW',lr=1e-4,weight_decay=.01,
            betas=[.9,.999],eps=1e-8,clip=1.,scheduler=None),microbatch=8,steps_planned=2,
        loss='Original pointwise increment/dxy MSE + original4-layer RQ loss, beta.25; no extra term',
        source_code_sha256={n:sha256(n) for n in ['src/htp_reproduction/stage2_gpu_check.py',
            'src/htp_reproduction/stage2_native_data.py','src/htp_reproduction/stage2_encoder.py',
            'src/htp_reproduction/stage2_rqvae.py','uv.lock']})
    dump_json(args.output/'run.json',r)
    try:
        with claim_gpus([args.gpu]):execute(args,r)
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
