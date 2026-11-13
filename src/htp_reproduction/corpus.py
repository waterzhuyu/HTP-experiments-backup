"""Frozen official codes and prompts, with explicit paths and full split checks."""
import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from .common import ROOT, dump_json, load_upstream, revision, sha256

load_upstream()
from dataloader_stage2 import get_dataloader, Sateg2Dataset
from model.rqvae import RQVAE
from preprocess_stage2 import get_latent_code, make_token
from preprocess_stage3_data4llm import get_parquet
from utils import set_seed


def global_code_statistics(latent,sizes=(32,64,128,256)):
    codes=np.concatenate([x['latent_code'] for x in latent],axis=0)
    if codes.ndim!=2 or codes.shape[1]!=len(sizes) or not len(codes):
        raise ValueError('Invalid corpus code dimensions')
    layers=[]
    for layer,size in enumerate(sizes):
        if np.any(codes[:,layer]<0) or np.any(codes[:,layer]>=size):raise ValueError('Code out of range')
        counts=np.bincount(codes[:,layer],minlength=size);p=counts[counts>0]/len(codes)
        entropy=float(-np.sum(p*np.log(p)));ppl=float(np.exp(entropy))
        layers.append(dict(size=size,counts=counts.tolist(),used_codes=int((counts>0).sum()),
            utilization=float((counts>0).mean()),perplexity=ppl,normalized_perplexity=ppl/size,
            entropy_bits=entropy/np.log(2),maximum_share=float(p.max())))
    _,tuple_counts=np.unique(codes,axis=0,return_counts=True)
    return dict(valid_tuples=len(codes),layers=layers,unique_full_tuples=len(tuple_counts),
        maximum_full_tuple_share=float(tuple_counts.max()/len(codes)),
        definition='Global valid-code counts, weighted per latent position over the complete split. Vendor info.ppl is batch perplexity divided by codebook size; it is not raw/global perplexity. No padding codes included.')


def official_prompts_chunked(tokens, roads, raw_trips, city, chunk_size=2048):
    """Same official template; bound its per-trip dataframe search to a chunk."""
    if raw_trips.traj_id.duplicated().any():
        raise ValueError('Prompt conversion requires unique raw trip IDs')
    # Official code uses eval for bracketed names; validate literal-only inputs
    # before entering it, without rewriting valid road names or prompt strings.
    for name in roads.road_name:
        if isinstance(name,str) and name.startswith('['):
            value=ast.literal_eval(name)
            if not isinstance(value,list) or not value or not all(isinstance(v,str) for v in value):
                raise ValueError('Unsupported road-name list')
    lookup=raw_trips.set_index('traj_id',drop=False)
    output=[]
    for start in range(0,len(tokens),chunk_size):
        batch=tokens[start:start+chunk_size]
        subset=lookup.loc[[r['traj_id'] for r in batch]].reset_index(drop=True)
        output.append(get_parquet(batch,roads,subset,city))
    return pd.concat(output,ignore_index=True)


def run(args):
    rev=revision();started=time.monotonic();set_seed(args.seed)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    source=Path(args.tokenizer_run)
    r=dict(experiment_id=args.experiment_id,status='running',git_revision=rev,kind='official_frozen_corpus',
        source_run=str(source),output=str(out),seed=args.seed,device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),batch_size=args.batch_size,
        smoke_rows=args.smoke_rows,started_utc=datetime.now(timezone.utc).isoformat(),
        timezone=list(time.tzname),tz_env=os.environ.get('TZ'),
        scope='CPU/GPU pipeline engineering check' if args.smoke_rows else 'Full frozen official train/validation/test corpus',
        command=f'uv run --frozen python -m htp_reproduction.corpus --tokenizer-run {source} --output {out} --experiment-id {args.experiment_id} --device {args.device} --batch-size {args.batch_size} --smoke-rows {args.smoke_rows} --seed {args.seed}')
    dump_json(out/'run.json',r)
    try:
        training=json.loads((source/'run.json').read_text())
        if training['status']!='completed':raise ValueError('Source RQ run is not completed')
        if not args.smoke_rows and training['completed_epochs']!=100:
            raise ValueError('Full corpus requires the completed 100-epoch tokenizer')
        config=yaml.safe_load((source/'stage1_config.yaml').read_text())
        city=config['city'];r['city']=city;r['source_training_revision']=training['git_revision']
        data=Path(config['data_dir'])/city
        prepared=json.loads((data/'run.json').read_text())
        r['data_preparation']=prepared
        r['checkpoint_sha256']=sha256(source/'rqvae/rqvae.pt')
        if r['checkpoint_sha256']!=training['checkpoint_sha256']:
            raise ValueError('Source RQ checkpoint changed since completed training')
        r['config']=config
        road_emb=torch.load(data/'road_emb_128d.pt',weights_only=True,map_location='cpu')
        model=RQVAE(config=config,road_emb=road_emb)
        model.load_state_dict(torch.load(source/'rqvae/rqvae.pt',weights_only=True,map_location='cpu'))
        model.requires_grad_(False);model.eval()
        # FP32 exactly as official preprocess_stage2; no bf16 inference change.
        roads=pd.read_csv(data/'rn/edge_info.csv')
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','user_id','time','cpath'])
        for split in ['train','validation','test']:
            loader=get_dataloader(config['data_dir'],city,args.batch_size,config['mbr'],is_eval=split!='train')
            if split=='validation':
                with (data/'processed_validation_traj.pkl').open('rb') as f:vals=pickle.load(f)
                loader=DataLoader(Sateg2Dataset(vals),batch_size=args.batch_size,shuffle=False,collate_fn=loader.collate_fn)
                del vals
            if args.smoke_rows:
                loader=DataLoader(Subset(loader.dataset,range(min(args.smoke_rows,len(loader.dataset)))),
                                  batch_size=args.batch_size,shuffle=False,collate_fn=loader.collate_fn)
            expected_ids=sorted(int(loader.dataset[i][0]['traj_id']) for i in range(len(loader.dataset)))
            latent=get_latent_code(model,loader,args.device)
            if [row['traj_id'] for row in latent]!=expected_ids:
                raise ValueError('Latent extraction did not preserve every split trip exactly once')
            statistics=global_code_statistics(latent)
            tokens=make_token(latent,config['RQ_quant']['base_vocab_size'],config['RQ_quant']['vocab_multi'],config['Unet']['ch_multi'])
            with (out/f'{split}_latent_token.pkl').open('wb') as f:pickle.dump(tokens,f)
            frame=official_prompts_chunked(tokens,roads,raw,city)
            if frame.traj_id.tolist()!=expected_ids:raise ValueError('Prompt row alignment changed')
            frame.to_parquet(out/f'llm_{split}_traj.parquet',index=False)
            r.setdefault('splits',{})[split]=dict(samples=len(frame),
                code_statistics=statistics,
                tuple_count_mean=float(np.mean([len(t['latent_token']) for t in tokens])),
                target_chars_mean=float(frame.answer.str.len().mean()),
                token_pickle_sha256=sha256(out/f'{split}_latent_token.pkl'),
                parquet_sha256=sha256(out/f'llm_{split}_traj.parquet'))
            del loader,latent,tokens,frame
            dump_json(out/'run.json',r)
        if sha256(source/'rqvae/rqvae.pt')!=r['checkpoint_sha256']:
            raise ValueError('Source checkpoint changed during frozen extraction')
        if args.device.startswith('cuda'):
            torch.cuda.synchronize();r['peak_memory_mib']=torch.cuda.max_memory_allocated()/2**20
        r['status']='completed'
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started
        r['gpu_hours']=r['elapsed_seconds']/3600 if args.device.startswith('cuda') else 0
        dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokenizer-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--smoke-rows',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
