"""Decode generated records without passing any reference GPS/count/time inputs."""
import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString
import torch
from tqdm import tqdm
import yaml

from .common import UPSTREAM, dump_json, load_upstream, revision, sha256

load_upstream()
from model.rqvae import RQVAE
from stage3_traj_generation import get_dataloader


def reconstruct_official(save_data,z_score,rn_data):
    """Execute the inspected pure coordinate-reconstruction block verbatim.

    The vendor puts this block inside main instead of exposing a function. AST
    selection keeps its exact abs/cumsum/clip/interpolate/road-assignment rules
    and excludes all main's file reads and checkpoint handling.
    """
    path=UPSTREAM/'stage3_traj_generation.py'
    tree=ast.parse(path.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    start=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='generated_gps_traj' for t in n.targets))
    stop=next(i for i,n in enumerate(main.body[start+1:],start+1) if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='pdump')
    body=main.body[start:stop]
    if len(body)!=2 or not isinstance(body[1],ast.For):raise ValueError('Vendor reconstruction block changed')
    scope=dict(save_data=save_data,z_score=z_score,rn_data=rn_data,np=np,shapely=shapely,LineString=LineString,tqdm=tqdm)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),scope)
    return scope['generated_gps_traj']


@torch.no_grad()
def decode_records(records,tokenizer_run,device='cuda:0',batch_size=512):
    source=Path(tokenizer_run);config=yaml.safe_load((source/'stage1_config.yaml').read_text())
    data=Path(config['data_dir'])/config['city']
    road_emb=torch.load(data/'road_emb_128d.pt',weights_only=True,map_location='cpu')
    model=RQVAE(config=config,road_emb=road_emb)
    model.load_state_dict(torch.load(source/'rqvae/rqvae.pt',weights_only=True,map_location='cpu'))
    model=model.to(device).eval();model.requires_grad_(False)
    # Upstream's dataset fetches real opath but never uses it to decode. Provide
    # empty placeholders so this function cannot access a reference trajectory.
    stub=pd.DataFrame(dict(traj_id=[r['traj_id'] for r in records],opath=[[] for _ in records]))
    loader=get_dataloader(stub,records,config['data_dir'],config['city'],batch_size,config['mbr'])
    predictions=[]
    for batch in tqdm(loader,desc='Decode generated tokens'):
        codes=batch['codes'].to(device);code_lens=batch['code_lens'].to(device)
        roads=batch['gen_road_seq'].to(device)
        percent,dxy,lengths=model.decode(codes,code_lens,batch['sampling_type'].to(device),roads,
                                        batch['road_gps'].to(device),batch['road_gps_len'].to(device))
        if not torch.isfinite(percent).all() or not torch.isfinite(dxy).all():
            raise FloatingPointError('Nonfinite decoder prediction')
        road_lens=(roads!=0).sum(-1).cpu().tolist()
        percent=percent.cpu().numpy();dxy=dxy.cpu().numpy();lengths=lengths.cpu().tolist();roads=roads.cpu().numpy()
        for i,n in enumerate(lengths):
            predictions.append(dict(traj_id=int(batch['traj_id'][i]),pred_percent=percent[i,:n],pred_dxy=dxy[i,:n],
                gen_road_seq=roads[i,:road_lens[i]]-1,real_road_seq=[]))
    z=json.loads((data/'z_score.json').read_text());rn=pd.read_csv(data/'rn/edge_info.csv')
    generated=reconstruct_official(predictions,z,rn)
    if [r['traj_id'] for r in generated]!=[r['traj_id'] for r in records]:
        raise ValueError('Decode changed sample identity/order')
    if any(not np.isfinite(r['gps_traj']).all() for r in generated):raise ValueError('Nonfinite GPS')
    return generated


def run(args):
    rev=revision();started=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(args.generation_run).resolve();gen=json.loads((source/'run.json').read_text())
    r=dict(experiment_id=args.experiment_id,kind='official_gps_decode',status='running',git_revision=rev,
        generation_run=str(source),city=gen['city'],tokenizer_run=gen['tokenizer_run'],output=str(out),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        device=args.device,batch_size=args.batch_size,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out/'run.json',r)
    try:
        if gen['status']!='completed':raise ValueError('Generation is incomplete')
        if sha256(source/'generated_patterns.pkl')!=gen['generated_patterns_sha256']:
            raise ValueError('Generated token records changed')
        with (source/'generated_patterns.pkl').open('rb') as f:patterns=pickle.load(f)
        if not patterns:raise ValueError('No valid generated patterns to decode')
        rq=Path(gen['tokenizer_run']);r['rq_checkpoint_sha256']=sha256(rq/'rqvae/rqvae.pt')
        corpus=json.loads((Path(gen['corpus'])/'run.json').read_text())
        if corpus['checkpoint_sha256']!=r['rq_checkpoint_sha256']:raise ValueError('Decoder checkpoint differs from corpus')
        r['upstream_decoder_sha256']=sha256(UPSTREAM/'stage3_traj_generation.py')
        generated=decode_records(patterns,rq,args.device,args.batch_size)
        for inp,out_row in zip(patterns,generated,strict=True):
            if len(out_row['gps_traj'])!=inp['decoded_point_count']:
                raise ValueError('Decoded length differs from GENERATED tuple count/length bits')
        with (out/'generated_trajs.pkl').open('wb') as f:pickle.dump(generated,f)
        r.update(status='completed',decoded_samples=len(generated),requested_unique=gen['requested_unique_samples'],
            generation_limit=gen['controls']['limit'],generated_trajs_sha256=sha256(out/'generated_trajs.pkl'),
            gps_points=sum(len(x['gps_traj']) for x in generated),
            reference_inputs='None: only generated codes/length bits/given road IDs; upstream unused real_opath replaced by empty arrays.')
        if args.device.startswith('cuda'):
            torch.cuda.synchronize();r['peak_memory_mib']=torch.cuda.max_memory_allocated()/2**20
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started
        r['gpu_hours']=r['elapsed_seconds']/3600 if args.device.startswith('cuda') else 0
        dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generation-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=512)
    run(p.parse_args())
