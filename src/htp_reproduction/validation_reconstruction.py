"""Frozen full-VAL reconstruction diagnostics, with explicit oracle substitutions."""
import argparse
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
import torch
import yaml

from .common import ROOT, UPSTREAM, dump_json, load_upstream, revision, sha256
from .decode import reconstruct_official
from .generation_schema import parse_and_validate
from .oracle_full import paired_gps_errors

load_upstream()
from model.rqvae import RQVAE
from stage3_traj_generation import get_dataloader


VARIANTS={
    'true_percent_true_dxy':(False,False),
    'pred_percent_pred_dxy':(True,True),
    'pred_percent_true_dxy':(True,False),
    'true_percent_pred_dxy':(False,True),
}


def normalized_targets(row,norm):
    percent=(np.asarray(row['percent_dist'],dtype=np.float64)-norm['mean_percent_dist'])/norm['std_percent_dist']
    dxy=(np.asarray(row['dxy'],dtype=np.float64)-[norm['mean_dx'],norm['mean_dy']])/[norm['std_dx'],norm['std_dy']]
    if percent.ndim!=1 or dxy.shape!=(len(percent),2) or not np.isfinite(percent).all() or not np.isfinite(dxy).all():
        raise ValueError('Invalid standardized target shape/values')
    return percent,dxy


def combine_targets(predictions,truth_by_id,norm,variant):
    use_percent,use_dxy=VARIANTS[variant]
    ids=[p['traj_id'] for p in predictions]
    if len(set(ids))!=len(ids) or set(ids)!=set(truth_by_id):raise ValueError('Prediction/VAL identity mismatch')
    result=[]
    for pred in predictions:
        truth=truth_by_id[pred['traj_id']];p,d=normalized_targets(truth,norm)
        if np.asarray(pred['pred_percent']).shape!=p.shape or np.asarray(pred['pred_dxy']).shape!=d.shape:
            raise ValueError('Native point alignment mismatch')
        if not np.array_equal(pred['gen_road_seq'],truth['path']):raise ValueError('Given VAL route changed')
        result.append(dict(traj_id=pred['traj_id'],gen_road_seq=np.asarray(truth['path']),real_road_seq=[],
            pred_percent=np.asarray(pred['pred_percent']) if use_percent else p,
            pred_dxy=np.asarray(pred['pred_dxy']) if use_dxy else d))
    return result


@torch.no_grad()
def decode_targets(patterns,rq,cfg,batch_size):
    data=Path(cfg['data_dir'])/cfg['city']
    emb=torch.load(data/'road_emb_128d.pt',weights_only=True,map_location='cpu')
    model=RQVAE(config=cfg,road_emb=emb)
    model.load_state_dict(torch.load(rq/'rqvae/rqvae.pt',weights_only=True,map_location='cpu'),strict=True)
    model.eval();model.requires_grad_(False)
    stub=pd.DataFrame(dict(traj_id=[p['traj_id'] for p in patterns],opath=[[] for _ in patterns]))
    loader=get_dataloader(stub,patterns,cfg['data_dir'],cfg['city'],batch_size,cfg['mbr'])
    rows=[]
    for batch in loader:
        percent,dxy,lens=model.decode(batch['codes'],batch['code_lens'],batch['sampling_type'],
            batch['gen_road_seq'],batch['road_gps'],batch['road_gps_len'])
        if not torch.isfinite(percent).all() or not torch.isfinite(dxy).all():raise ValueError('Nonfinite model targets')
        road_lens=(batch['gen_road_seq']!=0).sum(-1).tolist()
        for i,n in enumerate(lens.tolist()):
            rows.append(dict(traj_id=int(batch['traj_id'][i]),pred_percent=percent[i,:n].numpy(),
                pred_dxy=dxy[i,:n].numpy(),gen_road_seq=batch['gen_road_seq'][i,:road_lens[i]].numpy()-1))
    if [r['traj_id'] for r in rows]!=[p['traj_id'] for p in patterns]:raise ValueError('Decoder changed VAL order')
    if any(len(r['pred_percent'])!=p['decoded_point_count'] for r,p in zip(rows,patterns,strict=True)):
        raise ValueError('Decoder length differs from oracle code/length bits')
    return rows


def run(args):
    rev=revision();started=time.monotonic();torch.manual_seed(42);torch.set_num_threads(args.threads)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.experiment_id,kind='official_validation_reconstruction_diagnostic',status='running',
        phase='validate_sources',git_revision=rev,device='cpu',gpu_hours=0,seed=42,
        batch_size=args.batch_size,threads=args.threads,split='validation',output=str(out),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS']},
        started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]))
    dump_json(out/'run.json',r)
    try:
        if args.batch_size<1 or args.threads<1:raise ValueError('Positive batch and threads required')
        corpus=Path(args.corpus).resolve();cr=json.loads((corpus/'run.json').read_text())
        if cr['status']!='completed' or cr['smoke_rows']!=0:raise ValueError('Requires full frozen corpus')
        rq=Path(cr['source_run']).resolve();train=json.loads((rq/'run.json').read_text())
        if train['status']!='completed' or train['completed_epochs']!=100:raise ValueError('Requires complete100epoch RQ')
        if json.loads((rq/'checkpoint_check.json').read_text())['status']!='passed':raise ValueError('Unverified checkpoint')
        checkpoint=sha256(rq/'rqvae/rqvae.pt')
        if checkpoint!=cr['checkpoint_sha256'] or checkpoint!=train['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        cfg=yaml.safe_load((rq/'stage1_config.yaml').read_text());data=Path(cfg['data_dir'])/cfg['city']
        if cfg!=cr['config']:raise ValueError('RQ configuration differs from frozen corpus')
        prepared=json.loads((data/'run.json').read_text())
        if prepared['status']!='completed':raise ValueError('Prepared data incomplete')
        hashes={}
        for name in ['processed_validation_traj.pkl','validation_index.npy','z_score.json']:
            hashes[name]=sha256(data/name)
            if hashes[name]!=prepared['output_sha256'][name]:raise ValueError('Prepared output changed: '+name)
        for name in ['traj.parquet','rn/edge_info.csv','road_emb_128d.pt']:
            hashes[name]=sha256(data/name)
            if hashes[name]!=prepared['source_sha256'][name]:raise ValueError('Prepared source changed: '+name)
        frame_path=corpus/'llm_validation_traj.parquet';hashes['corpus_validation']=sha256(frame_path)
        if hashes['corpus_validation']!=cr['splits']['validation']['parquet_sha256']:raise ValueError('VAL corpus changed')
        frame=pd.read_parquet(frame_path)
        with (data/'processed_validation_traj.pkl').open('rb') as f:prepared_rows=pickle.load(f)
        truth={int(x['traj_id']):x for x in prepared_rows}
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id'])
        expected=sorted(map(int,raw.iloc[np.load(data/'validation_index.npy')].traj_id));del raw
        if len(truth)!=len(prepared_rows) or sorted(truth)!=expected or frame.traj_id.tolist()!=expected:
            raise ValueError('VAL raw/prepared/corpus identity sets/order differ')
        if len(expected)!=prepared['counts']['validation'] or len(expected)!=cr['splits']['validation']['samples']:
            raise ValueError('VAL population count changed')
        patterns=[dict(traj_id=int(x.traj_id),**parse_and_validate(x.desc+x.answer,cfg['num_roads'])) for x in frame.itertuples()]
        reference=[np.asarray(truth[x]['gps_seq']) for x in expected]
        norm=json.loads((data/'z_score.json').read_text())
        r.update(city=cfg['city'],corpus=str(corpus),tokenizer_run=str(rq),requested_samples=len(expected),
            source_training_revision=train['git_revision'],source_corpus_revision=cr['git_revision'],
            rq_checkpoint_sha256=checkpoint,data_sha256=hashes,config=cfg,normalization=norm,
            source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'uv.lock',
                ROOT/'src/htp_reproduction/decode.py',ROOT/'src/htp_reproduction/generation_schema.py',
                ROOT/'src/htp_reproduction/oracle_full.py',UPSTREAM/'stage3_traj_generation.py']},phase='decode_frozen_validation_codes')
        dump_json(out/'run.json',r)
        predictions=decode_targets(patterns,rq,cfg,args.batch_size)
        artifact=out/'validation_target_predictions.pkl'
        with artifact.open('wb') as f:pickle.dump(predictions,f)
        r['target_predictions_sha256']=sha256(artifact)
        pe=[];de=[]
        for pred in predictions:
            p,d=normalized_targets(truth[pred['traj_id']],norm)
            pe.append(np.asarray(pred['pred_percent'],dtype=np.float64)-p)
            de.append(np.asarray(pred['pred_dxy'],dtype=np.float64)-d)
        r['standardized_target_errors']=dict(percent_mse=float(np.mean(np.concatenate(pe)**2)),
            dxy_mse=float(np.mean(np.concatenate(de)**2)),definition='Global valid-point MSE; dxy averages both coordinates. No padding. Not mean per-trip training batch loss.')
        roads=pd.read_csv(data/'rn/edge_info.csv')
        r['variants']={}
        for variant in VARIANTS:
            r['phase']='reconstruct_'+variant;dump_json(out/'run.json',r)
            combined=combine_targets(predictions,truth,norm,variant)
            reconstructed=reconstruct_official(combined,norm,roads)
            r['variants'][variant]=paired_gps_errors(reference,[x['gps_traj'] for x in reconstructed])
            dump_json(out/'run.json',r)
            print(json.dumps(dict(variant=variant,result=r['variants'][variant])),flush=True)
        if sha256(rq/'rqvae/rqvae.pt')!=checkpoint:raise ValueError('Checkpoint changed during diagnostic')
        r.update(status='completed',phase='completed',conclusion='FullVAL frozen-model diagnostic only. True-target substitutions are oracle counterfactuals, not a new predictor or independent longitudinal/lateral decomposition. No training, TEST tuning, LLM generation, Table1 gate or H1-H4 conclusion.')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc());raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--threads',type=int,default=8)
    run(p.parse_args())
