"""Full TEST frozen-tokenizer reconstruction on CPU; never an LLM result."""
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

from .common import ROOT, UPSTREAM, dump_json, revision, sha256
from .decode import decode_records
from .generation_schema import parse_and_validate
from .official_metrics import score_population, physical_distributions


def paired_gps_errors(real, reconstructed):
    if not real or len(real) != len(reconstructed):
        raise ValueError('Paired populations must be nonempty and equal')
    errors=[];trip_means=[]
    for a,b in zip(real,reconstructed,strict=True):
        a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
        if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=2 or not len(a):
            raise ValueError('Paired native point counts or coordinate dimensions differ')
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite GPS')
        ar=np.deg2rad(a);br=np.deg2rad(b);diff=br-ar
        h=np.sin(diff[:,1]/2)**2+np.cos(ar[:,1])*np.cos(br[:,1])*np.sin(diff[:,0]/2)**2
        d=2*6371000.*np.arcsin(np.sqrt(np.clip(h,0,1)))
        errors.append(d);trip_means.append(float(d.mean()))
    e=np.concatenate(errors)
    return dict(samples=len(real),points=len(e),point_mean_m=float(e.mean()),
        point_rmse_m=float(np.sqrt(np.mean(e**2))),
        point_quantiles_m={str(q):float(np.quantile(e,q)) for q in [.5,.9,.95,.99,1]},
        equal_trip_mean_m=float(np.mean(trip_means)),
        definition='Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors.')


def run(args):
    rev=revision();started=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(args.corpus).resolve()
    r=dict(experiment_id=args.experiment_id,kind='official_oracle_codec_full',status='running',phase='validate_sources',
        git_revision=rev,corpus=str(source),output=str(out),device='cpu',gpu_hours=0,
        batch_size=args.batch_size,threads=args.threads,seed=42,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS']},
        started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        scope='Complete official TEST oracle reconstruction from the100epoch RQ. True code tuples, length bits and given route; no LLM prediction or Table1 generation-equivalence claim.')
    dump_json(out/'run.json',r)
    try:
        if args.batch_size<1 or args.threads<1:raise ValueError('Positive batch size and CPU threads required')
        torch.set_num_threads(args.threads);torch.manual_seed(42)
        corpus=json.loads((source/'run.json').read_text())
        if corpus['status']!='completed' or corpus['smoke_rows']!=0:
            raise ValueError('Requires completed full frozen corpus')
        rq=Path(corpus['source_run']).resolve();training=json.loads((rq/'run.json').read_text())
        if training['status']!='completed' or training['completed_epochs']!=100:
            raise ValueError('Requires complete100epoch RQ')
        check=json.loads((rq/'checkpoint_check.json').read_text())
        if check['status']!='passed':raise ValueError('RQ terminal verification did not pass')
        digest=sha256(rq/'rqvae/rqvae.pt')
        if digest!=corpus['checkpoint_sha256'] or digest!=training['checkpoint_sha256']:
            raise ValueError('RQ checkpoint changed')
        path=source/'llm_test_traj.parquet'
        if sha256(path)!=corpus['splits']['test']['parquet_sha256']:raise ValueError('Corpus changed')
        cfg=yaml.safe_load((rq/'stage1_config.yaml').read_text());data=Path(cfg['data_dir'])/cfg['city']
        indices=np.load(data/'test_index.npy')
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','geometry','opath','time'])
        real=raw.iloc[indices].sort_values('traj_id').reset_index(drop=True);del raw
        frame=pd.read_parquet(path)
        if frame.traj_id.tolist()!=real.traj_id.tolist() or frame.traj_id.duplicated().any():
            raise ValueError('Oracle corpus must cover every official TEST trip exactly once')
        patterns=[dict(traj_id=int(row.traj_id),**parse_and_validate(row.desc+row.answer,cfg['num_roads']))
                  for row in frame.itertuples()]
        r.update(city=cfg['city'],tokenizer_run=str(rq),source_training_revision=training['git_revision'],
            source_corpus_revision=corpus['git_revision'],rq_checkpoint_sha256=digest,
            oracle_corpus_sha256=sha256(path),test_index_sha256=sha256(data/'test_index.npy'),
            config=cfg,requested_samples=len(real),phase='cpu_decode',
            source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                [ROOT/'uv.lock',Path(__file__),ROOT/'src/htp_reproduction/decode.py',
                 ROOT/'src/htp_reproduction/generation_schema.py',ROOT/'src/htp_reproduction/official_metrics.py',
                 UPSTREAM/'stage3_traj_generation.py',UPSTREAM/'stage4_evaluation.py']})
        dump_json(out/'run.json',r)
        reconstructed=decode_records(patterns,rq,device='cpu',batch_size=args.batch_size)
        actual=[x['gps_traj'] for x in reconstructed];reference=[np.vstack(x) for x in real.geometry]
        for pattern,points,truth in zip(patterns,actual,reference,strict=True):
            if len(points)!=len(truth) or len(points)!=pattern['decoded_point_count']:
                raise ValueError('Oracle tuple/length-bit reconstruction failed')
        artifact=out/'oracle_reconstructed_trajs.pkl'
        with artifact.open('wb') as f:pickle.dump(reconstructed,f)
        r.update(phase='cpu_metrics',decoded_samples=len(reconstructed),all_lengths_match_reference=True,
            finite_gps=True,generated_artifact_sha256=sha256(artifact),
            paired_reconstruction=paired_gps_errors(reference,actual))
        dump_json(out/'run.json',r)
        roads=pd.read_csv(data/'rn/edge_info.csv')
        r['oracle_distribution_metrics']=score_population(reference,real.opath.tolist(),actual,
            [x['road_traj'] for x in reconstructed],roads,cfg['city'])
        r['oracle_distribution_metrics']['physical']=physical_distributions(reference,real.time.tolist(),actual,cfg['city'])
        if sha256(rq/'rqvae/rqvae.pt')!=digest:raise ValueError('Source checkpoint changed during replay')
        r.update(status='completed',phase='completed',
            conclusion='FullTEST oracle RQ reconstruction diagnostic only. Does not replace language generation, Table1 reproduction, or H1-H4.')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc());raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--threads',type=int,default=8)
    run(p.parse_args())
