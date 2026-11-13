"""Extract explicit engineering rows from a complete, frozen official corpus."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import pandas as pd

from .common import dump_json,revision,sha256


def select_rows(frame,rows):
    if rows<1 or len(frame)<rows:raise ValueError('Invalid engineering subset size')
    if frame.traj_id.duplicated().any() or not frame.traj_id.is_monotonic_increasing:
        raise ValueError('Full corpus must have unique sorted trip IDs')
    return frame.iloc[:rows].copy()


def run(args):
    rev=revision();started=time.monotonic();source=Path(args.source).resolve();out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.experiment_id,kind='official_frozen_corpus_subset',status='running',
        git_revision=rev,source_corpus=str(source),output=str(out),smoke_rows=args.rows,
        seed=42,device='cpu',gpu_hours=0,started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        scope='First sorted trip IDs per split for engineering only; copy already frozen desc/answer, no new encoding or LLM fitting.')
    dump_json(out/'run.json',r)
    try:
        full=json.loads((source/'run.json').read_text())
        if full['status']!='completed' or full['kind']!='official_frozen_corpus' or full['smoke_rows']!=0:
            raise ValueError('Requires completed full official frozen corpus')
        r.update(city=full['city'],source_run=full['source_run'],checkpoint_sha256=full['checkpoint_sha256'],
            source_training_revision=full['source_training_revision'],source_corpus_revision=full['git_revision'],
            source_corpus_record_sha256=sha256(source/'run.json'),config=full['config'],splits={})
        for split in ['train','validation','test']:
            path=source/f'llm_{split}_traj.parquet';digest=sha256(path)
            if digest!=full['splits'][split]['parquet_sha256']:raise ValueError('Source parquet changed: '+split)
            frame=pd.read_parquet(path)
            if len(frame)!=full['splits'][split]['samples']:raise ValueError('Source population changed')
            subset=select_rows(frame,args.rows);target=out/path.name
            subset.to_parquet(target,index=False)
            r['splits'][split]=dict(samples=len(subset),parquet_sha256=sha256(target),source_parquet_sha256=digest,
                selection='First64 sorted native tripIDs' if args.rows==64 else f'First{args.rows} sorted native tripIDs')
        r.update(status='completed',conclusion='Engineering corpus slice only. Full official SFT must use original complete corpus; no scientific metric or generation claim.')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc());raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--experiment-id',required=True);p.add_argument('--rows',type=int,default=64)
    run(p.parse_args())
