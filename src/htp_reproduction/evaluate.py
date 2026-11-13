"""Full TEST evaluation using unchanged official HTP functions and honest coverage."""
import argparse
import json
from pathlib import Path
import pickle
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd
import yaml

from .common import UPSTREAM,dump_json,revision,sha256
from .official_metrics import score_population,paper_gate,physical_distributions


def run(args):
    rev=revision();started=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(args.decode_run).resolve();dec=json.loads((source/'run.json').read_text())
    r=dict(experiment_id=args.experiment_id,kind='official_full_evaluation',status='running',git_revision=rev,
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        decode_run=str(source),city=dec['city'],output=str(out),gpu_hours=0)
    dump_json(out/'run.json',r)
    try:
        if dec['status']!='completed':raise ValueError('GPS decoding incomplete')
        if sha256(source/'generated_trajs.pkl')!=dec['generated_trajs_sha256']:raise ValueError('GPS artifact changed')
        with (source/'generated_trajs.pkl').open('rb') as f:generated=pickle.load(f)
        cfg=yaml.safe_load((Path(dec['tokenizer_run'])/'stage1_config.yaml').read_text())
        data=Path(cfg['data_dir'])/cfg['city'];indices=np.load(data/'test_index.npy')
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','geometry','opath','time'])
        real=raw.iloc[indices].reset_index(drop=True)
        if dec['generation_limit']:
            # Corpus rows are sorted by trip ID; engineering subset follows it.
            real=real.sort_values('traj_id').iloc[:dec['generation_limit']].reset_index(drop=True)
        ids=[int(x['traj_id']) for x in generated];expected=set(map(int,real.traj_id))
        if len(ids)!=len(set(ids)) or not set(ids)<=expected:raise ValueError('Generated IDs are duplicated or outside requested TEST')
        if len(expected)!=dec['requested_unique']:raise ValueError('Requested generation population changed')
        roads=pd.read_csv(data/'rn/edge_info.csv')
        scores=score_population([np.vstack(x) for x in real.geometry],real.opath.tolist(),
            [x['gps_traj'] for x in generated],[x['road_traj'] for x in generated],roads,cfg['city'])
        scores['physical']=physical_distributions([np.vstack(x) for x in real.geometry],real.time.tolist(),
            [x['gps_traj'] for x in generated],cfg['city'])
        full=not dec['generation_limit'] and set(ids)==expected
        r.update(metrics=scores,coverage=len(ids)/len(expected),full_official_test=full,
            missing_requested_trips=len(expected-set(ids)),generation_limit=dec['generation_limit'],
            paper_comparison=paper_gate(scores['htp8'],cfg['city'],full),
            upstream_metrics_sha256=sha256(UPSTREAM/'stage4_evaluation.py'),
            generated_trajs_sha256=dec['generated_trajs_sha256'],test_index_sha256=sha256(data/'test_index.npy'),
            status='completed',
            scope='Engineering subset only' if dec['generation_limit'] else 'All requested TEST real trajectories vs all valid generated trajectories; coverage reported separately')
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--decode-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    run(p.parse_args())
