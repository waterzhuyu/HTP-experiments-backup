"""Independent terminal identity/hash/array checks for completed E5 cost audits.

Does not replay all original boundary decisions or certify rate-distortion.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT, dump_json, revision, sha256


VARIANTS = ['road_only','fixed8_road','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s']
COUNTS = {'chengdu':516534,'porto':513770}


def validate_arrays(run, arrays, expected_ids):
    n = len(expected_ids)
    if (run.get('variants') != VARIANTS or run.get('full_train_population') != n
            or run.get('full_unique_coverage') != n or run.get('processed_rows') != n):
        raise ValueError('Complete expected population and fixed variants required')
    shapes = {'traj_ids':(n,), 'observed_points':(n,), 'distance_m':(n,), 'zero_dt':(n,),
              'rq_tuples':(n,6), 'target_tokens':(n,6),
              'candidate_events':(n,4), 'accepted_events':(n,4)}
    if set(arrays) != set(shapes):
        raise ValueError('Unexpected audit arrays')
    for name, shape in shapes.items():
        x = arrays[name]
        if x.shape != shape or not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError('Invalid array shape/value: '+name)
        if name != 'distance_m' and x.dtype.kind not in 'iu':
            raise ValueError('Integer identity/count array required: '+name)
    ids = arrays['traj_ids']
    if not np.array_equal(np.sort(ids),np.sort(expected_ids)) or len(np.unique(ids)) != n:
        raise ValueError('Exact complete frozen TRAIN IDs required')
    points, tuples, costs = arrays['observed_points'], arrays['rq_tuples'], arrays['target_tokens']
    accepted, candidates = arrays['accepted_events'], arrays['candidate_events']
    if (np.any(points < 1) or np.any(tuples < 1) or np.any(tuples > points[:,None])
            or np.any(arrays['zero_dt'] >= points) or np.any(candidates < accepted)
            or np.any(candidates != candidates[:,:1])):
        raise ValueError('Invalid point/block/time/event support')
    if not np.array_equal(tuples[:,2:]-tuples[:,:1],accepted):
        raise ValueError('Accepted events do not equal added blocks')
    if np.any(tuples[:,1] < tuples[:,0]):
        raise ValueError('Fixed8 cannot merge distinct road occurrences')
    overhead = costs-5*tuples
    if np.any(overhead < 5) or np.any(overhead != overhead[:,:1]):
        raise ValueError('All layouts must preserve identical road/empty/envelope overhead')
    distance = arrays['distance_m']
    km = float(distance.sum()/1000)
    if km <= 0:
        raise ValueError('Positive complete corpus distance required')
    if (run['zero_dt_intervals'] != int(arrays['zero_dt'].sum())
            or run['zero_distance_trips'] != int(np.count_nonzero(distance==0))
            or run['total_observed_points'] != int(points.sum()) or run['total_distance_km'] != km):
        raise ValueError('Global summary differs from saved arrays')
    for j,name in enumerate(VARIANTS):
        reported=run['summary'][name]
        for field, a in [('rq_tuples',tuples[:,j]),('target_tokens',costs[:,j])]:
            derived=dict(sum=float(a.sum()),mean=float(a.mean()),min=float(a.min()),max=float(a.max()),
                quantiles={str(q):float(np.quantile(a,q)) for q in [.5,.9,.95,.99]})
            if reported[field] != derived:
                raise ValueError('Summary statistics differ: '+name+'/'+field)
        extra=dict(corpus_tokens_per_km=float(costs[:,j].sum()/km),
            target_ratio_to_road_only=float(costs[:,j].sum()/costs[:,0].sum()),
            trips_equal_road_only=int(np.count_nonzero(costs[:,j]==costs[:,0])),
            added_blocks=int((tuples[:,j]-tuples[:,0]).sum()))
        if any(reported[k] != v for k,v in extra.items()):
            raise ValueError('Rate summary differs: '+name)
    return dict(complete_unique_train_ids=n,all_array_shapes_and_counts_valid=True,
        all_saved_statistics_recomputed=True,all_layouts_share_identical_overhead=True,
        accepted_events_equal_added_blocks=True,formal_e5_result=False,
        limitations='Source/hash/identity and saved-array arithmetic verified. Original per-point boundary choices and every duration are not independently replayed here; no distortion/codebook/generation result.')


def verify(path):
    path=Path(path).resolve(); before=sha256(path/'run.json')
    run=json.loads((path/'run.json').read_text())
    city=run.get('city')
    if (run.get('status')!='completed' or run.get('kind')!='stage3_e5_full_train_rule_cost_preparation'
            or city not in COUNTS or run.get('seed')!=42 or run.get('full_train_only') is not True
            or run.get('full_train_population')!=COUNTS[city]
            or run.get('formal_hypothesis_result') is not False or run.get('actual_budget_matched') is not False
            or run.get('device')!='cpu'):
        raise ValueError('Completed full-data CPU engineering preparation required')
    checks={}
    for key in ['source_sha256','cache_sha256','tokenizer_sha256','source_code_sha256','output_sha256']:
        if not run.get(key):
            raise ValueError('Missing source/output pin set: '+key)
        for name,digest in run[key].items():
            file=(path/name if key=='output_sha256' else Path(name) if Path(name).is_absolute() else ROOT/name).resolve()
            if file in checks and checks[file]!=digest:
                raise ValueError('Conflicting source hash')
            checks[file]=digest
    for file,digest in checks.items():
        if sha256(file)!=digest:raise ValueError('Source/output changed: '+str(file))
    def named(name):
        found=[p for p in checks if p.name==name]
        if len(found)!=1:raise ValueError('Unique pinned source required: '+name)
        return found[0]
    raw=pd.read_parquet(named('traj.parquet'),columns=['traj_id']).traj_id.to_numpy()
    indices=np.load(named('train_index.npy'),allow_pickle=False)
    if (indices.shape!=(COUNTS[city],) or indices.dtype.kind not in 'iu'
            or np.any(indices<0) or np.any(indices>=len(raw)) or len(np.unique(indices))!=len(indices)):
        raise ValueError('Invalid pinned TRAIN partition')
    with np.load(path/'train_layout_costs.npz',allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    result=validate_arrays(run,arrays,raw[indices])
    for file,digest in checks.items():
        if sha256(file)!=digest:raise ValueError('Source changed during verification: '+str(file))
    if sha256(path/'run.json')!=before:raise ValueError('Producer manifest changed')
    return dict(result,city=city,experiment_id=run['experiment_id'],producer_git=run['git_revision'],
        producer_run_sha256=before,verified_files=len(checks),all_source_output_code_sha_equal=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();git=revision()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    out=dict(kind='stage3_e5_cost_terminal_verification',status='running',git_revision=git,
        source_run=str(args.run.resolve()),started_utc=datetime.now(timezone.utc).isoformat(),
        code_sha256=sha256(__file__))
    dump_json(args.output,out)
    try:
        out.update(verify(args.run));out['status']='passed'
    except BaseException as error:
        out.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        out.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(args.output,out)


if __name__=='__main__':main()
