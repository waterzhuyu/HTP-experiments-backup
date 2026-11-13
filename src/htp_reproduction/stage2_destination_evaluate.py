"""CPU full-population destination evaluation; labels enter only after inference."""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT,dump_json,revision,sha256
from .h1_sources import CITY_COUNTS,Evidence
from .stage2_destination import DestinationMetrics
from .stage2_destination_labels import load_destination_targets
from .stage2_inference_core import DESTINATION_SCHEMA
from .stage2_inference_run import SOURCES as INFERENCE_SOURCES


SOURCES=[*INFERENCE_SOURCES,'src/htp_reproduction/stage2_destination_evaluate.py']
MATCH_STATUSES={'matched','unmatched_no_candidate','unmatched_disconnected'}


def evaluate_rows(chunks,targets,representatives):
    metrics=DestinationMetrics(targets,representatives);mass_sum=0.;unrestricted_valid=0;unrestricted_hit=0;count=0
    for rows in chunks:
        if not rows:raise ValueError('Empty prediction chunk')
        ids=[r['traj_id'] for r in rows];top=[r['top_road_ids'] for r in rows]
        for row in rows:
            logs=np.asarray(row['conditional_road_log_probs']);mass=row['road_probability_mass'];flag=row['unconstrained_top1_is_road']
            if (row['match_status'] not in MATCH_STATUSES or logs.shape!=(5,) or not np.isfinite(logs).all()
                    or np.any(logs>1e-6) or np.any(np.diff(logs)>1e-6) or np.exp(logs).sum()>1+1e-5
                    or not isinstance(mass,(int,float)) or not math.isfinite(mass) or not 0<=mass<=1+1e-5
                    or type(flag) is not bool):raise ValueError('Invalid destination confidence/matching diagnostics')
        metrics.update(ids,top,matched_input=np.array([r['match_status']=='matched' for r in rows],dtype=bool))
        positions=np.searchsorted(metrics.targets.traj_ids,ids)
        for pos,row in zip(positions,rows,strict=True):
            mass_sum+=row['road_probability_mass'];unrestricted_valid+=int(row['unconstrained_top1_is_road'])
            unrestricted_hit+=int(row['unconstrained_top1_is_road'] and metrics.hit1[pos])
        count+=len(rows)
    result=metrics.finalize()
    result.update(mean_road_probability_mass=mass_sum/count,unconstrained_top1_road_rate=unrestricted_valid/count,
        unconstrained_top1_acc=unrestricted_hit/count,
        ranking_policy='Primary Acc@1/5 over complete static road vocabulary; unconstrained top1 diagnostics also retained')
    return result


def execute(args,r):
    e=Evidence();source=args.inference_run;manifest=e.record(source/'run.json');city=manifest.get('city');split=manifest.get('split')
    if city not in CITY_COUNTS or split not in ['validation','test']:raise ValueError('Known full VAL/TEST city required')
    count=CITY_COUNTS[city][split]
    expected=dict(kind='stage2_full_task_inference',status='completed',task='destination',seed=42,
        completed_samples=count,requested_unique_samples=count,full_unique_coverage=True)
    if any(manifest.get(k)!=v for k,v in expected.items()):raise ValueError('Completed full destination inference required')
    for name,digest in manifest['source_code_sha256'].items():e.check(ROOT/name,digest)
    for name,digest in manifest['source_sha256'].items():e.check(name,digest)
    actual={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file() and p.name!='run.json'}
    if actual!=set(manifest['output_sha256']):raise ValueError('Incomplete/unrecorded inference files')
    for name,digest in manifest['output_sha256'].items():e.check(source/name,digest)
    label_path=args.labels or ROOT/'artifacts/stage2_destination'/f'stage2_{city}_full_destination_labels_seed42_attempt1'
    labels=e.record(label_path/'run.json')
    targets,reps,label_record=load_destination_targets(label_path,split,corpus_path=ROOT/f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    if labels!=label_record:raise ValueError('Destination label manifest changed')
    for name,digest in labels['output_sha256'].items():e.check(label_path/name,digest)
    if len(manifest['shards'])!=math.ceil(count/1024):raise ValueError('Incomplete prediction shard schedule')
    def chunks():
        for index,shard in enumerate(manifest['shards']):
            path=source/'predictions'/f'chunk_{index:06d}.parquet'
            if Path(shard['path']).resolve()!=path or shard['rows']!=min(1024,count-index*1024):
                raise ValueError('Prediction shard path/population differs')
            e.check(path,shard['sha256']);table=pq.read_table(path)
            if not table.schema.equals(DESTINATION_SCHEMA,check_metadata=False) or table.num_rows!=shard['rows']:
                raise ValueError('Destination prediction schema/rows differ')
            yield table.to_pylist()
    result=evaluate_rows(chunks(),targets,reps);e.recheck()
    r.update(city=city,variant=manifest['variant'],split=split,source_inference_id=manifest['experiment_id'],
        source_inference_git=manifest['git_revision'],source_inference_run_sha256=e.hashes[str(source/'run.json')],
        metrics=result,full_unique_coverage=count,train_unseen_target_rows=labels['splits'][split]['unseen_train_road_labels'],
        inference_seconds=manifest['inference_seconds'],mean_inference_seconds_per_trip=manifest['mean_inference_seconds_per_trip'],
        source_sha256=e.hashes.copy(),formal_hypothesis_result=False,actual_budget_matched=False,
        limitation='Actual full destination predictions, separate from engineering checks. No paired E3/H2 conclusion or matched inference budget; endpoint labels inherit original matching errors.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--labels',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();git=revision();start=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Destination scoring must expose no GPU')
    args.inference_run=args.inference_run.resolve();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    if args.labels:args.labels=args.labels.resolve()
    r=dict(experiment_id=args.output.name,kind='stage2_full_destination_evaluation',status='running',git_revision=git,
        seed=42,device='cpu',gpu_hours=0,inference_run=str(args.inference_run),started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_destination_evaluate',*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Destination evaluator changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
