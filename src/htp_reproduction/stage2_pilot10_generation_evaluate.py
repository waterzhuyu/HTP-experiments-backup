"""Score complete Pilot10 VAL generations, retaining malformed and capped requests."""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import torch

from .common import ROOT,dump_json,revision,sha256
from .stage2_pilot10_generation_decode_run import source_arguments,raw_arguments,expected_inputs,cap_manifests,POLICY
from .stage2_generation_metrics import score_generated_population
from .stage2_pilot10_decoded_source import Pilot10DecodedSource,DECODE_SOURCES
from .stage2_pilot10_task_corpus import pin

SOURCES=sorted(set(DECODE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_pilot10_decoded_source','stage2_pilot10_generation_evaluate',
    'stage2_generation_metrics','official_metrics']]+['third_party/htp/stage4_evaluation.py']))


def reference_rows(source,split):
    """Scoring-only selected VAL references; IDs are checked at their original physical rows."""
    if split!='validation':raise ValueError('Pilot quality evaluation is VAL-only')
    ids=np.asarray(source['ids'][split],dtype=np.int64);positions=np.asarray(source['indices'][split],dtype=np.int64)
    if (ids.ndim!=1 or positions.shape!=ids.shape or len(ids)==0 or np.any(np.diff(ids)<=0)
            or len(np.unique(positions))!=len(ids) or np.any(positions<0)):
        raise ValueError('Unique canonical selected VAL population required')
    path=source['data']/'traj.parquet';e=source['evidence']
    e.check(path,source['prepared']['source_sha256']['traj.parquet'])
    expected=dict(zip(positions.tolist(),ids.tolist(),strict=True));result=[];offset=0;parquet=pq.ParquetFile(path)
    if max(expected)>=parquet.metadata.num_rows:raise ValueError('Pilot reference row outside source')
    for group in range(parquet.num_row_groups):
        end=offset+parquet.metadata.row_group(group).num_rows
        selected=sorted(i for i in expected if offset<=i<end)
        if selected:
            table=parquet.read_row_group(group,columns=['traj_id','geometry','opath','time'])
            for position,row in zip(selected,table.take([i-offset for i in selected]).to_pylist(),strict=True):
                if row['traj_id']!=expected[position]:raise ValueError('Selected reference physical row/ID differs')
                result.append(dict(traj_id=row['traj_id'],gps_traj=np.asarray(row['geometry']),
                    road_traj=np.asarray(row['opath']),timestamps_s=np.asarray(row['time'])))
        offset=end
    result.sort(key=lambda r:r['traj_id'])
    if not np.array_equal([r['traj_id'] for r in result],ids):raise ValueError('Selected reference coverage differs')
    e.recheck();return result


def execute(args,r):
    decoded=Pilot10DecodedSource(args.decode_run,inference_run=args.inference_run,**raw_arguments(args))
    d=decoded.record;raw=decoded.raw;m=raw.record;e=decoded.evidence;source=raw.source.source;split=m['split']
    roads_path=source['data']/'rn/edge_info.csv';e.check(roads_path,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads=pd.read_csv(roads_path)
    # Separate scoring stage only: references cannot reach raw inference or decoder.
    references=reference_rows(source,split)
    pin(e,source['evidence'].hashes)
    metrics=score_generated_population(references,(row for chunk in decoded.chunks() for row in chunk),roads,args.city)
    if decoded.audit is None:raise ValueError('Pilot10 decoded verification not exhausted')
    counts=dict(requested_samples=len(raw.population),decoded_samples=d['decoded_samples'],
        valid_generation_coverage=d['valid_generation_coverage'],failure_reasons=d['failures'],statuses=d['statuses'])
    if any(metrics.get(k)!=v for k,v in counts.items()):raise ValueError('Pilot quality population differs from decoder accounting')
    if not math.isclose(metrics['decode_seconds'],d['decode_seconds'],rel_tol=1e-12,abs_tol=1e-6):
        raise ValueError('Pilot quality decoding-time accounting differs')
    e.recheck();dump_json(args.output/'metrics.json',metrics)
    r.update(city=args.city,variant=args.variant,task='given_route',split=split,population_policy=POLICY,data_fraction=.1,
        expected_inputs=expected_inputs(args),cap_populations=cap_manifests(args),model_provenance=m['model_provenance'],
        source_decode_id=d['experiment_id'],source_decode_git=d['git_revision'],
        source_decode_run_sha256=e.hashes[str(decoded.path/'run.json')],source_inference_id=m['experiment_id'],
        source_inference_git=m['git_revision'],source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],
        metrics=metrics,metrics_sha256=sha256(args.output/'metrics.json'),decoded_audit=decoded.audit,
        selected_unique_coverage=len(raw.population),inference_seconds=m['inference_seconds'],
        mean_inference_seconds_per_trip=m['mean_inference_seconds_per_trip'],source_decode_seconds=d['decode_seconds'],
        source_sha256=e.hashes.copy(),formal_hypothesis_result=False,actual_budget_matched=False,test_dispatch_allowed=False,full_dispatch_allowed=False,
        reference_access='Scorer only, after completed raw/decode manifests and artifact hashes; saved rows revalidated during scoring',
        limitation='Fixed 10% selected VAL exploration only, not paired quality/budget evidence. Spatial HTP8/PR-Wm uses all selected references with available generated geometry and explicit coverage. Physical histograms retain failures/invalid-time/no-interval mass; original matching/split limitations remain.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source_arguments(p)
    p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--decode-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Pilot10 quality scoring must expose no GPU')
    torch.set_num_threads(1);args.output=args.output.resolve();args.decode_run=args.decode_run.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('Pilot10 evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage2_pilot10_generation_evaluation',status='running',git_revision=git,
        city=args.city,variant=args.variant,task='given_route',
        seed=42,device='cpu',cpu_threads=1,gpu_hours=0,decode_run=str(args.decode_run),inference_run=str(args.inference_run.resolve()),
        sft_run=str(args.sft_run.resolve()),verification=str(args.verification.resolve()),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Pilot10 quality evaluator implementation changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
