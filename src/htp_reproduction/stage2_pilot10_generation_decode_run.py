"""Decode every selected pilot10 VAL request using its own frozen RQ model on CPU."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import pandas as pd
import torch

from .common import ROOT,dump_json,revision,sha256
from .stage2_generation_decode import MAX_POINTS
from .stage2_generation_decode_run import DECODE_SCHEMA,decode_row
from .stage2_inference_core import write_prediction_shard
from .stage2_generation_decode import EmittedDecoder
from .stage2_pilot10_model_source import load_terminal_pilot10
from .stage2_pilot10_prediction_source import Pilot10PredictionSource,INFERENCE_SOURCES
from .stage2_pilot10_inference_source import source_arguments,expected_inputs,cap_manifests,POLICY
from .stage2_pilot10_task_corpus import pin

SOURCES=sorted(set(INFERENCE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_pilot10_prediction_source','stage2_pilot10_generation_decode_run','stage2_pilot10_model_source',
    'stage2_generation_decode_run','stage2_generation_decode','stage2_decode','decode']]+[
    'third_party/htp/stage3_traj_generation.py']))
TIME_SUPPORT='Relative zero; emitted count/duration/stride tokens and public cadence only; no reference counts/times/endpoints'


def raw_arguments(a):
    if a.task!='given_route':raise ValueError('GPS decode/scoring requires given_route')
    return dict(sft_run=a.sft_run,sft_verification=a.verification,
        inputs=expected_inputs(a),cap_populations=cap_manifests(a))


def decoder_assets(raw,args):
    m=raw.record;e=raw.evidence
    model,source,provenance=load_terminal_pilot10(args.tokenizer,city=args.city,
        variant=args.variant,manifest_path=args.manifest)
    other=raw.source.source
    if (source['city']!=args.city or provenance!=m['model_provenance']
            or source['population_manifest']!=other['population_manifest']
            or source['prepared']['normalization']!=other['prepared']['normalization']):
        raise ValueError('Pilot GPS decoder differs from actual SFT tokenizer/population/normalization')
    norm=source['prepared']['normalization']
    if norm!=source['population']['normalization'] or source['normalization_fit_scope']!='selected TRAIN only':
        raise ValueError('Only authenticated selected TRAIN normalization is allowed')
    if model.training or any(p.device.type!='cpu' or p.dtype!=torch.float32 or p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen eval FP32 CPU pilot tokenizer required')
    pin(e,source['evidence'].hashes)
    roads_path=source['data']/'rn/edge_info.csv'
    e.check(roads_path,source['prepared']['source_sha256']['rn/edge_info.csv'])
    # No legacy z_score.json: inverse GPS uses exactly the selected TRAIN fit used by this model.
    decoder=EmittedDecoder(model,pd.read_csv(roads_path),source['cfg']['mbr'],norm,variant=args.variant,city=args.city)
    return decoder,source


def execute(args,r):
    raw=Pilot10PredictionSource(args.inference_run,**raw_arguments(args))
    m=raw.record;e=raw.evidence;decoder,source=decoder_assets(raw,args);n=len(raw.population)
    r.update(city=args.city,variant=args.variant,task='given_route',split='validation',
        model_provenance=m['model_provenance'],expected_inputs=expected_inputs(args),cap_populations=cap_manifests(args),
        sft_run=str(args.sft_run.resolve()),verification=str(args.verification.resolve()),
        source_corpus=str(raw.source.corpus.path),population_policy=POLICY,data_fraction=.1,
        normalization_fit_scope='selected TRAIN only',normalization=source['prepared']['normalization'],
        source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
        source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],requested_unique_samples=n,
        decoder_batch_size=1,max_generated_points=MAX_POINTS,time_support=TIME_SUPPORT,
        cadence_seconds=10. if args.city=='chengdu' else 15.,inference_seconds=m['inference_seconds'],
        formal_hypothesis_result=False,actual_budget_matched=False,test_dispatch_allowed=False,full_dispatch_allowed=False,
        shards=[],completed_samples=0,source_sha256=e.hashes.copy())
    dump_json(args.output/'run.json',r);folder=args.output/'predictions';folder.mkdir(exist_ok=False)
    statuses,failures=Counter(),Counter();points=zero_time=0;seconds=0.
    for i,chunk in enumerate(raw.chunks()):
        rows=[]
        for row in chunk:
            item=decode_row(row,decoder);rows.append(item);statuses[item['status']]+=1;seconds+=item['decode_seconds']
            if item['status']=='decoded':points+=len(item['gps_traj']);zero_time+=item['duplicate_time_intervals']
            else:failures[item['failure_reason']]+=1
        path=folder/f'chunk_{i:06d}.parquet';write_prediction_shard(path,rows,DECODE_SCHEMA)
        r['shards'].append(dict(path=str(path),rows=len(rows),sha256=sha256(path)))
        r.update(completed_samples=sum(statuses.values()),statuses=dict(statuses),failures=dict(failures))
        dump_json(args.output/'run.json',r)
        print(json.dumps(dict(completed_samples=r['completed_samples'],statuses=dict(statuses))),flush=True)
    if raw.audit is None or sum(statuses.values())!=n:raise ValueError('Incomplete authenticated pilot10 prediction population')
    e.recheck()
    r.update(selected_unique_coverage=True,decoded_samples=statuses['decoded'],valid_generation_coverage=statuses['decoded']/n,
        generated_points=points,duplicate_time_intervals=zero_time,decode_seconds=seconds,prediction_audit=raw.audit,
        source_sha256=e.hashes.copy(),output_sha256={str(p.relative_to(args.output)):sha256(p) for p in folder.iterdir()},
        limitation='Actual emitted pilot10 tokens only; invalid/capped rows retained with null GPS. Frozen CPU FP32 batch1, no reference repair. Complete selected 10% VAL only; not a quality or matched-budget conclusion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source_arguments(p)
    p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('pilot10 GPS decode must expose no GPU')
    torch.set_num_threads(1);args.output=args.output.resolve();args.inference_run=args.inference_run.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('pilot10 evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage2_pilot10_generated_gps_decode',status='running',git_revision=git,
        city=args.city,variant=args.variant,task='given_route',
        seed=42,device='cpu',cpu_threads=1,gpu_hours=0,inference_run=str(args.inference_run),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('pilot10 GPS decode implementation changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
