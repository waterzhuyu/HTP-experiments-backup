"""Decode every complete E5 VAL request using its own frozen RQ model on CPU."""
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
from .stage3_e5 import E5Rule
from .stage3_e5_io import E5EmittedDecoder
from .stage3_e5_model_source import load_terminal_e5
from .stage3_e5_prediction_source import E5PredictionSource,INFERENCE_SOURCES
from .stage3_e5_task_corpus import pin_hashes

SOURCES=sorted(set(INFERENCE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage3_e5_prediction_source','stage3_e5_generation_decode_run','stage3_e5_io','stage3_e5_model_source',
    'stage2_generation_decode_run','stage2_generation_decode','stage2_decode','decode']]+[
    'third_party/htp/stage3_traj_generation.py']))
TIME_SUPPORT='Relative zero; emitted duration representatives and public cadence only; no reference counts/times/endpoints'


def decoder_assets(raw,args):
    m=raw.record;e=raw.evidence
    rule=None if m['rule'] is None else E5Rule(**m['rule'])
    corpus=raw.source.corpus.record['source_corpus']
    model,source,loaded_rule,provenance=load_terminal_e5(corpus,args.tokenizer,
        expected_rule=rule,paired_protocol_path=args.paired_protocol)
    if (source['city']!=args.city or loaded_rule!=rule or provenance!=m['model_provenance']
            or source['corpus']!=raw.source.source['corpus']):
        raise ValueError('E5 GPS decoder differs from the actual SFT answer tokenizer')
    pin_hashes(e,source['evidence'].hashes)
    roads_path=source['data']/'rn/edge_info.csv';norm_path=source['data']/'z_score.json'
    e.check(roads_path,source['prepared']['source_sha256']['rn/edge_info.csv'])
    e.check(norm_path,source['prepared']['output_sha256']['z_score.json'])
    decoder=E5EmittedDecoder(model,pd.read_csv(roads_path),source['cfg']['mbr'],json.loads(norm_path.read_text()),city=args.city)
    return decoder,source


def execute(args,r):
    raw=E5PredictionSource(args.inference_run,city=args.city,task='given_route',tokenizer_run=args.tokenizer,
        rule_name=args.rule,rules_config=args.rules_config,paired_protocol=args.paired_protocol)
    m=raw.record;e=raw.evidence;decoder,source=decoder_assets(raw,args);n=len(raw.population)
    r.update(city=args.city,variant='E5',task='given_route',split=m['split'],rule_name=m['rule_name'],rule=m['rule'],
        model_provenance=m['model_provenance'],tokenizer_run=m['tokenizer_run'],paired_protocol=m['paired_protocol'],
        rules_config=m['rules_config'],source_corpus=str(source['corpus']),
        source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
        source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],requested_unique_samples=n,
        decoder_batch_size=1,max_generated_points=MAX_POINTS,time_support=TIME_SUPPORT,
        cadence_seconds=10. if args.city=='chengdu' else 15.,inference_seconds=m['inference_seconds'],
        formal_hypothesis_result=False,actual_budget_matched=False,test_dispatch_allowed=False,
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
    if raw.audit is None or sum(statuses.values())!=n:raise ValueError('Incomplete authenticated E5 prediction population')
    e.recheck()
    r.update(full_unique_coverage=True,decoded_samples=statuses['decoded'],valid_generation_coverage=statuses['decoded']/n,
        generated_points=points,duplicate_time_intervals=zero_time,decode_seconds=seconds,prediction_audit=raw.audit,
        source_sha256=e.hashes.copy(),output_sha256={str(p.relative_to(args.output)):sha256(p) for p in folder.iterdir()},
        limitation='Actual emitted E5 tuples only; invalid/capped rows retained with null GPS. Frozen CPU FP32 batch1, no reference repair. Complete VAL only; not a quality or matched-budget conclusion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('E5 GPS decode must expose no GPU')
    torch.set_num_threads(1);args.output=args.output.resolve();args.inference_run=args.inference_run.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('E5 evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage3_e5_full_generated_gps_decode',status='running',git_revision=git,
        city=args.city,variant='E5',task='given_route',rule_name=args.rule,tokenizer_run=str(args.tokenizer.resolve()),
        paired_protocol=str(args.paired_protocol.resolve()),rules_config=str(args.rules_config.resolve()),
        seed=42,device='cpu',cpu_threads=1,gpu_hours=0,inference_run=str(args.inference_run),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('E5 GPS decode implementation changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
