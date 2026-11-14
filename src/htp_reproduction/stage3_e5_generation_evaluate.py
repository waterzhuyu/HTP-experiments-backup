"""Score complete E5 VAL generations, retaining malformed and capped requests."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import traceback

import pandas as pd
import torch

from .common import ROOT,dump_json,revision,sha256
from .stage2_generation_evaluate import reference_rows
from .stage2_generation_metrics import score_generated_population
from .stage3_e5_decoded_source import E5DecodedSource,DECODE_SOURCES

SOURCES=sorted(set(DECODE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage3_e5_decoded_source','stage3_e5_generation_evaluate','stage2_generation_evaluate',
    'stage2_generation_metrics','official_metrics']]+['third_party/htp/stage4_evaluation.py']))


def execute(args,r):
    decoded=E5DecodedSource(args.decode_run,city=args.city,tokenizer_run=args.tokenizer,
        rule_name=args.rule,rules_config=args.rules_config,paired_protocol=args.paired_protocol)
    d=decoded.record;raw=decoded.raw;m=raw.record;e=decoded.evidence;source=raw.source.source;split=m['split']
    roads_path=source['data']/'rn/edge_info.csv';e.check(roads_path,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads=pd.read_csv(roads_path)
    # Separate scoring stage only: references cannot reach raw inference or decoder.
    references=reference_rows(source,split)
    metrics=score_generated_population(references,(row for chunk in decoded.chunks() for row in chunk),roads,args.city)
    if decoded.audit is None:raise ValueError('E5 decoded verification not exhausted')
    e.recheck();dump_json(args.output/'metrics.json',metrics)
    r.update(city=args.city,variant='E5',task='given_route',split=split,rule_name=m['rule_name'],rule=m['rule'],
        model_provenance=m['model_provenance'],source_decode_id=d['experiment_id'],source_decode_git=d['git_revision'],
        source_decode_run_sha256=e.hashes[str(decoded.path/'run.json')],source_inference_id=m['experiment_id'],
        source_inference_git=m['git_revision'],source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],
        metrics=metrics,metrics_sha256=sha256(args.output/'metrics.json'),decoded_audit=decoded.audit,
        full_unique_coverage=len(raw.population),inference_seconds=m['inference_seconds'],
        mean_inference_seconds_per_trip=m['mean_inference_seconds_per_trip'],source_decode_seconds=d['decode_seconds'],
        source_sha256=e.hashes.copy(),formal_hypothesis_result=False,actual_budget_matched=False,test_dispatch_allowed=False,
        reference_access='Scorer only, after completed raw/decode manifests and artifact hashes; all saved rows revalidated during scoring',
        limitation='Single full-VAL population, not paired quality/budget evidence. Spatial HTP8/PR-Wm compares all references with available generated geometry, explicit coverage; physical histograms retain failed/invalid-time/no-interval outcomes. Original matching/split limitations remain.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decode-run',type=Path,required=True);p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('E5 quality scoring must expose no GPU')
    torch.set_num_threads(1);args.output=args.output.resolve();args.decode_run=args.decode_run.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('E5 evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage3_e5_full_generation_evaluation',status='running',git_revision=git,
        city=args.city,variant='E5',task='given_route',rule_name=args.rule,tokenizer_run=str(args.tokenizer.resolve()),
        paired_protocol=str(args.paired_protocol.resolve()),rules_config=str(args.rules_config.resolve()),
        seed=42,device='cpu',cpu_threads=1,gpu_hours=0,decode_run=str(args.decode_run),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('E5 quality evaluator implementation changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
