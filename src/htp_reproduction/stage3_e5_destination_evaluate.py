"""Score every E5 destination prediction; labels are loaded only after inference."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from .common import ROOT,dump_json,revision,sha256
from .stage2_destination_evaluate import evaluate_rows
from .stage2_destination_labels import load_destination_targets
from .stage3_e5_prediction_source import E5PredictionSource,INFERENCE_SOURCES
from .stage3_e5_task_corpus import pin_hashes

SOURCES=sorted(set(INFERENCE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage3_e5_prediction_source','stage3_e5_destination_evaluate','stage2_destination_evaluate',
    'stage2_destination_labels','stage2_destination']]))


def execute(args,r):
    source=E5PredictionSource(args.inference_run,city=args.city,task='destination',tokenizer_run=args.tokenizer,
        rule_name=args.rule,rules_config=args.rules_config,paired_protocol=args.paired_protocol)
    m=source.record;e=source.evidence;split=m['split']
    labels=args.labels or ROOT/'artifacts/stage2_destination'/f'stage2_{args.city}_full_destination_labels_seed42_attempt1'
    saved=e.record(labels/'run.json')
    targets,reps,record=load_destination_targets(labels,split,corpus_path=ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42')
    if saved!=record or not np.array_equal(targets.traj_ids,source.population.ids):raise ValueError('E5 label source/complete ID population differs')
    for key in ['source_sha256','source_code_sha256','output_sha256']:
        pin_hashes(e,record[key],root=labels if key=='output_sha256' else ROOT)
    metrics=evaluate_rows(source.chunks(),targets,reps)
    if source.audit is None:raise ValueError('E5 raw prediction verification not exhausted')
    e.recheck()
    r.update(city=args.city,variant='E5',task='destination',split=split,rule_name=m['rule_name'],rule=m['rule'],
        model_provenance=m['model_provenance'],source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
        source_inference_run_sha256=e.hashes[str(source.path/'run.json')],metrics=metrics,prediction_audit=source.audit,
        full_unique_coverage=len(source.population),train_unseen_target_rows=record['splits'][split]['unseen_train_road_labels'],
        inference_seconds=m['inference_seconds'],mean_inference_seconds_per_trip=m['mean_inference_seconds_per_trip'],
        source_sha256=e.hashes.copy(),formal_hypothesis_result=False,actual_budget_matched=False,
        limitation='Complete actual VAL destination predictions only, failure/unseen roads retained. No matched-budget or E5 scientific conclusion; labels inherit original matching error.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--labels',type=Path)
    p.add_argument('--city',choices=['chengdu','porto'],required=True);p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('E5 destination scoring must expose no GPU')
    args.output=args.output.resolve();args.inference_run=args.inference_run.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('E5 evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage3_e5_full_destination_evaluation',status='running',git_revision=git,
        city=args.city,variant='E5',task='destination',rule_name=args.rule,tokenizer_run=str(args.tokenizer.resolve()),
        paired_protocol=str(args.paired_protocol.resolve()),rules_config=str(args.rules_config.resolve()),
        seed=42,device='cpu',gpu_hours=0,inference_run=str(args.inference_run),started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',r)
    try:
        execute(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('E5 destination evaluator source changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
