"""Compare all three E4 students with identical frozen VAL and language budgets."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from . import stage3_e4_pilot10_eval as val
from .stage3_e4_pilot10_student_inputs import ARMS, TASKS, checked, require
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_h4_compare import generation_vector

KIND = 'stage3_e4_pilot10_comparison'
UNDERSTANDING_GAIN = .01
MAX_GENERATION_DEGRADATION = .05
EPSILON_ERROR = 1e-6
COVERAGE_TOL = 1e-12
PAIRS = (('baseline','distill'),('baseline','distill_weak'),('distill','distill_weak'))


def improvement(control, advanced):
    g0,u0 = (control[t] for t in TASKS)
    g1,u1 = (advanced[t] for t in TASKS)
    if (g0['requested_samples']!=g1['requested_samples'] or u0['requested_trips']!=u1['requested_trips']
            or g0['requested_samples']!=u0['requested_trips']
            or u0['has_next_road']['trips']!=u1['has_next_road']['trips']):
        raise ValueError('E4 requires identical denominators in both paired tasks')
    left,right = (generation_vector({'given_route':g},'given_route') for g in (g0,g1))
    readouts = {}
    for name,(a,higher) in left.items():
        b,direction = right[name]
        if (higher!=direction or any(x is not None and not math.isfinite(x) for x in (a,b))):
            raise ValueError('Matched and consistently oriented generation quality required')
        delta = (b-a)*(1 if higher else -1) if a is not None and b is not None else None
        readouts[name] = dict(reference=a,intervention=b,higher_is_better=higher,signed_gain=delta)
    htp = readouts['htp_error_E']
    coverage = readouts['valid_generation_coverage']
    generation_loss = (-htp['signed_gain']/max(abs(htp['reference']),EPSILON_ERROR)
                       if htp['signed_gain'] is not None else None)
    coverage_ok = (coverage['intervention']+COVERAGE_TOL>=
                   (1-MAX_GENERATION_DEGRADATION)*coverage['reference']
                   and coverage['intervention']>0)
    quality_pass = generation_loss is not None and generation_loss<=MAX_GENERATION_DEGRADATION+COVERAGE_TOL and coverage_ok
    roadmap = {}
    for metric in ('acc_at_1','acc_at_5'):
        a,b = (m['has_next_road'][metric] for m in (u0,u1))
        if any(x is None or not math.isfinite(x) or not 0<=x<=1 for x in (a,b)):
            raise ValueError('A valid next-road label population is required for comparison')
        roadmap[metric] = dict(reference=a,intervention=b,absolute_gain=b-a)
    u_pass = roadmap['acc_at_1']['absolute_gain']+COVERAGE_TOL>=UNDERSTANDING_GAIN
    return dict(generation=dict(requested=g0['requested_samples'],readouts=readouts,
                                relative_htp_degradation=generation_loss,coverage_passed=coverage_ok,passed=quality_pass),
                next_road=dict(requested=u0['requested_trips'],labeled=u0['has_next_road']['trips'],
                               readouts=roadmap,passed=u_pass),
                passed=quality_pass and u_pass)


def read_score(a,e,arm,task):
    name = arm+'_'+task
    path,digest = owned(getattr(a,name)),getattr(a,name+'_sha256')
    r = checked(path/'run.json',digest,e)
    require(r,dict(kind=val.KIND,operation='score',status='completed',task=task,arm=arm,variant='E3-c',
                   seed=SEED,split='validation',test_dispatch_allowed=False,type_evaluation_allowed=False,
                   language_request_only=True))
    verify_code(r,e,sources=val.sources())
    if checked(path/'metrics.json',r['metrics_sha256'],e)!=r['metrics']:
        raise ValueError('Scored E4 output metrics disagree with their receipt')
    return r


def evaluate(a,r,e):
    runs = {arm:{task:read_score(a,e,arm,task) for task in TASKS} for arm in ARMS}
    gold = runs['baseline']
    for arm,group in runs.items():
        for task,record in group.items():
            fields = ('city','packet_sha256','training_pairing','public_layout_sha256','requested','labeled','prefix_tokens')
            if any(record[k]!=gold[task][k] for k in fields):
                raise ValueError('Cross-arm physical training budget or public request changed')
        if any(group[TASKS[0]][k]!=group[TASKS[1]][k] for k in (
                'terminal_sha256','source_sft_sha256','packet_sha256','training_pairing')):
            raise ValueError('Both tasks in one E4 arm must use the exact same trained adapter')
    if len({runs[k]['given_route']['source_sft_sha256'] for k in ARMS})!=len(ARMS):
        raise ValueError('E4 arms require independently trained adapters')
    metrics = {arm:{task:x['metrics'] for task,x in group.items()} for arm,group in runs.items()}
    outcome = {f'{b}_vs_{a}':improvement(metrics[a],metrics[b]) for a,b in PAIRS}
    r.update(city=gold['given_route']['city'],packet_sha256=gold['given_route']['packet_sha256'],
             training_pairing=gold['given_route']['training_pairing'],metrics=metrics,comparisons=outcome)
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    for arm in ARMS:
        for task in TASKS:
            name = (arm+'_'+task).replace('_','-')
            p.add_argument('--'+name,type=Path,required=True)
            p.add_argument('--'+name+'-sha256',required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Comparison is CPU only')
    a.output = owned(a.output)
    git = revision()
    hashes = {k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as handle:
        handle.write('{}\n')
    e = Evidence()
    r = dict(kind=KIND,status='running',seed=SEED,split='validation',test_dispatch_allowed=False,
             git_revision=git,source_code_sha256=hashes,gpu_hours=0,type_evaluation_allowed=False,
             protocol=dict(understanding_top1_absolute_gain=UNDERSTANDING_GAIN,
                           maximum_relative_htp_error_growth=MAX_GENERATION_DEGRADATION,
                           maximum_relative_coverage_drop=MAX_GENERATION_DEGRADATION,
                           htp_relative_error_floor=EPSILON_ERROR),
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output,r)
    try:
        evaluate(a,r,e)
        if any(sha256(ROOT/k)!=h for k,h in hashes.items()):
            raise ValueError('E4 comparison code changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
