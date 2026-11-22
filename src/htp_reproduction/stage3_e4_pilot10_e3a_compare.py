"""Compare the same three E4 students across all four required validation tasks."""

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
from .stage3_e4_pilot10_compare import MAX_GENERATION_DEGRADATION, PAIRS, UNDERSTANDING_GAIN, improvement
from . import stage3_e4_pilot10_e3a_packet as pack
from . import stage3_e4_pilot10_e3a_val as val
from .stage3_e4_pilot10_student_inputs import ARMS, checked, require
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e4_pilot10_e3a_comparison'


def metrics_pair(left,right):
    result = improvement(left,right)
    gains = [result['next_road']['readouts']['acc_at_1']['absolute_gain']]
    for name in val.BINARY:
        a,b = left[name],right[name]
        for field in ('requested','labeled','unsupported','class_ids','support'):
            if a[field]!=b[field]:
                raise ValueError(f'Paired {name} label population differs in {field}')
        if a['requested'] != result['next_road']['requested'] or a['labeled']<=0:
            raise ValueError(f'{name} does not share the complete requested VAL cohort')
        readouts = {}
        for key in ('macro_f1','accuracy'):
            old,new = a[key],b[key]
            if any(x is None or not math.isfinite(x) or not 0<=x<=1 for x in (old,new)):
                raise ValueError(f'Invalid {name} {key}')
            readouts[key] = dict(reference=old,intervention=new,absolute_gain=new-old)
        gains.append(readouts['macro_f1']['absolute_gain'])
        result[name] = dict(requested=a['requested'],labeled=a['labeled'],readouts=readouts,
                            invalid_labeled_baseline=a['invalid_labeled_predictions'],
                            invalid_labeled_intervention=b['invalid_labeled_predictions'])
    mean = sum(gains)/len(gains)
    result['understanding'] = dict(metric='mean of next-road Acc@1 and the two rhythm macro-F1 gains',
                                   absolute_gain=mean,passed=mean+1e-12>=UNDERSTANDING_GAIN)
    result['passed'] = result['understanding']['passed'] and result['generation']['passed']
    return result


def compare(a,r,e):
    runs = {}
    for arm in ARMS:
        root = owned(getattr(a,arm))
        score = checked(root/'run.json',getattr(a,arm+'_sha256'),e)
        require(score,dict(kind=val.KIND,status='completed',operation='score',variant=pack.VARIANT,
                           seed=SEED,split='validation',arm=arm,test_dispatch_allowed=False,
                           type_evaluation_allowed=False,excluded_evaluation_tasks=list(pack.EVAL_EXCLUDED)))
        verify_code(score,e,sources=val.sources())
        if (checked(root/'metrics.json',score['metrics_sha256'],e)!=score['metrics']
                or set(score['metrics'])!=set(pack.TASKS)):
            raise ValueError('All four score readouts must be authenticated')
        runs[arm] = score
    base = runs['baseline']
    fields = ('city','train_packet_sha256','val_packet_sha256','prompt_contract','validation_supported','training_pairing')
    if any(any(score[key]!=base[key] for key in fields) for score in runs.values()):
        raise ValueError('All E4 arms must share TRAIN/regime/VAL access and output budgets')
    if len({score['source_sft_sha256'] for score in runs.values()})!=len(ARMS):
        raise ValueError('Paired E4 arms require independently trained students')
    all_metrics = {arm:score['metrics'] for arm,score in runs.items()}
    r.update(city=base['city'],train_packet_sha256=base['train_packet_sha256'],val_packet_sha256=base['val_packet_sha256'],
             training_pairing=base['training_pairing'],metrics=all_metrics,
             comparisons={f'{b}_vs_{a}':metrics_pair(all_metrics[a],all_metrics[b]) for a,b in PAIRS})
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    for arm in ARMS:
        key=arm.replace('_','-')
        p.add_argument('--'+key,type=Path,required=True)
        p.add_argument('--'+key+'-sha256',required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Comparison is CPU only')
    a.output=owned(a.output)
    hashes={name:sha256(ROOT/name) for name in code_paths(__file__)}
    with a.output.open('x') as f:
        f.write('{}\n')
    e = Evidence()
    r=dict(kind=KIND,status='running',variant=pack.VARIANT,seed=SEED,split='validation',gpu_hours=0,
           test_dispatch_allowed=False,git_revision=revision(),source_code_sha256=hashes,type_evaluation_allowed=False,
           protocol=dict(understanding_equal_weight_absolute_gain=UNDERSTANDING_GAIN,
                         maximum_relative_htp_error_growth=MAX_GENERATION_DEGRADATION,
                         maximum_relative_coverage_drop=MAX_GENERATION_DEGRADATION),
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
           started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output,r)
    try:
        compare(a,r,e)
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('Comparison implementation changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
