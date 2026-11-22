"""Decide a verified Porto paired ablation by its frozen two-task thresholds."""
import argparse
import math
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_poi_pilot10_eval import KIND as EVAL_KIND
from .stage3_e_poi_pilot10_pairs import CONFIG, freeze_registry
from .stage3_e_poi_pilot10_sft import utcnow


EVAL_ENTRY = ROOT / 'src/htp_reproduction/stage3_e_poi_pilot10_eval.py'
STOP = 'longest_stop_js_all_trips_extended'
TOL = 1e-12


def measure(model_a, model_b, name):
    a, b = model_a[name], model_b[name]
    if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 or x > 1+TOL for x in (a, b))):
        raise ValueError(f'Verified finite probabilities or divergences required: {name}')
    return a, b


def compare(g0, g1, n0, n1):
    """All GPS requests and a fixed subset of scored next-road labels are separate endpoints."""
    s0, s1 = measure(g0['physical'], g1['physical'], STOP)
    coverage0, coverage1 = measure(g0, g1, 'valid_generation_coverage')
    acc0, acc1 = measure(n0['has_next_road'], n1['has_next_road'], 'acc_at_1')
    top0, top1 = measure(n0['has_next_road'], n1['has_next_road'], 'acc_at_5')
    if (g0['requested_samples'] != 2422 or g1['requested_samples'] != 2422
            or n0['has_next_road']['trips'] != 2364 or n1['has_next_road']['trips'] != 2364
            or n0['requested_trips'] != 2422 or n1['requested_trips'] != 2422):
        raise ValueError('Cannot compare a changed denominator or intersected population')
    reduction = (s0-s1)/s0 if s0 > 0 else None
    generation_pass = reduction is not None and reduction+TOL >= .05 and coverage1-coverage0+TOL >= -.01
    content_pass = acc1-acc0+TOL >= .01
    return dict(generation=dict(denominator=2422, stop_js_masked=s0, stop_js_poi=s1, relative_reduction=reduction,
               valid_gps_masked=coverage0, valid_gps_poi=coverage1, coverage_delta=coverage1-coverage0,
               passed=generation_pass),
                next_road=dict(requested=2422, scored=2364, acc1_masked=acc0, acc1_poi=acc1,
                               acc1_delta=acc1-acc0, acc5_delta=top1-top0, passed=content_pass),
                joint_passed=generation_pass and content_pass,
                interpretation=('both_frozen_criteria_passed' if generation_pass and content_pass
                                else 'one_primary_criterion_passed' if generation_pass or content_pass
                                else 'neither_primary_criterion_passed'))


def checked(path, digest, task, arm, e):
    path = owned(path)
    e.check(path/'run.json', digest)
    r = e.record(path/'run.json')
    expected = dict(kind=EVAL_KIND, operation='score', status='completed', city='porto', task=task, arm=arm,
                    variant='E3-c', seed=42, split='validation', test_dispatch_allowed=False, requested=2422,
                    labeled=2422 if task=='given_route' else 2364)
    if any(r.get(k) != v for k,v in expected.items()):
        raise ValueError('Own complete actual Porto POI score required')
    verify_code(r, e, paths=code_paths(EVAL_ENTRY))
    e.check(path/'metrics.json', r['metrics_sha256'])
    if r['metrics'] != e.record(path/'metrics.json'):
        raise ValueError('Arm metrics and terminal receipt disagree')
    return r


def execute(a, e, r):
    e.check(a.corpus/'run.json', a.corpus_sha256)
    c = e.record(a.corpus/'run.json')
    if c.get('status') != 'completed' or c.get('kind') != 'stage3_porto_e_poi_pilot10_paired_corpus':
        raise ValueError('Frozen complete input pairing required')
    if freeze_registry(e) != c['protocol'] or e.hashes[str(CONFIG)] != c['source_sha256'][str(CONFIG)]:
        raise ValueError('Published POI thresholds changed after corpus construction')
    runs = {}
    for task in ('given_route','next_road'):
        for arm in ('masked','poi'):
            key = ('route' if task=='given_route' else 'next')+'_'+arm
            item = checked(getattr(a,key),getattr(a,key+'_sha256'), task, arm, e)
            if item['corpus_sha256'] != a.corpus_sha256:
                raise ValueError('One of the trained arms used a different POI pair')
            runs[key] = item
    for task in ('route','next'):
        x,y = [runs[task+'_'+arm] for arm in ('masked','poi')]
        match = ('verification_sha256','training_pairing','validation_layout_sha256','prefix_tokens')
        if any(x[key] != y[key] for key in match) or x['source_sft_sha256']==y['source_sft_sha256']:
            raise ValueError('Matched source schedule/VAL prompts and distinct adapters required')
    r.update(protocol=c['protocol']['comparison'], metrics=compare(*(runs[key]['metrics'] for key in
        ('route_masked','route_poi','next_masked','next_poi'))),
        arm_metrics={k:v['metrics'] for k,v in runs.items()})
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('corpus','route-masked','route-poi','next-masked','next-poi','output'):
        p.add_argument('--'+k, type=Path, required=True)
        if k!='output':
            p.add_argument('--'+k+'-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('POI score comparison is CPU only')
    a.corpus,a.output = owned(a.corpus),owned(a.output)
    git = revision()
    hashes = {k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        f.write('{}\n')
    e = Evidence()
    r = dict(kind='stage3_porto_e_poi_pilot10_comparison',status='running',city='porto',seed=42,split='validation',
             test_dispatch_allowed=False,gpu_hours=0,git_revision=git,source_code_sha256=hashes,started_utc=utcnow(),
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output,r)
    try:
        execute(a,e,r)
        if any(sha256(ROOT/k)!=h for k,h in hashes.items()):
            raise ValueError('Pair comparison source changed')
        r.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=utcnow()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
