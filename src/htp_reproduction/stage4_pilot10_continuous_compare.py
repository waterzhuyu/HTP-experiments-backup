"""Compare continuous H4 observations against the ordinary discrete H4 inputs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage4_pilot10_continuous_layout as layout
from .stage4_pilot10_h4_compare import (
    arm_cost, differences, generation_vector, read_arm, understanding_vectors,
)
from .stage4_pilot10_val_preflight import GENERATE

ARMS = ('discrete', 'continuous')
PRIMARY = dict(destination='acc_at_1', next_road='acc_at_1', travel_type='macro_f1',
               congestion='macro_f1', abnormal_stop='macro_f1')


def bind_pair(discrete, continuous, evidence):
    _, _, left, a = discrete
    _, _, right, b = continuous
    keys = ('city', 'variant', 'arm', 'val_packet_sha256', 'val_preflight_sha256', 'batch_size',
            'total_requested_predictions', 'fixed_reservation')
    contract = ('packet_sha256', 'preflight_sha256', 'config', 'base_model_sha256', 'planned_updates', 'sdpa_backend')
    if (any(left[k] != right[k] for k in keys)
            or any(a['contract'][k] != b['contract'][k] for k in contract)
            or any(a[k] != b[k] for k in ('optimizer_steps', 'trained_target_tokens', 'budget', 'model'))
            or any(key in item['contract'] for item in (a, b)
                   for key in ('token_initialization', 'backbone_initialization'))
            or a['adapter_sha256']['adapter_model.safetensors'] == b['adapter_sha256']['adapter_model.safetensors']
            or left['sft_terminal_sha256'] == right['sft_terminal_sha256']
            or a['contract'].get('continuous_inputs') is not None or left.get('continuous_inputs') is not None):
        raise ValueError('Independent fits of the ordinary discrete and continuous arms with matching H4 settings required')
    spec = b['contract'].get('continuous_inputs')
    terminal = evidence.record(owned(right['sft_terminal']))
    if spec is None or terminal.get('continuous_inputs') != spec or right.get('continuous_inputs') != spec:
        raise ValueError('The continuous variant must reach both SFT and actual VAL')
    path = owned(spec['plan']) / 'run.json'
    evidence.check(path, spec['plan_sha256'])
    plan = evidence.record(path)
    verify_code(plan, evidence, paths=code_paths(layout.__file__))
    if (plan['kind'] != layout.KIND or plan['status'] != 'completed' or plan['city'] != left['city']
            or plan['variant'] != left['variant'] or plan['seed'] != 42
            or plan['val_packet_sha256'] != left['val_packet_sha256']
            or plan['train_packet_sha256'] != a['contract']['packet_sha256']):
        raise ValueError('Matched pair and frozen continuous plan differ')
    for task, task_rows in right['tasks'].items():
        expected = plan['splits']['validation'][task]['replaced_prompt_slots'] if task in PRIMARY else 0
        if task_rows.get('continuous_prompt_slots') != expected:
            raise ValueError('Observed continuous inference did not use the complete planned slots')
    return plan, spec


def changes(first, second):
    return {k: dict(discrete=v['control'], continuous=v['joint'],
                    higher_is_better=v['higher_is_better'], signed_improvement=v['signed_improvement'],
                    relative_improvement=v['relative_improvement'])
            for k, v in differences(first, second).items()}


def compare(discrete, continuous, plan):
    a, b = (understanding_vectors(x[1]['metrics']) for x in (discrete, continuous))
    u = {task: changes(values, b[task]) for task, values in a.items()}
    g = {task: changes(generation_vector(discrete[0]['metrics'], task), generation_vector(continuous[0]['metrics'], task))
         for task in GENERATE}
    criteria = plan['comparison']
    values = [u[task][measure] for task, measure in PRIMARY.items()]
    gains = [x['signed_improvement'] for x in values]
    mean = sum(gains) / len(values) if None not in gains else None
    worst = min((x['relative_improvement'] for x in values if x['relative_improvement'] is not None), default=None)
    min_gain = criteria['minimum_mean_absolute_improvement']
    max_loss = criteria['max_single_task_relative_degradation']
    passes = None if mean is None else mean >= min_gain and (worst is None or worst >= -max_loss)
    return dict(generation=g, understanding=u, mean_primary_improvement=mean, worst_primary_relative_improvement=worst,
                clears_city_margin=passes, thresholds=criteria)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ARMS:
        p.add_argument('--' + name, nargs=4, required=True,
                       metavar=('G_RUN_JSON', 'G_SHA256', 'U_RUN_JSON', 'U_SHA256'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Continuous representation comparison is CPU only')
    out = owned(a.output)
    code = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_continuous_comparison', status='running', split='validation', seed=42,
             test_dispatch_allowed=False, gpu_hours=0, git_revision=revision(), source_code_sha256=code,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    with out.open('x') as f:
        json.dump(r, f)
    try:
        evidence = Evidence()
        discrete, continuous = (read_arm(getattr(a, name), evidence) for name in ARMS)
        plan, spec = bind_pair(discrete, continuous, evidence)
        costs = {name: arm_cost(inference, train)
                 for name, (_, _, inference, train) in zip(ARMS, (discrete, continuous), strict=True)}
        evidence.recheck()
        if any(sha256(ROOT / name) != digest for name, digest in code.items()):
            raise ValueError('Continuous comparison source changed')
        r.update(status='completed', city=plan['city'], variant=plan['variant'], arm=discrete[2]['arm'],
                 continuous_inputs=spec, metrics=compare(discrete, continuous, plan), cost=costs,
                 same_training_gpu=discrete[3]['contract']['device'] == continuous[3]['contract']['device'],
                 same_inference_gpu=discrete[2]['device'] == continuous[2]['device'],
                 source_sha256=evidence.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out, r)


if __name__ == '__main__':
    main()
