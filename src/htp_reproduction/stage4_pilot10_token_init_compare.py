"""Compare trained codebook-projected rows against the norm-matched random control."""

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
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_h4_compare import (
    arm_cost, differences, generation_vector, read_arm, understanding_vectors,
)
from .stage4_pilot10_token_initialization import SCHEMES, SEED
from .stage4_pilot10_val_preflight import GENERATE


def comparable(control, treatment, evidence):
    _, _, left, a = control
    _, _, right, b = treatment
    shared = ('city', 'variant', 'arm', 'val_packet', 'val_packet_sha256', 'val_preflight_sha256',
              'fixed_reservation', 'total_requested_predictions', 'batch_size')
    contract = ('packet_sha256', 'preflight_sha256', 'config', 'base_model_sha256', 'planned_updates', 'sdpa_backend')
    if (any(left[k] != right[k] for k in shared)
            or any(a['contract'][k] != b['contract'][k] for k in contract)
            or any(a[k] != b[k] for k in ('optimizer_steps', 'trained_target_tokens', 'budget', 'model'))
            or left['sft_terminal_sha256'] == right['sft_terminal_sha256']
            or a['adapter_sha256']['adapter_model.safetensors'] == b['adapter_sha256']['adapter_model.safetensors']):
        raise ValueError('Need two independent fits with the same model, samples, optimizer schedule and VAL')
    plans = []
    for (inference, train), scheme in zip(((left, a), (right, b)), SCHEMES, strict=True):
        initialization = train['contract'].get('token_initialization')
        terminal = evidence.record(owned(inference['sft_terminal']))
        if (not initialization or initialization.get('scheme') != scheme
                or terminal.get('token_initialization') != initialization):
            raise ValueError('Missing independent certification for the requested initialization')
        plans.append({k: v for k, v in initialization.items() if k != 'scheme'})
    if plans[0] != plans[1]:
        raise ValueError('Both initializations must use the same row and norm plan')
    return plans[0]


def changes(control, treatment):
    return {k: dict(random=v['control'], projected=v['joint'], higher_is_better=v['higher_is_better'],
                    signed_improvement=v['signed_improvement'], relative_improvement=v['relative_improvement'])
            for k, v in differences(control, treatment).items()}


def scores(control, treatment):
    a, b = (understanding_vectors(x[1]['metrics']) for x in (control, treatment))
    return dict(generation={t: changes(generation_vector(control[0]['metrics'], t),
                                       generation_vector(treatment[0]['metrics'], t)) for t in GENERATE},
                understanding={t: changes(values, b[t]) for t, values in a.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for scheme in SCHEMES:
        parser.add_argument('--' + scheme, required=True, nargs=4,
                            metavar=('G_RUN_JSON', 'G_SHA256', 'U_RUN_JSON', 'U_SHA256'))
    parser.add_argument('--output', required=True, type=Path)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Paired token initialization comparison is CPU only')
    output = owned(a.output)
    hashes = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_token_init_comparison', status='running', split='validation', seed=SEED,
             test_dispatch_allowed=False, gpu_hours=0, git_revision=revision(), source_code_sha256=hashes,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    with output.open('x') as f:
        json.dump(r, f)
    try:
        e = Evidence()
        control, treatment = (read_arm(getattr(a, scheme), e) for scheme in SCHEMES)
        plan = comparable(control, treatment, e)
        i = control[2]
        costs = {name: arm_cost(inference, train)
                 for name, (_, _, inference, train) in zip(SCHEMES, (control, treatment), strict=True)}
        e.recheck()
        if any(sha256(ROOT / name) != digest for name, digest in hashes.items()):
            raise ValueError('Token comparison source changed')
        r.update(status='completed', city=i['city'], variant=i['variant'], arm=i['arm'], plan=plan,
                 same_training_gpu=control[3]['contract']['device'] == treatment[3]['contract']['device'],
                 same_inference_gpu=i['device'] == treatment[2]['device'], metrics=scores(control, treatment), cost=costs,
                 source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output, r)


if __name__ == '__main__':
    main()
