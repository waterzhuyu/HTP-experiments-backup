"""Compare the matched random and pretrained H4 backbones on all frozen VAL tasks."""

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
from .stage4_pilot10_backbone_initialization import SCHEMES, recipe
from .stage4_pilot10_h4_compare import differences, generation_vector, read_arm, understanding_vectors
from .stage4_pilot10_val_preflight import GENERATE


def require_matched(random, pretrained, evidence):
    _, _, left, first = random
    _, _, right, second = pretrained
    conditions = ('city', 'variant', 'arm', 'val_packet_sha256', 'val_preflight_sha256',
                  'total_requested_predictions', 'fixed_reservation', 'batch_size')
    training = ('packet_sha256', 'preflight_sha256', 'config', 'base_model_sha256', 'planned_updates', 'sdpa_backend')
    layout = ('original_model_vocabulary', 'actual_vocabulary', 'trainable_parameters')
    if (any(left[k] != right[k] for k in conditions)
            or any(first['contract'][k] != second['contract'][k] for k in training)
            or any(first[k] != second[k] for k in ('optimizer_steps', 'trained_target_tokens', 'budget'))
            or any(first['model'][k] != second['model'][k] for k in layout)
            or first['model']['frozen_base_sha256'] == second['model']['frozen_base_sha256']
            or left['sft_terminal_sha256'] == right['sft_terminal_sha256']
            or first['adapter_sha256']['adapter_model.safetensors'] == second['adapter_sha256']['adapter_model.safetensors']):
        raise ValueError('Exact matched budgets, tokenizer and independent fits of both backbones required')
    for (_, _, infer, train), scheme in zip((random, pretrained), SCHEMES, strict=True):
        terminal = evidence.record(owned(infer['sft_terminal']))
        init = recipe(scheme)
        if ('token_initialization' in train['contract']
                or train['contract'].get('backbone_initialization') != init
                or terminal.get('backbone_initialization') != init):
            raise ValueError('Missing independent certification of the declared backbone recipe')
    return dict(city=left['city'], variant=left['variant'], arm=left['arm'],
                same_training_gpu=first['contract']['device'] == second['contract']['device'],
                same_inference_gpu=left['device'] == right['device'])


def changes(first, second):
    return {k: dict(random=v['control'], pretrained=v['joint'],
                    higher_is_better=v['higher_is_better'], signed_improvement=v['signed_improvement'],
                    relative_improvement=v['relative_improvement'])
            for k, v in differences(first, second).items()}


def compare(random, pretrained):
    left, right = (understanding_vectors(x[1]['metrics']) for x in (random, pretrained))
    return dict(generation={t: changes(generation_vector(random[0]['metrics'], t),
                                       generation_vector(pretrained[0]['metrics'], t)) for t in GENERATE},
                understanding={t: changes(item, right[t]) for t, item in left.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in SCHEMES:
        p.add_argument('--' + name, nargs=4, required=True,
                       metavar=('G_RUN_JSON', 'G_SHA256', 'U_RUN_JSON', 'U_SHA256'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Backbone comparison is CPU only')
    out = owned(a.output)
    code = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_backbone_initialization_comparison', status='running', split='validation',
             seed=42, test_dispatch_allowed=False, gpu_hours=0, git_revision=revision(), source_code_sha256=code,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    with out.open('x') as f:
        json.dump(r, f)
    try:
        evidence = Evidence()
        random, pretrained = (read_arm(getattr(a, name), evidence) for name in SCHEMES)
        scope = require_matched(random, pretrained, evidence)
        costs = {name: dict(training_gpu_hours=item[3]['gpu_hours'], actual_updates=item[3]['optimizer_steps'],
                            inference_gpu_hours=item[2]['gpu_hours'],
                            trained_target_tokens=item[3]['trained_target_tokens'])
                 for name, item in zip(SCHEMES, (random, pretrained), strict=True)}
        evidence.recheck()
        if any(sha256(ROOT / name) != digest for name, digest in code.items()):
            raise ValueError('Backbone comparison source changed')
        r.update(status='completed', **scope, cost=costs, metrics=compare(random, pretrained),
                 source_sha256=evidence.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out, r)


if __name__ == '__main__':
    main()
