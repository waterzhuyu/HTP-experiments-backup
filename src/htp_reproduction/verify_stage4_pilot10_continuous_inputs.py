"""Verify the complete continuous-input feature and position binding on CPU."""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e2_pilot10_route_sft import utcnow
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_continuous_inputs import matched_inputs


def verify_views(binder, split, population, features, evidence):
    result = {}
    ids_file = population / f'{split}_traj_ids.npy'
    evidence.check(ids_file, features['source_sha256'][str(ids_file)])
    canonical = np.load(ids_file, allow_pickle=False)
    for view, (ids, offsets, codes, latents) in binder.views.items():
        if not np.array_equal(ids, canonical) or len(latents) != len(codes):
            raise ValueError('Feature stream differs from the selected full population or code support')
        for i in range(0, len(latents), 32768):
            if not np.isfinite(latents[i:i+32768]).all():
                raise ValueError('Nonfinite frozen input feature')
        if split == 'train':
            target = features['views'][view]['train']['train_latent_rms_l2']
            total = sum(np.square(latents[i:i+32768], dtype=np.float64).sum()
                        for i in range(0, len(latents), 32768))
            if not len(latents) or not math.isclose(math.sqrt(total/len(latents)), target, rel_tol=1e-10):
                raise ValueError('TRAIN-only scaling differs from actual frozen features')
        result[view] = dict(trips=len(ids), supports=len(codes), zero_support=int(np.count_nonzero(np.diff(offsets)==0)))
    return result


def verify_tasks(binder):
    result = {}
    for task, (ids, offsets, positions) in binder.tasks.items():
        real = 0
        for trip in ids.tolist():
            slots, codes, features, scale = binder.request(task, trip)
            if slots.shape != codes.shape or len(slots) != len(features) or not math.isfinite(scale) or scale <= 0:
                raise ValueError('Per-request continuous positions, codes or features differ')
            if np.any(slots < 0) or np.any(np.diff(slots, axis=1) != 1):
                raise ValueError('Four ordered RQ positions required per observed support')
            real += len(slots)
        if real != int(offsets[-1]) or real != len(positions):
            raise ValueError('Continuous feature request coverage differs')
        result[task] = dict(rows=len(ids), supports=real, prompt_slots=4*real)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'features', 'output'):
        p.add_argument('--'+name, type=owned, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--features-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU only')
    torch.set_num_threads(1)
    e = Evidence()
    e.check(a.plan/'run.json', a.plan_sha256)
    e.check(a.features/'run.json', a.features_sha256)
    plan = json.loads((a.plan/'run.json').read_bytes())
    features = json.loads((a.features/'run.json').read_bytes())
    population = owned(features['population_manifest'])
    spec = dict(plan=str(a.plan), plan_sha256=a.plan_sha256,
                features=str(a.features), features_sha256=a.features_sha256)
    a.output.touch(exist_ok=False)
    code = {path: sha256(ROOT/path) for path in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_continuous_inputs_terminal', status='running', seed=42, gpu_hours=0,
             test_dispatch_allowed=False, validation_labels_read=False, city=plan['city'], variant=plan['variant'],
             git_revision=revision(), source_code_sha256=code, started_utc=utcnow(), **spec,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output, r)
    try:
        splits = {}
        for split in ('train', 'validation'):
            binder = matched_inputs(spec, plan['train_packet_sha256'], plan['val_packet_sha256'], split, e)
            splits[split] = dict(views=verify_views(binder, split, population, features, e),
                                 tasks=verify_tasks(binder))
        e.recheck()
        if any(sha256(ROOT/path) != d for path, d in code.items()):
            raise ValueError('Continuous readback source changed')
        r.update(status='passed', splits=splits, input_paths=len(e.hashes), source_sha256=e.hashes)
    except BaseException as error:
        r.update(status='failed', error=repr(error))
        raise
    finally:
        r['finished_utc'] = utcnow()
        dump_json(a.output, r)


if __name__ == '__main__':
    main()
