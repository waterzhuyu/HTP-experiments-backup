"""Independently audit a completed START release against the exact student TRAIN positions."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e4_pilot10_student_sft import TrainData
from .stage3_e4_start_pilot10_features import IDENTITY_FIELDS, WIDTH
from .stage3_e5_pilot10_training import code_paths


def verify(a, r):
    evidence = Evidence()
    opts = SimpleNamespace(packet=a.packet, packet_sha256=a.packet_sha256, features=a.features,
                           features_sha256=a.features_sha256, mode='full', arm='distill_weak')
    student = TrainData(opts, evidence)
    export = evidence.record(a.features / 'run.json')
    teacher = owned(export['teacher']) / 'run.json'
    evidence.check(teacher, export['teacher_sha256'])
    fitted = evidence.record(teacher)
    if (fitted['status'] != 'completed' or fitted['release_for_distillation'] is not True
            or fitted['inputs_sha256'] != export['inputs_sha256']
            or fitted['teacher_weights_sha256'] != export['teacher_weights_sha256']):
        raise ValueError('Completed released START teacher and original input identity required')
    input_path = owned(fitted['inputs']) / 'run.json'
    evidence.check(input_path, fitted['inputs_sha256'])
    data = evidence.record(input_path)
    original = input_path.parent / 'train_occurrences.npz'
    evidence.check(original, data['output_sha256'][original.name])
    fields = ('traj_ids', 'offsets', *IDENTITY_FIELDS)
    with np.load(original, allow_pickle=False) as source, np.load(a.features / 'identity.npz', allow_pickle=False) as identity:
        if set(identity.files) != set(fields):
            raise ValueError('Export must retain the exact native occurrence identity fields')
        for name in fields:
            left, right = source[name], identity[name]
            if left.dtype != right.dtype or not np.array_equal(left, right):
                raise ValueError('Export and TRAIN road position metadata differ: ' + name)
    states = student.features
    for lo in range(0, len(states), 32768):
        if not np.isfinite(states[lo:lo + 32768]).all():
            raise ValueError('Every released occurrence requires a finite vector')
    cls = a.features / 'trip_cls.npy'
    evidence.check(cls, export['output_sha256'][cls.name])
    pool = np.load(cls, allow_pickle=False, mmap_mode='r')
    if pool.shape != (student.n, WIDTH) or pool.dtype != np.float16 or not np.isfinite(pool).all():
        raise ValueError('Every frozen TRAIN trip requires a finite CLS vector')
    evidence.recheck()
    r.update(city=student.record['city'], aligned_train_trips=student.n, road_occurrences=len(states),
             width=WIDTH, output_dtype=str(states.dtype), complete_identity_fields=list(fields),
             weak_train_labels=len(student.weak), planned_student_updates=len(student.ledger),
             all_features_finite=True, source_sha256=evidence.hashes.copy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'features', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('packet-sha256', 'features-sha256'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Frozen release verification is CPU only')
    torch.set_num_threads(1)
    for name in ('packet', 'features', 'output'):
        setattr(a, name, owned(getattr(a, name)))
    hashes = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind='stage3_e4_pilot10_feature_release_verification', status='running', split='train', seed=42,
             test_dispatch_allowed=False, gpu_hours=0, optimizer_steps=0, git_revision=revision(),
             source_code_sha256=hashes, packet=str(a.packet), packet_sha256=a.packet_sha256,
             features=str(a.features), features_sha256=a.features_sha256,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    with a.output.open('x') as f:
        f.write('{}\n')
    dump_json(a.output, r)
    try:
        verify(a, r)
        if any(sha256(ROOT / n) != h for n, h in hashes.items()):
            raise ValueError('Source changed during release verification')
        r['status'] = 'passed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output, r)


if __name__ == '__main__':
    main()
