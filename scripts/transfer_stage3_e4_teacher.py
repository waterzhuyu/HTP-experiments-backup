#!/usr/bin/env python3
"""Copy a verified 3090s START teacher release to 4090s without moving GPS data."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote


PLAN = REMOTE_CHECKS + r"""
folder = Path(sys.argv[1])
mode, city, expected_sha = sys.argv[2:]
run_path = regular(folder / 'run.json')
payload = run_path.read_bytes()
if hashlib.sha256(payload).hexdigest() != expected_sha:
    raise ValueError('Teacher manifest must be the requested immutable run')
run = json.loads(payload)
full = mode == 'full'
expected = dict(kind='stage3_e4_start_pilot10_teacher', mode=mode, city=city,
                status='completed', data_fraction=.1, seed=42,
                policy='stage234_pilot10_seed42_v1', test_dispatch_allowed=False,
                no_validation_fitting=True, frozen_for_downstream=True,
                release_for_distillation=full)
if any(run.get(key) != value for key, value in expected.items()):
    raise ValueError('Completed teacher for the selected scope required')
if (full and type(run.get('gpu')) is not int) or (not full and run.get('gpu') is not None):
    raise ValueError('Full teachers require CUDA and engineering teachers require CPU')
if run.get('weights') != str(root / folder / 'teacher_weights.pt'):
    raise ValueError('Teacher weights must belong to the verified run')
weight_files = {'teacher_weights.pt': run['teacher_weights_sha256']}
if full:
    weight_files['training_state.pt'] = run['training_state_sha256']
files = {str(folder / 'run.json'): expected_sha}
for name, expected_digest in weight_files.items():
    rel = folder / name
    if digest(regular(rel)) != expected_digest:
        raise ValueError('Teacher artifact digest differs: ' + name)
    files[str(rel)] = expected_digest
print(json.dumps(dict(teacher=str(folder), teacher_sha256=expected_sha, mode=mode,
                      city=city, git_revision=run['git_revision'], files=files)))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--mode', choices=('engineering', 'full'), required=True)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--teacher-sha256', required=True)
    args = parser.parse_args()
    if args.attempt < 1 or not re.fullmatch('[a-f0-9]{64}', args.teacher_sha256):
        parser.error('Supply a positive attempt number and the exact teacher run.json SHA256')

    suffix = f'3090s_seed42_20261122_attempt{args.attempt}'
    if args.mode == 'full':
        directory = PurePosixPath('artifacts/runs') / args.city
        name = f'stage3_{args.city}_e4_pilot10_start_teacher_{suffix}'
    else:
        directory = PurePosixPath('artifacts/checks')
        name = f'stage3_{args.city}_e4_start_pilot10_teacher_engineering_{suffix}'
    folder = directory / name

    raw = remote('3090s', ['python3', '-c', PLAN, str(folder), args.mode, args.city,
                           args.teacher_sha256], capture_output=True, text=True).stdout
    plan = json.loads(raw)
    revision = plan['git_revision']
    if not re.fullmatch('[a-f0-9]{40}', revision):
        raise ValueError('Missing teacher producer revision')
    remote('4090s', ['git', 'cat-file', '-e', revision + '^{commit}'])
    source = 'cd ' + shlex.quote(ROOT) + ' && ' + shlex.join(
        ['tar', '--verbatim-files-from', '--no-recursion', '-cf', '-', '--', *plan['files']])
    with subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                           '3090s', source], stdout=subprocess.PIPE) as export:
        try:
            remote('4090s', ['python3', '-c', RECEIVE, raw], stdin=export.stdout)
        finally:
            export.stdout.close()
        if export.wait() != 0:
            raise RuntimeError('Source stream failed')

    plan.update(status='verified', source_host='3090s', destination_host='4090s',
                verified_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
