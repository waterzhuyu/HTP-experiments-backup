#!/usr/bin/env python3
"""Transfer only an independently released START feature pack and verify it on 3090s."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote


PRIMARY, BACKUP = '4090s', '3090s'
COMMON = '6f6589f7cbbe71c9ec6cc495b0a471835f152d0f'
ALIGNMENT = 'scripts/check_stage3_chengdu_e4_start_alignment.py'
PLAN = REMOTE_CHECKS + r"""
city, feature_dir, release_file = sys.argv[1:]
folder = Path(feature_dir)
release = json.loads(regular(release_file).read_bytes())
expected = dict(kind=f'stage3_{city}_e4_e3a_start_alignment', status='passed', phase='release',
                seed=42, split='train', city=city, variant='E3-a', test_dispatch_allowed=False,
                planned_student_updates=6382)
if any(release.get(key) != value for key, value in expected.items()):
    raise ValueError('Independent E3-a feature alignment release required')
certificate = folder / 'run.json'
sha = digest(regular(certificate))
feature = json.loads(regular(certificate).read_bytes())
want = dict(kind='stage3_e4_start_pilot10_frozen_features', status='completed',
            mode='full', city=city, seed=42, split='train', release_for_distillation=True,
            labels_read=False, test_dispatch_allowed=False, output_dtype='float16',
            inputs_sha256=release['teacher_inputs_sha256'], rows=release['train_trips'],
            road_occurrences=release['road_occurrences'])
if (sha != release['features_sha256'] or any(feature.get(k) != v for k, v in want.items())
        or set(feature['output_sha256']) != {'identity.npz', 'road_states.npy', 'trip_cls.npy'}):
    raise ValueError('Released START feature support differs')
files = {str(folder / name): value for name, value in feature['output_sha256'].items()}
files[str(certificate)] = sha
for name, value in files.items():
    if digest(regular(name)) != value:
        raise ValueError('Source feature file differs: ' + name)
print(json.dumps(dict(files=files, features_sha256=sha, git_revision=feature['git_revision'],
    rows=feature['rows'], road_occurrences=feature['road_occurrences'])))
"""

MISSING = REMOTE_CHECKS + r"""
expected = json.loads(sys.argv[1])
missing = {}
for name, expected_sha in expected.items():
    if (root / name).exists():
        if digest(regular(name)) != expected_sha:
            raise ValueError('Different feature bytes already exist: ' + name)
    else:
        missing[name] = expected_sha
print(json.dumps(missing))
"""

IMPORT = r"""
set -euo pipefail
revision=$1
ref="refs/pilot10/portable-producer/$revision"
bundle=$(mktemp /tmp/htp_e4_feature_git_XXXXXXXX)
trap 'rm -f "$bundle"' EXIT
cat >"$bundle"
git bundle verify "$bundle" >&2
git fetch "$bundle" "$ref:$ref" >&2
test "$(git rev-parse "$ref")" = "$revision"
"""

EXPORT = r"""
set -euo pipefail
revision=$1
common=$2
ref="refs/pilot10/portable-producer/$revision"
git merge-base --is-ancestor "$common" "$revision"
git update-ref "$ref" "$revision"
git bundle create - "$ref" "^$common"
"""


def stream(source_command, destination, *, source_host=PRIMARY, destination_host=BACKUP):
    command = f'cd {shlex.quote(ROOT)} && {shlex.join(source_command)}'
    with subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                           source_host, command], stdout=subprocess.PIPE) as producer:
        try:
            remote(destination_host, destination, stdin=producer.stdout)
        finally:
            producer.stdout.close()
        if producer.wait():
            raise RuntimeError(f'{source_host} evidence stream failed')


def import_revision(revision, *, source_host=PRIMARY, destination_host=BACKUP):
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Exact producer revision required')
    try:
        remote(destination_host, ['git', 'cat-file', '-e', revision + '^{commit}'], capture_output=True)
    except subprocess.CalledProcessError:
        remote(destination_host, ['git', 'cat-file', '-e', COMMON + '^{commit}'])
        stream(['bash', '-c', EXPORT, 'bash', revision, COMMON],
               ['bash', '-c', IMPORT, 'bash', revision], source_host=source_host, destination_host=destination_host)


def transfer(city, features, release, receipt):
    plan = json.loads(remote(PRIMARY, ['python3', '-c', PLAN, city, features, release],
                             text=True, capture_output=True).stdout)
    import_revision(plan['git_revision'])
    missing = json.loads(remote(BACKUP, ['python3', '-c', MISSING, json.dumps(plan['files'])],
                                text=True, capture_output=True).stdout)
    if missing:
        stream(['tar', '--verbatim-files-from', '--no-recursion', '-cf', '-', '--', *missing],
               ['python3', '-c', RECEIVE, json.dumps(dict(files=missing))])
    command = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
               'MKL_NUM_THREADS=1', 'TOKENIZERS_PARALLELISM=false', 'nice', '-n', '10', 'ionice', '-c', '3',
               'uv', 'run', '--frozen', 'python', ALIGNMENT, '--city', city, '--features', features,
               '--features-sha256', plan['features_sha256'], '--output', receipt]
    remote(BACKUP, command, stdout=subprocess.PIPE)
    report = json.loads(remote(BACKUP, ['cat', receipt], text=True, capture_output=True).stdout)
    if (report['status'] != 'passed' or report['phase'] != 'release'
            or report['features_sha256'] != plan['features_sha256'] or report['train_trips'] != plan['rows']
            or report['road_occurrences'] != plan['road_occurrences']):
        raise ValueError('3090s did not verify the exact START feature release')
    print(json.dumps(dict(receipt=receipt, files_transferred=len(missing), **plan)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--features', required=True)
    parser.add_argument('--release', required=True)
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    transfer(args.city, args.features, args.release, args.receipt)


if __name__ == '__main__':
    main()
