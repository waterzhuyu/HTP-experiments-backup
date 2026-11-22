#!/usr/bin/env python3
"""Stage a verified E4 student TRAIN release from 4090s for fallback on 3090s."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote


PLAN = REMOTE_CHECKS + r"""
city, receipt_name, expected_sha = sys.argv[1:]
receipt_path = regular(receipt_name)
raw = receipt_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != expected_sha:
    raise ValueError('Pinned release verification required')
receipt = json.loads(raw)
wanted = dict(kind='stage3_e4_pilot10_feature_release_verification', status='passed',
              city=city, split='train', seed=42, test_dispatch_allowed=False,
              optimizer_steps=0, all_features_finite=True)
if any(receipt.get(k) != v for k, v in wanted.items()):
    raise ValueError('Complete verified TRAIN-only release required')
if receipt['aligned_train_trips'] != {'chengdu': 51653, 'porto': 51377}[city]:
    raise ValueError('Release does not cover the selected TRAIN population')

files = {receipt_name: expected_sha}
revisions = {receipt['git_revision']}
sources = receipt['source_sha256']

def load(path, target_sha):
    rel = Path(path).relative_to(root) / 'run.json'
    reference = regular(rel)
    data = reference.read_bytes()
    if hashlib.sha256(data).hexdigest() != target_sha or sources.get(str(reference)) != target_sha:
        raise ValueError('Run manifest differs from approved release: ' + str(rel))
    run = json.loads(data)
    revisions.add(run['git_revision'])
    files[str(rel)] = target_sha
    return str(rel.parent), run

def include(folder, records, members):
    outputs = records['output_sha256']
    if set(outputs) != set(members):
        raise ValueError('Only the exact release inventory may be copied')
    for name in members:
        rel = str(Path(folder) / name)
        selected = regular(rel)
        h = outputs[name]
        if sources.get(str(selected)) != h or digest(selected) != h:
            raise ValueError('Bytes differ from verified release: ' + rel)
        files[rel] = h

packet, packed = load(receipt['packet'], receipt['packet_sha256'])
alignment, aligned = load(packed['aligned'], packed['aligned_sha256'])
features, feature_run = load(receipt['features'], receipt['features_sha256'])
scopes = (
    (packed, 'stage3_e4_pilot10_train_packet'),
    (aligned, 'stage3_e4_pilot10_student_inputs'),
    (feature_run, 'stage3_e4_start_pilot10_frozen_features'),
)
if any(run['kind'] != kind or run['status'] != 'completed' or run['city'] != city
       or run['seed'] != 42 or run['test_dispatch_allowed'] is not False for run, kind in scopes):
    raise ValueError('E4 source runs differ from the requested scope')
if (not packed['only_train'] or feature_run['split'] != 'train'
        or not feature_run['release_for_distillation']
        or feature_run['inputs_sha256'] != aligned['teacher_inputs_sha256']):
    raise ValueError('Packet, alignment and frozen START features do not bind')
include(packet, packed, (
    'schedule.npy', 'steps.npy', 'shared_vocabulary.json',
    *('tokenizer/' + name for name in ('added_tokens.json', 'chat_template.jinja', 'merges.txt',
                                      'special_tokens_map.json', 'tokenizer.json',
                                      'tokenizer_config.json', 'vocab.json')),
    *(task + '/' + name for task in ('given_route', 'next_road')
      for name in ('ids.npy', 'input_ids.npy', 'offsets.npy', 'prefix_tokens.npy')),
))
include(alignment, aligned, ('alignment.npz', 'weak_train.npz'))
include(features, feature_run, ('identity.npz', 'road_states.npy', 'trip_cls.npy'))
print(json.dumps(dict(city=city, files=files, revisions=sorted(revisions), packet=packet,
    packet_sha256=receipt['packet_sha256'], features=features, features_sha256=receipt['features_sha256'],
    train_trips=receipt['aligned_train_trips'], road_occurrences=receipt['road_occurrences'],
    transfer_bytes=sum(regular(name).stat().st_size for name in files))))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    p.add_argument('--release-verification', required=True)
    p.add_argument('--release-verification-sha256', required=True)
    a = p.parse_args()
    path = PurePosixPath(a.release_verification)
    if (path.parts[:2] != ('artifacts', 'checks') or len(path.parts) != 3
            or not re.fullmatch(r'[A-Za-z0-9_]+[.]json', path.name)
            or not re.fullmatch(r'[a-f0-9]{64}', a.release_verification_sha256)):
        p.error('Use a pinned verification JSON under artifacts/checks')
    raw = remote('4090s', ['nice', '-n', '10', 'ionice', '-c', '3', 'python3', '-c', PLAN,
                           a.city, str(path), a.release_verification_sha256],
                 capture_output=True, text=True).stdout
    plan = json.loads(raw)
    for rev in plan['revisions']:
        if not re.fullmatch(r'[a-f0-9]{40}', rev):
            raise ValueError('Expected exact producer Git revision')
        remote('3090s', ['git', 'cat-file', '-e', rev + '^{commit}'])
    source = 'cd ' + shlex.quote(ROOT) + ' && ' + shlex.join(
        ['nice', '-n', '10', 'ionice', '-c', '3', 'tar', '--no-recursion', '-cf', '-', '--', *plan['files']])
    with subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '4090s', source],
                          stdout=subprocess.PIPE) as export:
        try:
            remote('3090s', ['nice', '-n', '10', 'ionice', '-c', '3', 'python3', '-c', RECEIVE, raw],
                   stdin=export.stdout)
        finally:
            export.stdout.close()
        if export.wait() != 0:
            raise RuntimeError('Source release stream failed')
    plan.update(status='verified', source_host='4090s', destination_host='3090s',
                verified_utc=datetime.now(timezone.utc).isoformat(),
                release_verification_sha256=a.release_verification_sha256)
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
