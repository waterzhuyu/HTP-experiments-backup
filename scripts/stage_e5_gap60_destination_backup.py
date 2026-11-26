#!/usr/bin/env python3
"""Stage the certified E5 prefix and label inputs from 4090s to 3090s."""

import argparse
import json
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, SSH, remote
from watch_e2_porto_west_raw_east import MISSING


PRIMARY = '4090s'
BACKUP = '3090s'
SPLITS = ('train', 'validation')
MAX_BATCH_BYTES = 256 * 1024**2
MAX_BATCH_FILES = 64

PLAN = REMOTE_CHECKS + r"""
from pathlib import PurePosixPath

city = sys.argv[1]
if city not in ('chengdu', 'porto'):
    raise ValueError('Choose a registered pilot10 city')
splits = ('train', 'validation')
matching = f'artifacts/stage2_prefix/stage2_{city}_prefix80_full_matching_seed42_attempt1'
labels = f'artifacts/stage2_destination/stage2_{city}_full_destination_labels_seed42_attempt1'
network = f'artifacts/checks/stage2_prefix_matching_engineering_seed42_attempt1/{city}'
files, manifests = {}, {}

def add(target, name, expected=None):
    path = PurePosixPath(name)
    if ('test' in path.parts or path.name.startswith('test_')
            or not any(path.is_relative_to(folder) for folder in (matching, labels, network))):
        raise ValueError('Only authorized TRAIN/VAL artifacts and static network files')
    f = regular(name)
    sha = expected if expected is not None else digest(f)
    existing = target.setdefault(name, [sha, f.stat().st_size])
    if existing[0] != sha:
        raise ValueError('Conflicting artifact SHA: ' + name)

def source(folder, kind, sha=None):
    name = folder + '/run.json'
    manifest = regular(name)
    if sha is not None and digest(manifest) != sha:
        raise ValueError('Expected exact frozen manifest: ' + name)
    record = json.loads(manifest.read_bytes())
    if (record.get('kind') != kind or record.get('status') != 'completed'
            or (kind != 'stage2_static_matching_network' and record.get('city') != city)):
        raise ValueError('Unexpected finished input: ' + name)
    add(manifests, name, sha)
    return record

m = source(matching, 'stage2_matching_full-prefix')
if m['seed'] != 42 or m['view'] != 'prefix80' or m['network_path'] != str(root / network):
    raise ValueError('Wrong frozen parent matcher')
n = source(network, 'stage2_static_matching_network', m['network_manifest_sha256'])
for name, sha in n['output_sha256'].items():
    add(files, network + '/' + name, sha)
for split in splits:
    meta = m['splits'][split]
    if meta['status'] != 'completed' or not meta['unique_full_coverage']:
        raise ValueError('Expected complete original TRAIN/VAL prefix matching')
    for i, chunk in enumerate(meta['chunks']):
        directory = matching + f'/{split}/chunk_{i:06d}'
        if chunk['path'] != str(root / directory):
            raise ValueError('Unexpected original prefix shard path')
        name = directory + '/run.json'
        record = regular(name)
        if digest(record) != chunk['manifest_sha256']:
            raise ValueError('Original matching shard manifest differs')
        shard = json.loads(record.read_bytes())
        if shard['status'] != 'completed' or shard['rows'] != chunk['rows']:
            raise ValueError('Incomplete original matching shard')
        add(files, name, chunk['manifest_sha256'])
        add(files, directory + '/input.csv', shard['input_sha256'])
        for name, sha in shard['output_sha256'].items():
            add(files, directory + '/' + name, sha)
lab = source(labels, 'stage2_full_destination_labels')
if lab['seed'] != 42:
    raise ValueError('Unexpected frozen destination seed')
for name in ('road_midpoints_lonlat.npy', 'train_labels.npz', 'validation_labels.npz'):
    add(files, labels + '/' + name, lab['output_sha256'][name])
print(json.dumps(dict(files=files, manifests=manifests)))
"""


def inventory(host, code, *args):
    try:
        result = remote(host, ['python3', '-c', code, *args], capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip().splitlines()
        message = detail[-1] if detail else f'process exited {error.returncode}'
        raise RuntimeError(f'{host}: {message}') from None
    return json.loads(result.stdout)


def batches(files):
    batch, size = {}, 0
    for name, (sha, length) in sorted(files.items()):
        if batch and (len(batch) == MAX_BATCH_FILES or size + length > MAX_BATCH_BYTES):
            yield batch
            batch, size = {}, 0
        batch[name] = sha
        size += length
    if batch:
        yield batch


def transfer(files):
    if not files:
        return
    command = f'cd {shlex.quote(ROOT)} && ' + shlex.join(
        ['tar', '--verbatim-files-from', '--no-recursion', '-cf', '-', '--', *files])
    with subprocess.Popen([*SSH, PRIMARY, command], stdout=subprocess.PIPE) as exporter:
        try:
            remote(BACKUP, ['python3', '-c', RECEIVE, json.dumps(dict(files=files))],
                   stdin=exporter.stdout)
        except BaseException:
            if exporter.poll() is None:
                exporter.terminate()
            raise
        finally:
            exporter.stdout.close()
        if exporter.wait() != 0:
            raise RuntimeError('Certified TRAIN/VAL source stream failed')


def execute(city, check_only):
    plan = inventory(PRIMARY, PLAN, city)
    required = plan['files'] | plan['manifests']
    print(f'{city}: {len(required)} allowed files, {sum(x[1] for x in required.values())} bytes',
          flush=True)
    if check_only:
        return
    for group in (plan['files'], plan['manifests']):
        for batch in batches(group):
            missing = inventory(BACKUP, MISSING, json.dumps(dict(files=batch)))['files']
            transfer(missing)
            if inventory(BACKUP, MISSING, json.dumps(dict(files=batch)))['files']:
                raise RuntimeError('Backup audit did not confirm the complete published batch')
            print(f'{city}: {len(batch)} inputs verified ({len(missing)} transferred)', flush=True)
    print(f'{city}: matching network, parent TRAIN/VAL shards and labels verified on {BACKUP}.',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('city', choices=('chengdu', 'porto'))
    parser.add_argument('--check', action='store_true', help='Inventory without transfer')
    args = parser.parse_args()
    execute(args.city, args.check)


if __name__ == '__main__':
    main()
