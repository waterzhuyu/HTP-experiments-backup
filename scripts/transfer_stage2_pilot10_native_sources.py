#!/usr/bin/env python3
"""Copy the frozen native TRAIN/VAL inputs from 4090s to the existing 3090s data."""
import json
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote


PLAN = REMOTE_CHECKS + r"""
files, raw_sources = {}, {}
size = 0

def add(path, expected):
    global size
    path = Path(path)
    source = regular(path)
    if digest(source) != expected:
        raise ValueError('Frozen source checksum differs: ' + str(source))
    if str(path) not in files:
        size += source.stat().st_size
        files[str(path)] = expected
    elif files[str(path)] != expected:
        raise ValueError('Conflicting frozen sources: ' + str(source))

for city in ('chengdu', 'porto'):
    pilot_path = Path(f'artifacts/pilot10/stage234_{city}_pilot10_population_seed42_attempt1/run.json')
    pilot = json.loads(regular(pilot_path).read_bytes())
    native_path = Path(f'artifacts/stage2_native/{city}_20261114_attempt1')
    native_manifest = regular(native_path / 'run.json')
    native = json.loads(native_manifest.read_bytes())
    if (native['status'] != 'completed' or native['kind'] != 'stage2_full_native_alignment_cache'
            or native['city'] != city or pilot['status'] != 'completed' or pilot['city'] != city
            or pilot['seed'] != 42 or pilot['fraction'] != .1 or pilot['test_dispatch_allowed'] is not False):
        raise ValueError('Expected the authenticated Stage2 native cache and frozen pilot10 manifest')
    expected_derived = {split + suffix for split in ('train','validation')
                        for suffix in ('_positions.npy','_raw_rows.npy','_traj_ids.npy')}
    if set(pilot['output_sha256']) != expected_derived:
        raise ValueError('Unexpected frozen pilot10 selection arrays')
    for name, expected in pilot['output_sha256'].items():
        add(pilot_path.parent / name, expected)
    add(native_path / 'run.json', digest(native_manifest))
    for name, expected in native['output_sha256'].items():
        add(native_path / name, expected)
    expected_raw = Path(f'/workspace/guozuyu/htp_data/traj_data/{city}')
    for path, expected in native['source_sha256'].items():
        p = Path(path)
        if p.is_relative_to(root / 'artifacts'):
            add(p.relative_to(root), expected)
        elif p != expected_raw / 'traj.parquet':
            raise ValueError('Unexpected native metadata source: ' + str(p))
    prep = Path(f'artifacts/data_v2/{city}')
    r = json.loads(regular(prep / 'run.json').read_bytes())
    for split in ('train','validation'):
        name = f'processed_{split}_traj.pkl'
        add(prep / name, r['output_sha256'][name])
        if split == 'train' and pilot['source_sha256'][str(root / prep / name)] != r['output_sha256'][name]:
            raise ValueError('Prepared TRAIN does not match the pilot manifest')
    raw_sources[city] = {name: r['source_sha256'][name] for name in ('traj.parquet','road_emb_128d.pt','rn/edge_info.csv')}
    for name, expected in raw_sources[city].items():
        if (root / prep / name).resolve() != expected_raw / name or digest(expected_raw / name) != expected:
            raise ValueError('Original data location differs: ' + name)
print(json.dumps(dict(kind='stage2_pilot10_native_sources_transfer', seed=42, data_fraction=.1,
                      test_dispatch_allowed=False, files=files, bytes=size, reused_raw_sources=raw_sources)))
"""


LOCAL_SOURCES = REMOTE_CHECKS + r"""
import os
plan = json.loads(sys.argv[1])
publish = sys.argv[2] == 'publish'
for city, sources in plan['reused_raw_sources'].items():
    if city not in ('chengdu','porto'):
        raise ValueError('Unexpected input city')
    raw = Path('/workspace/guozuyu/htp_data/traj_data') / city
    original = Path('/workspace/guozuyu/HTP/traj_data') / city
    for name, expected in sources.items():
        if name not in ('traj.parquet','road_emb_128d.pt','rn/edge_info.csv'):
            raise ValueError('Unexpected original data name')
        path = raw / name
        if path.is_symlink():
            raise ValueError('Unexpected data alias: ' + str(path))
        source = path if path.is_file() else original / name
        if not source.is_file() or digest(source) != expected:
            raise ValueError('3090s original data differs: ' + str(source))
        if publish and not path.exists():
            os.link(source, path)
        if publish and digest(path) != expected:
            raise ValueError('3090s canonical data differs: ' + str(path))
        if publish and '/' not in name:
            prepared = root / f'artifacts/data_v2/{city}' / name
            if not prepared.exists() and not prepared.is_symlink():
                prepared.symlink_to(path)
            if prepared.resolve() != path or digest(prepared) != expected:
                raise ValueError('3090s prepared data link differs: ' + str(prepared))
"""


MISSING = REMOTE_CHECKS + r"""
plan = json.loads(sys.argv[1])
missing = []
for name, expected in plan['files'].items():
    path = root / name
    if path.exists() or path.is_symlink():
        if digest(regular(name)) != expected:
            raise ValueError('Conflicting frozen destination bytes: ' + str(path))
    else:
        missing.append(name)
print(json.dumps(missing))
"""

def main():
    raw = remote('4090s', ['python3', '-c', PLAN], capture_output=True, text=True).stdout
    plan = json.loads(raw)
    remote('3090s', ['python3', '-c', LOCAL_SOURCES, raw, 'check'])
    missing = json.loads(remote('3090s', ['python3', '-c', MISSING, raw],
                                capture_output=True, text=True).stdout)
    if len(missing) != len(set(missing)) or not set(missing) <= set(plan['files']):
        raise ValueError('Backup returned an unexpected list of missing inputs')
    print(f"Verified {len(plan['files'])} native input files, {len(missing)} missing on 3090s", flush=True)
    if missing:
        subset = json.dumps({'files': {name: plan['files'][name] for name in missing}})
        cmd = 'cd ' + shlex.quote(ROOT) + ' && ' + shlex.join(
            ['tar', '--verbatim-files-from', '--no-recursion', '-cf', '-', '--', *missing])
        with subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '4090s', cmd], stdout=subprocess.PIPE) as export:
            try:
                remote('3090s', ['python3', '-c', RECEIVE, subset], stdin=export.stdout)
            finally:
                export.stdout.close()
            if export.wait() != 0:
                raise RuntimeError('Certified native source export failed')
    plan['transferred_files'] = missing
    remote('3090s', ['python3', '-c', LOCAL_SOURCES, raw, 'publish'])
    plan.update(status='verified', source_host='4090s', destination_host='3090s')
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == '__main__':
    main()
