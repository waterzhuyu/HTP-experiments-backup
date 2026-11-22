#!/usr/bin/env python3
"""Stream a complete backup E-quant native fit into the primary workspace."""
import argparse
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote


PLAN = REMOTE_CHECKS + r"""
folder = Path(sys.argv[1])
manifest = folder / 'run.json'
path = regular(manifest)
r = json.loads(path.read_bytes())
rows = {'chengdu': 51653, 'porto': 51377}
city = r.get('city')
if (city not in rows or folder.parts[:3] != ('artifacts', 'runs', city)
        or r['kind'] != 'stage3_equant_pilot10_training' or r['status'] != 'completed'
        or r['variant'] != 'E3-a' or r['quantizer'] not in ('vq512','fsq512')
        or r['seed'] != 42 or r['data_fraction'] != .1 or r['test_dispatch_allowed'] is not False
        or r['completed_epochs'] != 100 or r['optimizer_steps'] != 2600 or not r['gpu_hours'] > 0
        or r['input_rows'] != rows[city]):
    raise ValueError('Expected a native E3-a pilot10 VQ/FSQ fit with all 100 epochs')
files = {str(manifest): digest(path)}
wanted = [1, 25, 50, 75, 100]
if [item['epoch'] for item in r['checkpoints']] != wanted:
    raise ValueError('Native checkpoint epochs differ')
for item in r['checkpoints']:
    name = folder / f'checkpoints/epoch_{item["epoch"]:03d}/training.pt'
    if item['path'] != str(root / name):
        raise ValueError('Native checkpoint is outside its own group')
    files[str(name)] = item['sha256']
files[str(folder / 'model.pt')] = r['model_sha256']
files[str(folder / 'epochs.jsonl')] = r['epochs_sha256']
for name, expected in files.items():
    if digest(regular(name)) != expected:
        raise ValueError('Native fit file differs: ' + name)
print(json.dumps(dict(kind='stage3_equant_pilot10_native_fit_transfer', city=city, quantizer=r['quantizer'],
                      fit=str(folder), fit_sha256=files[str(manifest)], source_git=r['git_revision'], files=files)))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-fit', required=True)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    folder = PurePosixPath(args.native_fit)
    if (len(folder.parts) != 4 or folder.parts[:2] != ('artifacts', 'runs')
            or folder.parts[2] not in ('chengdu','porto')
            or not re.fullmatch(r'stage3_equant_[a-z0-9_]+_tokenizer', folder.name)):
        p.error('Expected an owned E-quant native fit under artifacts/runs/CITY')
    raw = remote('3090s', ['python3', '-c', PLAN, str(folder)], capture_output=True, text=True).stdout
    plan = json.loads(raw)
    revision = plan['source_git']
    if not re.fullmatch(r'[a-f0-9]{40}', revision):
        raise ValueError('Native fit requires an exact Git revision')
    remote('4090s', ['git', 'cat-file', '-e', revision+'^{commit}'])
    if not args.check:
        source = 'cd ' + shlex.quote(ROOT) + ' && ' + shlex.join(
            ['tar','--verbatim-files-from','--no-recursion','-cf','-','--',*plan['files']])
        with subprocess.Popen(['ssh','-T','-o','BatchMode=yes','3090s',source],stdout=subprocess.PIPE) as export:
            try:
                remote('4090s', ['python3','-c',RECEIVE,raw],stdin=export.stdout)
            finally:
                export.stdout.close()
            if export.wait() != 0:
                raise RuntimeError('Native fit export failed')
    plan.update(status='checked' if args.check else 'verified', source_host='3090s', destination_host='4090s')
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
