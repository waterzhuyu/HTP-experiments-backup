#!/usr/bin/env python3
"""Stream completed stage-two, E4 or H4 validation predictions and their SFT certificate."""
import argparse
import datetime
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

ROOT='/workspace/guozuyu/HTP-full-reproduction-20261113'
REMOTE_CHECKS=r"""
import hashlib,json,sys
from pathlib import Path

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

root=Path.cwd()
def regular(name):
    rel=Path(name)
    p=root/rel
    if (rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!='artifacts'
            or p.resolve(strict=True)!=p or not p.is_file()):
        raise ValueError('Regular artifact required: '+str(p))
    return p
"""

PLAN=REMOTE_CHECKS+r"""
folder=Path(sys.argv[1])
manifest=folder/'run.json'
run_path=regular(manifest)
run=json.loads(run_path.read_bytes())
if (run.get('kind')!='stage2_pilot10_portable_inference' or run.get('status')!='completed'
        or run.get('split')!='validation' or run.get('test_dispatch_allowed') is not False
        or run.get('selected_unique_coverage') is not True
        or run.get('requested_unique_samples')!=run.get('completed_samples')
        or not run.get('completed_samples')):
    raise ValueError('Completed complete portable VAL run required')
terminal=Path(run['verification']).relative_to(root)
terminal_path=regular(terminal)
certificate=json.loads(terminal_path.read_bytes())
terminal_sha=digest(terminal_path)
if (certificate.get('kind')!='stage2_pilot10_portable_sft_terminal'
        or certificate.get('status')!='passed' or terminal_sha!=run['terminal_verification_sha256']
        or certificate.get('source_run_sha256')!=run['source_sft_run_sha256']):
    raise ValueError('Own passed immutable SFT certificate required')
files={str(manifest):digest(run_path),str(terminal):terminal_sha}
expected={'batches.jsonl'}|{f'predictions/chunk_{i:06d}.parquet' for i in range(len(run['shards']))}
if set(run['output_sha256'])!=expected:
    raise ValueError('Unexpected portable inference inventory')
for name,h in run['output_sha256'].items():
    selected=folder/name
    p=regular(selected)
    if digest(p)!=h:
        raise ValueError('Inference output changed: '+str(p))
    files[str(selected)]=h
print(json.dumps(dict(inference=str(folder),verification=str(terminal),
    inference_sha256=files[str(manifest)],sft_verification_sha256=terminal_sha,
    transfer_manifest_sha256=run['transfer_manifest_sha256'],files=files)))
"""

H4_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('H4 inference must own a directory directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
tasks = {'given_route', 'origin_destination', 'destination', 'next_road',
         'travel_type', 'congestion', 'abnormal_stop'}
if (run.get('kind') != 'stage4_pilot10_val_inference' or run.get('status') != 'completed'
        or run.get('split') != 'validation' or run.get('seed') != 42
        or run.get('test_dispatch_allowed') is not False or not run.get('gpu_hours', 0) > 0
        or set(run.get('tasks', {})) != tasks):
    raise ValueError('Completed seven-task H4 GPU validation required')
rows = run['tasks']['given_route']['rows']
if type(rows) is not int or rows <= 0 or run['total_requested_predictions'] != rows * len(tasks):
    raise ValueError('Complete H4 validation population required')

terminal = Path(run['sft_terminal']).relative_to(root)
if terminal.parts[:2] != ('artifacts', 'checks') or terminal.suffix != '.json':
    raise ValueError('H4 inference must own a JSON SFT terminal receipt')
terminal_path = regular(terminal)
terminal_sha = digest(terminal_path)
cert = json.loads(terminal_path.read_bytes())
if (terminal_sha != run['sft_terminal_sha256']
        or cert.get('kind') != 'stage4_pilot10_joint_sft_terminal' or cert.get('status') != 'passed'
        or cert.get('test_dispatch_allowed') is not False
        or any(cert.get(key) != run[key] for key in ('city', 'variant', 'arm', 'seed'))):
    raise ValueError('Own passed H4 SFT terminal required')

expected = {}
for task in sorted(tasks):
    spec = run['tasks'][task]
    if spec['rows'] != rows:
        raise ValueError('H4 tasks have different validation coverage')
    expected[f'{task}/batches.jsonl'] = spec['journal_sha256']
    for index, shard in enumerate(spec['shards']):
        name = f'{task}/chunk_{index:06d}.parquet'
        if shard['path'] != str(root / folder / name):
            raise ValueError('H4 prediction shard moved from its canonical path')
        expected[name] = shard['sha256']
    if not spec['shards'] or any(type(shard['rows']) is not int or shard['rows'] <= 0 for shard in spec['shards']):
        raise ValueError('Missing H4 prediction records')
    if sum(shard['rows'] for shard in spec['shards']) != rows:
        raise ValueError('Incomplete H4 task prediction shards')

inventory = {str(p.relative_to(root / folder)) for p in (root / folder).rglob('*')
             if p.is_file() and p != run_path}
if expected != run['output_sha256'] or inventory != set(expected):
    raise ValueError('Unexpected H4 inference output inventory or fingerprint')
files = {str(manifest): digest(run_path), str(terminal): terminal_sha}
for name, sha in expected.items():
    selected = folder / name
    if digest(regular(selected)) != sha:
        raise ValueError('H4 prediction output changed: ' + str(selected))
    files[str(selected)] = sha
print(json.dumps(dict(protocol='h4', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    city=run['city'], variant=run['variant'], arm=run['arm'], files=files)))
"""


E4_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('E4 inference must own a directory directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
population = {'chengdu': 2605, 'porto': 2422}
rows = population.get(run.get('city'))
if (rows is None or run.get('kind') != 'stage3_e4_pilot10_eval' or run.get('operation') != 'infer'
        or run.get('status') != 'completed' or run.get('variant') != 'E3-c'
        or run.get('task') not in ('next_road', 'given_route')
        or run.get('arm') not in ('baseline', 'distill', 'distill_weak')
        or run.get('split') != 'validation' or run.get('seed') != 42
        or run.get('test_dispatch_allowed') is not False or run.get('type_evaluation_allowed') is not False
        or run.get('language_request_only') is not True or not run.get('gpu_hours', 0) > 0
        or run.get('requested') != rows or run.get('completed_samples') != rows):
    raise ValueError('Complete GPU E4 inference over the frozen validation population required')

command = run['command']
terminal = (root / Path(command[command.index('--terminal') + 1])).relative_to(root)
if terminal.parts[:2] != ('artifacts', 'checks') or terminal.suffix != '.json':
    raise ValueError('Expected an independently verified E4 student terminal')
terminal_path = regular(terminal)
terminal_sha = digest(terminal_path)
cert = json.loads(terminal_path.read_bytes())
if (terminal_sha != run['terminal_sha256']
        or cert.get('kind') != 'stage3_e4_pilot10_student_sft_terminal' or cert.get('status') != 'passed'
        or cert.get('test_dispatch_allowed') is not False
        or cert.get('source_run_sha256') != run['source_sft_sha256']
        or any(cert.get(key) != run[key] for key in ('city', 'variant', 'arm', 'seed', 'packet_sha256'))):
    raise ValueError('E4 prediction does not bind its own passed SFT terminal')

files = {str(manifest): digest(run_path), str(terminal): terminal_sha}
expected = set()
total = 0
for index, shard in enumerate(run['shards']):
    name = f'predictions/chunk_{index:06d}.parquet'
    selected = folder / name
    n = min(256, rows - total)
    if (n <= 0 or shard['rows'] != n or shard['path'] != str(root / selected)
            or digest(regular(selected)) != shard['sha256']):
        raise ValueError('E4 prediction shard coverage, path or fingerprint differs')
    total += n
    expected.add(name)
    files[str(selected)] = shard['sha256']
inventory = {str(p.relative_to(root / folder)) for p in (root / folder).rglob('*')
             if p.is_file() and p != run_path}
if total != rows or inventory != expected:
    raise ValueError('Missing or extra E4 prediction artifacts')
print(json.dumps(dict(protocol='e4', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    city=run['city'], variant=run['variant'], arm=run['arm'], task=run['task'], files=files)))
"""

RECEIVE=REMOTE_CHECKS+r"""

import os, shutil, tarfile, tempfile

plan=json.loads(sys.argv[1])
expected=plan['files']
os.umask(0o077)

def destination(name):
    rel=Path(name)
    p=root/rel
    if (rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!='artifacts'
            or p.resolve()!=p or p.is_symlink()):
        raise ValueError('Unexpected transfer destination: '+str(p))
    return p

for name, sha in expected.items():
    p=destination(name)
    if p.exists() and digest(regular(name))!=sha:
        raise ValueError('Refusing to replace different destination bytes: '+str(p))

# Verify the entire incoming stream before publishing any new artifact.
with tempfile.TemporaryDirectory(prefix='.val-transfer-',dir=root/'artifacts') as temp:
    staged={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as stream:
        for entry in stream:
            name=entry.name
            if name not in expected or name in staged or not entry.isreg():
                raise ValueError('Unexpected transfer archive member: '+name)
            path=Path(temp)/str(len(staged))
            with stream.extractfile(entry) as source, path.open('xb') as dest:
                shutil.copyfileobj(source,dest)
            if digest(path)!=expected[name]:
                raise ValueError('Incoming artifact differs: '+name)
            staged[name]=path
    if set(staged)!=set(expected):
        raise ValueError('Incomplete transfer archive')
    for name, path in staged.items():
        dest=destination(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            os.link(path,dest)
        except FileExistsError:
            if digest(regular(name))!=expected[name]:
                raise
    for name, sha in expected.items():
        if digest(regular(name))!=sha:
            raise ValueError('Published artifact differs: '+name)
"""


def remote(host,argv,**options):
    command='cd '+shlex.quote(ROOT)+' && '+shlex.join(argv)
    return subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8',host,command],
                          check=True,**options)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-run',required=True,help='Relative authoritative artifact path on 3090s')
    parser.add_argument('--protocol', choices=('stage2', 'h4', 'e4'), default='stage2')
    args=parser.parse_args()
    path=PurePosixPath(args.inference_run)
    if (path.is_absolute() or '..' in path.parts or path.parts[:1]!=('artifacts',) or len(path.parts)<3
            or not re.fullmatch(r'[-a-zA-Z0-9_/]+',args.inference_run)):
        parser.error('Expected a relative inference artifact path')
    code = {'stage2': PLAN, 'h4': H4_PLAN, 'e4': E4_PLAN}[args.protocol]
    raw=remote('3090s',['python3','-c',code,str(path)],capture_output=True, text=True).stdout
    plan=json.loads(raw)
    source='cd '+shlex.quote(ROOT)+' && '+shlex.join(
        ['tar','--verbatim-files-from','--no-recursion','-cf','-','--',*plan['files']])
    with subprocess.Popen(['ssh','-T','-o','BatchMode=yes','3090s',source],stdout=subprocess.PIPE) as export:
        try:
            remote('4090s',['python3','-c',RECEIVE,raw],stdin=export.stdout)
        finally:
            export.stdout.close()
        if export.wait()!=0:
            raise RuntimeError('Source stream failed')
    plan.update(status='verified',source_host='3090s',destination_host='4090s',
        verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print(json.dumps(plan,indent=2))


if __name__=='__main__':
    main()
