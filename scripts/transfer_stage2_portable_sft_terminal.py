#!/usr/bin/env python3
"""Stream verified Stage 2 SFT evidence from 4090s to 3090s for VAL."""

import argparse
import datetime
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote

PLAN = REMOTE_CHECKS + r"""
request=json.loads(sys.argv[1])
ship,local,arms={}, {}, []

def register(mapping,name,value):
    if name in mapping and mapping[name]!=value:
        raise ValueError('Conflicting source digest for '+name)
    mapping[name]=value

for terminal_name,terminal_sha in request:
    path=Path(terminal_name)
    if path.parts[:2]!=('artifacts','checks') or path.suffix!='.json':
        raise ValueError('A portable independent SFT terminal file is required')
    f=regular(path)
    if digest(f)!=terminal_sha:
        raise ValueError('Terminal digest differs: '+str(f))
    terminal=json.loads(f.read_bytes())
    assert_fields=dict(kind='stage2_pilot10_portable_sft_terminal',status='passed',city='porto',
                       task='destination',seed=42,device='cpu',test_dispatch_allowed=False)
    if (any(terminal.get(k)!=v for k,v in assert_fields.items())
            or terminal['variant'] not in ('E3-a','E3-b','E3-c')
            or not terminal['training_audit']['optimizer_layout_verified']
            or not terminal['training_audit']['final_adapter_equals_epoch2']
            or terminal['training_audit']['canonical_train_visits']!=102754):
        raise ValueError('Expected a verified full Porto destination SFT')
    run_path=Path(terminal['sft_run']).relative_to(root)
    if run_path.parts[:3]!=('artifacts','runs','porto') or len(run_path.parts)!=4:
        raise ValueError('Unexpected original Porto run path')
    artifact=terminal['artifact_sha256']
    record=regular(run_path/'run.json')
    run_sha=terminal['source_run_sha256']
    if artifact[str(record)]!=run_sha or digest(record)!=run_sha:
        raise ValueError('Portable SFT run is not bound to its terminal')
    run=json.loads(record.read_bytes())
    expected=dict(kind='stage2_pilot10_sft',status='completed',mode='full',seed=42,
                  city='porto',task='destination',variant=terminal['variant'],
                  execution_variant='portable_certified_task_corpus',
                  completed_epochs=2,selected_train_rows=51377,optimizer_steps=1606,
                  test_dispatch_allowed=False)
    if any(run.get(k)!=v for k,v in expected.items()) or run['git_revision']!=terminal['source_git_revision']:
        raise ValueError('Completed training record does not match the certificate')
    eng_path=Path(run['engineering_gate']['path']).relative_to(root)
    if eng_path.parts[:2]!=('artifacts','checks') or len(eng_path.parts)!=3:
        raise ValueError('Original engineering evidence path differs')
    for name, checksum in artifact.items():
        f=Path(name)
        if not f.is_absolute() or '..' in f.parts:
            raise ValueError('Expected canonical terminal source path')
        if f.is_relative_to(root/run_path) or f.is_relative_to(root/eng_path):
            rel=f.relative_to(root)
            file=regular(rel)
            if digest(file)!=checksum:
                raise ValueError('Run artifact differs: '+str(file))
            register(ship,str(rel),checksum)
        else:
            register(local,name,checksum)
    register(ship,str(path),terminal_sha)
    arms.append(dict(city='porto',variant=terminal['variant'],task='destination',
                     terminal=str(path),terminal_sha256=terminal_sha,sft_run=str(run_path),sft_sha256=run_sha))
if len({r['variant'] for r in arms}) != len(arms):
    raise ValueError('Only one source terminal per requested variant')
size=sum(regular(name).stat().st_size for name in ship)
print(json.dumps(dict(kind='portable_stage2_sft_backup_transfer',arms=arms,files=ship,required_existing=local,
                      source_scope_bytes=size,test_dispatch_allowed=False)))
"""

DEST = REMOTE_CHECKS + r"""
plan=json.loads(sys.argv[1])
for name,expected in plan['required_existing'].items():
    path=Path(name)
    if (not path.is_file() or path.resolve()!=path or digest(path)!=expected):
       raise ValueError('Pre-existing dependency differs on 3090s: '+name)
missing=[]
for name,checksum in plan['files'].items():
    p=root/name
    if p.exists() or p.is_symlink():
        if digest(regular(name))!=checksum:
            raise ValueError('Different destination bytes: '+name)
    else:
        missing.append(name)
print(json.dumps(missing))
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terminal',nargs=2,action='append',required=True,metavar=('PATH','SHA256'))
    args=parser.parse_args()
    for name,digest in args.terminal:
        p=PurePosixPath(name)
        if (p.is_absolute() or '..' in p.parts or p.parts[:2]!=('artifacts','checks')
                or not re.fullmatch(r'[0-9a-f]{64}',digest)
                or not re.fullmatch(r'[-a-zA-Z0-9_/.]+',name)):
            parser.error('Expected an owned relative terminal and explicit SHA-256')
    raw=remote('4090s',['python3','-c',PLAN,json.dumps(args.terminal)],capture_output=True,text=True).stdout
    plan=json.loads(raw)
    missing=json.loads(remote('3090s',['python3','-c',DEST,raw],capture_output=True,text=True).stdout)
    if len(set(missing))!=len(missing) or not set(missing)<=set(plan['files']):
        raise ValueError('Unexpected destination list')
    print(f"Verified source plan, {len(missing)} files to copy",flush=True)
    if missing:
        subset=json.dumps({'files':{name:plan['files'][name] for name in missing}})
        source='cd '+shlex.quote(ROOT)+' && '+shlex.join(
            ['tar','--verbatim-files-from','--no-recursion','-cf','-','--',*missing])
        with subprocess.Popen(['ssh','-T','-o','BatchMode=yes','4090s',source],stdout=subprocess.PIPE) as export:
            try:
                remote('3090s',['python3','-c',RECEIVE,subset],stdin=export.stdout)
            finally:
                export.stdout.close()
            if export.wait()!=0:
                raise RuntimeError('Source stream failed')
    plan.pop('required_existing')
    plan.update(status='verified',source_host='4090s',destination_host='3090s',transferred_files=missing,
                verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print(json.dumps(plan,indent=2),flush=True)


if __name__=='__main__':
    main()
