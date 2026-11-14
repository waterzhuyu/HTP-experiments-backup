"""Read-only CPU inspection of a failed pilot10 engineering checkpoint.

No forward, optimizer update, GPU RNG restoration, resume or release gate.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
from peft import set_peft_model_state_dict
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_sft_core import adapter_state, build_model, make_optimizer

SOURCES = ['src/htp_reproduction/audit_pilot10_sft_replay.py',
    'src/htp_reproduction/stage2_sft_core.py', 'src/htp_reproduction/common.py',
    'pyproject.toml', 'uv.lock']


def equal_tree(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(),b.cpu())
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def inspect_loaded_state(model,state,total_updates):
    """Load owned adapter/optimizer in CPU memory; never update or forward."""
    expected=state['adapter'];before=adapter_state(model)
    if (set(expected)!=set(before) or any(v.shape!=before[k].shape or v.dtype!=torch.float32
            or not bool(torch.isfinite(v).all()) for k,v in expected.items())):
        raise ValueError('Checkpoint adapter layout/dtype/finite check failed')
    result=set_peft_model_state_dict(model,dict(expected))
    if result.unexpected_keys:raise ValueError('Unexpected adapter keys')
    actual=adapter_state(model)
    mismatched=[k for k in expected if not torch.equal(actual[k],expected[k].cpu())]
    if mismatched:raise ValueError('Exact CPU adapter load differs: '+repr(mismatched))
    opt,sched=make_optimizer(model,total_updates)
    opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
    if not equal_tree(state['optimizer'],opt.state_dict()):raise ValueError('Exact CPU optimizer state load differs')
    if not equal_tree(state['scheduler'],sched.state_dict()):raise ValueError('Exact CPU scheduler state load differs')
    parameters=[p for group in opt.param_groups for p in group['params']]
    for p in parameters:
        s=opt.state[p]
        if set(s)!={'step','exp_avg','exp_avg_sq'} or float(s['step'])!=1:
            raise ValueError('Expected complete AdamW step1 slots')
        if any(s[k].shape!=p.shape or s[k].dtype!=p.dtype or not bool(torch.isfinite(s[k]).all())
                for k in ['exp_avg','exp_avg_sq']):raise ValueError('Optimizer slot shape/dtype/finite mismatch')
    random.Random().setstate(state['python_rng']);np.random.RandomState().set_state(state['numpy_rng'])
    torch.Generator(device='cpu').set_state(state['torch_rng'])
    cuda=state['cuda_rng']
    if cuda is not None and (not isinstance(cuda,list) or len(cuda)!=1 or any(
            t.dtype!=torch.uint8 or t.ndim!=1 or t.numel()==0 for t in cuda)):
        raise ValueError('Expected one opaque CUDA RNG byte vector')
    return dict(adapter_tensors=len(actual),adapter_all_exact=True,optimizer_slots=len(parameters),
        optimizer_all_exact=True,scheduler_all_exact=True,python_numpy_cpu_rng_structurally_loadable=True,
        cuda_rng_vectors=0 if cuda is None else len(cuda),cuda_rng_byte_lengths=[] if cuda is None else [t.numel() for t in cuda],
        cuda_rng_restored=False,forward_calls=0,optimizer_updates=0)


def reject_live_producer(output):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:argv=(p/'cmdline').read_bytes().decode().strip('\0').split('\0')
        except (OSError,UnicodeError):continue
        if '--output' in argv and argv[argv.index('--output')+1:argv.index('--output')+2]==[str(output)]:
            raise ValueError('Source producer still alive: '+p.name)


@contextmanager
def cpu_slot():
    path=ROOT/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def inspect(args,record):
    path=args.failed_run.resolve();runpath=path/'run.json'
    if sha256(runpath)!=args.run_sha256:raise ValueError('Failed run SHA differs')
    r=json.loads(runpath.read_text())
    if (r.get('kind')!='stage2_pilot10_sft_engineering' or r.get('status')!='failed'
            or r.get('mode')!='engineering' or r.get('seed')!=42 or r.get('data_fraction')!=.1
            or r.get('full_dispatch_allowed') is not False or r.get('test_dispatch_allowed') is not False
            or 'checkpoint replay changed adapter/token parameters' not in r.get('error','')):
        raise ValueError('Explicit failed own10% replay source required')
    reject_live_producer(path)
    evidence={str(runpath):args.run_sha256}
    def check(p,expected):
        if sha256(p)!=expected:raise ValueError('Input SHA differs: '+str(p))
        evidence[str(p)]=expected
    for name,digest in r['source_code_sha256'].items():
        check(ROOT/name,digest)
        old=subprocess.check_output(['git','show',r['git_revision']+':'+name],cwd=ROOT)
        if hashlib.sha256(old).hexdigest()!=digest:raise ValueError('Producer source/Git differs')
    for name,digest in r['base_model_files_sha256'].items():check(Path(r['base_model'])/name,digest)
    corpus=Path(r['corpus']);check(corpus/'run.json',r['source_task_run_sha256'])
    vocabpath=corpus/'shared_vocabulary.json';vocab=json.loads(vocabpath.read_text())
    corpus_run=json.loads((corpus/'run.json').read_text())
    # Vocabulary has its own content hash in the authenticated task manifest.
    candidates=[]
    def walk(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if str(key).endswith('shared_vocabulary.json') and isinstance(v,str):candidates.append(v)
                walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(corpus_run)
    if sha256(vocabpath) not in candidates:raise ValueError('Vocabulary not bound by task manifest')
    check(vocabpath,sha256(vocabpath))
    ck=path/'checkpoints/update_000001';meta=json.loads((ck/'checkpoint.json').read_text())
    check(ck/'state.pt',args.state_sha256);evidence[str(ck/'checkpoint.json')]=sha256(ck/'checkpoint.json')
    if meta['state_sha256']!=args.state_sha256 or meta['progress']!=dict(global_step=1,mode='engineering'):
        raise ValueError('Checkpoint hash/progress differs')
    if any(r.get(k)!=v for k,v in meta['contract'].items()):raise ValueError('Checkpoint contract differs from failed run')
    state=torch.load(ck/'state.pt',map_location='cpu',weights_only=False)
    if state['progress']!=meta['progress']:raise ValueError('Payload progress differs')
    model,details=build_model(r['base_model'],vocab,torch.device('cpu'))
    if details!=r['model']:raise ValueError('Constructed real1.7B model layout differs')
    result=inspect_loaded_state(model,state,r['budget']['total_updates'])
    if torch.cuda.is_initialized():raise ValueError('Read-only CPU audit initialized CUDA')
    for name,digest in evidence.items():check(Path(name),digest)
    record.update(source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=args.run_sha256,checkpoint_state_sha256=args.state_sha256,
        verified_inputs_sha256=evidence,inspection=result,real_base_model_constructed='Qwen3-1.7B BF16 base plus FP32 adapters on CPU',
        limitation='Exact CPU deserialization only. No GPU replay, forward, optimizer update, upstream population re-audit, original frozen resized-base numerical proof or SFT release. Root cause still unestablished if all checks pass.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failed-run',type=Path,required=True)
    p.add_argument('--run-sha256',required=True);p.add_argument('--state-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU audit requires empty CUDA visibility')
    if a.output.resolve().is_relative_to(a.failed_run.resolve()):p.error('Never write into failed source')
    torch.set_num_threads(1);git=revision()
    with cpu_slot():
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as f:f.write('{}\n')
        start=time.monotonic();r=dict(kind='read_only_failed_pilot10_checkpoint_cpu_inspection',status='running',
            git_revision=git,source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
            started_utc=datetime.now(timezone.utc).isoformat(),command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            device='cpu',cpu_threads=1,gpu_hours=0,training_dispatch_allowed=False,release_gate=False,
            automatic_retry_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False)
        dump_json(a.output,r)
        try:
            inspect(a,r)
            if any(sha256(ROOT/n)!=v for n,v in r['source_code_sha256'].items()):raise ValueError('Audit source changed')
            r['status']='audit_completed'
        except BaseException:r.update(status='audit_failed',error=traceback.format_exc());raise
        finally:
            r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(a.output,r)


if __name__=='__main__':main()
