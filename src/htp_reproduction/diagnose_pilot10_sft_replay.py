"""Explicit, separately reviewed pilot10 replay diagnosis; never an SFT release gate."""
import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
import torch
from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle
from .audit_pilot10_sft_replay import cpu_slot, reject_live_producer
from .stage2_pilot10_sft_run import authenticate, SOURCES as SFT_SOURCES
from .stage2_pilot10_sft_data import engineering_groups
from .stage2_sft_core import (adapter_state, answer_loss, build_model, make_optimizer,
    restore_checkpoint, save_checkpoint, train_update)
from .stage2_sft_run import index_digest
from .stage2_text import TaskCollator

SOURCES=sorted(set(SFT_SOURCES+['src/htp_reproduction/diagnose_pilot10_sft_replay.py',
    'src/htp_reproduction/audit_pilot10_sft_replay.py','pyproject.toml','uv.lock']))
RTOL=2e-4
ATOL=2e-6


def clone_cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:clone_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [clone_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(clone_cpu(v) for v in value)
    return copy.deepcopy(value)


def tensor_digest(value):
    t=value.detach().cpu().contiguous().reshape(-1)
    return dict(shape=list(value.shape),dtype=str(value.dtype),
        sha256=hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest())


def capture(model,opt,sched,device):
    """CPU-owned snapshots, no RNG draws; frozen tensors/buffers get byte hashes."""
    return dict(adapter=adapter_state(model),optimizer=clone_cpu(opt.state_dict()),
        scheduler=clone_cpu(sched.state_dict()),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state().clone(),
        cuda_rng=clone_cpu(torch.cuda.get_rng_state_all()) if torch.device(device).type=='cuda' else None,
        frozen_parameters={n:tensor_digest(p) for n,p in model.named_parameters() if not p.requires_grad},
        buffers={n:tensor_digest(b) for n,b in model.named_buffers()},
        module_training={n:m.training for n,m in model.named_modules()},
        trainable_layout={n:dict(shape=list(p.shape),dtype=str(p.dtype)) for n,p in model.named_parameters() if p.requires_grad})


def compare(expected,actual,*,rtol=RTOL,atol=ATOL):
    """Complete leaf report, using original asymmetric |actual-expected| tolerance."""
    leaves=[]
    def walk(e,a,path):
        row=dict(path=path)
        if isinstance(e,np.ndarray):e=torch.from_numpy(e.copy())
        if isinstance(a,np.ndarray):a=torch.from_numpy(a.copy())
        if isinstance(e,torch.Tensor):
            row.update(expected=tensor_digest(e))
            if not isinstance(a,torch.Tensor):row.update(exact=False,within_tolerance=False,reason='type')
            elif e.shape!=a.shape or e.dtype!=a.dtype:
                row.update(actual=tensor_digest(a),exact=False,within_tolerance=False,reason='shape_or_dtype')
            else:
                e=e.detach().cpu();a=a.detach().cpu();exact=bool(torch.equal(e,a))
                finite=bool(torch.isfinite(e).all() and torch.isfinite(a).all())
                maximum=0.;violations=0;max_ratio=0.
                for x,y in zip(e.reshape(-1).split(65536),a.reshape(-1).split(65536)):
                    if not finite:break
                    delta=(y.double()-x.double()).abs()
                    limit=atol+rtol*x.double().abs() if e.is_floating_point() else torch.zeros_like(delta)
                    violations+=int((delta>limit).sum())
                    if delta.numel():
                        maximum=max(maximum,float(delta.max()))
                        if e.is_floating_point() and (atol>0 or rtol>0):
                            ratio=torch.where(limit>0,delta/limit,torch.zeros_like(delta))
                            max_ratio=max(max_ratio,float(ratio.max()))
                row.update(actual=tensor_digest(a),exact=exact and finite,finite=finite,
                    within_tolerance=finite and violations==0,max_abs=maximum if finite else None,
                    violating_elements=violations if finite else None,
                    max_tolerance_ratio=max_ratio if finite and e.is_floating_point() else None)
        elif isinstance(e,dict) and isinstance(a,dict):
            if e.keys()!=a.keys():leaves.append(dict(path=path,exact=False,within_tolerance=False,reason='keys',
                missing=[str(k) for k in e.keys()-a.keys()],unexpected=[str(k) for k in a.keys()-e.keys()]))
            for k in e:
                if k in a:walk(e[k],a[k],path+'/'+str(k))
            return
        elif isinstance(e,(list,tuple)) and type(e) is type(a):
            if len(e)!=len(a):leaves.append(dict(path=path,exact=False,within_tolerance=False,reason='length'))
            for i,(x,y) in enumerate(zip(e,a)):walk(x,y,path+'/'+str(i))
            return
        else:
            exact=type(e) is type(a) and e==a
            if isinstance(e,float) and not math.isfinite(e):exact=False
            if isinstance(a,float) and not math.isfinite(a):exact=False
            row.update(exact=bool(exact),within_tolerance=bool(exact))
        leaves.append(row)
    walk(expected,actual,'')
    return dict(rtol=rtol,atol=atol,all_exact=all(x['exact'] for x in leaves),
        all_within_tolerance=all(x['within_tolerance'] for x in leaves),leaves=leaves)


def persist_state(output,name,value,record):
    path=output/(name+'.pt')
    if path.exists():raise FileExistsError(path)
    torch.save(value,path)
    record.setdefault('state_files',{})[name]=dict(path=str(path),sha256=sha256(path))
    dump_json(output/'run.json',record)


def replay_probe(factory,rows,collator,device,output,contract,record,*,autocast_bf16=True,eval_check=None):
    """Two continuous updates, then restore own step1 and replay step2 once."""
    def step(model,opt,sched,batch,label):
        record.setdefault('updates',[]).append(dict(label=label,status='entered'))
        dump_json(output/'run.json',record)
        metrics=train_update(model,opt,sched,batch,collator,device,autocast_bf16=autocast_bf16)
        record['updates'][-1].update(status='returned',metrics=metrics)
        dump_json(output/'run.json',record)
        return metrics
    model,opt,sched=factory()
    persist_state(output,'initial',capture(model,opt,sched,device),record)
    if eval_check is not None:record['dense_answer_only_eval']=eval_check(model)
    first=step(model,opt,sched,rows[0],'continuous_step1')
    checkpoint=output/'checkpoints/update_000001'
    save_checkpoint(checkpoint,model,opt,sched,contract=contract,progress=dict(global_step=1,mode='engineering'))
    reference=capture(model,opt,sched,device)
    persist_state(output,'before_continuous_step2',reference,record)
    second=step(model,opt,sched,rows[1],'continuous_step2')
    expected=capture(model,opt,sched,device)
    persist_state(output,'after_continuous_step2',expected,record)
    del model,opt,sched;gc.collect()
    if torch.device(device).type=='cuda':torch.cuda.empty_cache()
    model,opt,sched=factory()
    persist_state(output,'before_restore',capture(model,opt,sched,device),record)
    restore_checkpoint(checkpoint,model,opt,sched,contract=contract)
    restored=capture(model,opt,sched,device)
    persist_state(output,'after_restore',restored,record)
    # train_update itself calls model.train(); preserve raw modes, compare numerical state separately.
    numerical=lambda state:{k:v for k,v in state.items() if k!='module_training'}
    immediate=compare(numerical(reference),numerical(restored),rtol=0,atol=0)
    record['raw_restore_modes_match']=reference['module_training']==restored['module_training']
    record['mode_normalization']='Unmodified train_update calls model.train() before every update'
    dump_json(output/'immediate_restore_comparison.json',immediate)
    record['immediate_restore_all_exact']=immediate['all_exact']
    dump_json(output/'run.json',record)
    if not immediate['all_exact']:
        record['diagnosis']='immediate_restore_difference';return
    replay=step(model,opt,sched,rows[1],'restored_step2')
    actual=capture(model,opt,sched,device)
    persist_state(output,'after_restored_step2',actual,record)
    full=compare(expected,actual)
    adapters=compare(expected['adapter'],actual['adapter'])
    dump_json(output/'replay_all_state_comparison.json',full)
    dump_json(output/'replay_adapter_comparison.json',adapters)
    loss_close=math.isclose(replay['loss'],second['loss'],rel_tol=2e-4,abs_tol=2e-4)
    record.update(replay_adapter_within_original_tolerance=adapters['all_within_tolerance'],
        replay_loss_within_original_tolerance=loss_close,replay_all_state_exact=full['all_exact'],
        diagnosis='no_adapter_loss_mismatch_observed' if adapters['all_within_tolerance'] and loss_close else 'replay_difference',
        original_failure_root_cause_established=False)
    dump_json(output/'run.json',record)


def idle_unreserved(gpu,proc_root=Path('/proc')):
    ancestors=set();pid=os.getpid()
    while pid>0 and pid not in ancestors:
        ancestors.add(pid)
        try:pid=int((proc_root/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1])
        except (OSError,ValueError):break
    for p in proc_root.iterdir():
        if not p.name.isdigit() or int(p.name) in ancestors:continue
        try:
            argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            cwd=(p/'cwd').resolve()
        except (OSError,UnicodeError):continue
        if not cwd.is_relative_to(ROOT):continue
        for i,flag in enumerate(argv):
            if flag not in ['--gpu','--gpus']:continue
            try:declared=[int(x) for x in argv[i+1].split(',')]
            except (ValueError,IndexError):raise RuntimeError('Unparseable GPU reservation: '+p.name)
            if gpu in declared:raise RuntimeError('Real argv reserves GPU: '+p.name)
    return idle(gpu)


def validate_review(review,output,failed_run,source_hashes):
    if (review.get('kind')!='explicit_pilot10_replay_diagnostic_review' or review.get('reviewed') is not True
            or review.get('new_diagnostic_id')!=output.name or review.get('output')!=str(output)
            or review.get('failed_run')!=str(failed_run) or review.get('diagnostic_source_sha256')!=source_hashes
            or review.get('automatic_retry_allowed') is not False or review.get('sft_release_allowed') is not False
            or not review.get('review_note')):
        raise ValueError('Explicit committed new-ID diagnostic review required')
    for key in ['failed_run_sha256','failed_state_sha256','stopped_queue_audit_sha256']:
        if not isinstance(review.get(key),str) or len(review[key])!=64:raise ValueError('Explicit source SHA required: '+key)


def verify_stop(stop,source,review):
    if (stop.get('status')!='stopped_requires_review' or stop.get('automatic_retry_allowed') is not False
            or stop.get('restart_original_queue_allowed') is not False
            or stop.get('failed_experiment_id')!=source['experiment_id']
            or stop.get('failed_run_sha256')!=review['failed_run_sha256']):
        raise ValueError('Stopped audit does not bind this failed source')
    audit_path=Path(review['stopped_queue_audit']).resolve()
    runtime=Path(review['stopped_queue_runtime']).resolve()
    if runtime!=audit_path.parent/'runtime':raise ValueError('Stopped controller runtime differs')
    for name,h in {**stop['failure_files_sha256'],**stop['controller_files_sha256']}.items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT/'artifacts') or sha256(p)!=h:
            raise ValueError('Frozen failed/controller evidence differs: '+name)
    state=json.loads((runtime/'state.json').read_text())
    if state.get('status')!='stopped_requires_review':raise ValueError('Old controller no longer stopped')
    reject_live_producer(runtime)


def execute(a,record,review):
    source=json.loads((a.failed_run/'run.json').read_text())
    if (source.get('status')!='failed' or source.get('kind')!='stage2_pilot10_sft_engineering'
            or source.get('seed')!=42 or source.get('data_fraction')!=.1
            or 'checkpoint replay changed adapter/token parameters' not in source.get('error','')):
        raise ValueError('Original failed10% replay source required')
    reject_live_producer(a.failed_run)
    checks={a.failed_run/'run.json':review['failed_run_sha256'],
        a.failed_run/'checkpoints/update_000001/state.pt':review['failed_state_sha256'],
        Path(review['stopped_queue_audit']):review['stopped_queue_audit_sha256']}
    stop=json.loads(Path(review['stopped_queue_audit']).read_text())
    # Bind frozen stop evidence and independently reject live old controller.
    verify_stop(stop,source,review)
    for p,h in checks.items():
        if sha256(p)!=h:raise ValueError('Frozen failed evidence changed: '+str(p))
    for name,digest in source['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest or hashlib.sha256(subprocess.check_output(
                ['git','show',source['git_revision']+':'+name],cwd=ROOT)).hexdigest()!=digest:
            raise ValueError('Original producer source/Git mismatch')
    command=source['command'];kwargs={}
    for name in ['city','variant','task','tokenizer','manifest','encoded','corpus','verification','matching','labels']:
        flag='--'+name;value=command[command.index(flag)+1] if flag in command else None
        kwargs[name]=Path(value) if value is not None and name not in ['city','variant','task'] else value
    args=SimpleNamespace(**kwargs,mode='engineering',engineering_run=None)
    current=copy.deepcopy(source)
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,current)
    original=json.loads((a.failed_run/'checkpoints/update_000001/checkpoint.json').read_text())
    if contract!=original['contract'] or original['state_sha256']!=review['failed_state_sha256']:
        raise ValueError('Reauthenticated population/task/base contract differs')
    groups=engineering_groups(dataset);rows=[[dataset[i] for i in g] for g in groups]
    selection=[dict(samples=len(g),index_sha256=index_digest(g),traj_ids_sha256=index_digest(dataset.canonical_ids[g])) for g in groups]
    if selection!=source['engineering_selection']['groups']:raise ValueError('Original engineering rows differ')
    record.update(source_experiment_id=source['experiment_id'],source_git_revision=source['git_revision'],
        source_inputs_sha256={str(p):h for p,h in checks.items()},selection=selection,
        contract=contract,original_failed_checkpoint_used='Evidence binding only; fresh diagnostic step1 is replayed',
        cpu_queue_compatibility='Shared CPU slot held throughout; visible ROOT cwd/argv may defer CPU queue until diagnostic exits')
    record['cuda_before_allocation_idle']=idle_unreserved(a.gpu)
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    record['gpu_started_utc']=datetime.now(timezone.utc).isoformat();record['_gpu_clock']=time.monotonic()
    record['numerical_environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        sdpa_flash=torch.backends.cuda.flash_sdp_enabled(),sdpa_math=torch.backends.cuda.math_sdp_enabled(),
        sdpa_mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),cpu_threads=torch.get_num_threads(),
        gpu_name=torch.cuda.get_device_name(0),gpu_capability=list(torch.cuda.get_device_capability(0)))
    def factory():
        model,details=build_model(base,vocabulary,device)
        if details!=source['model']:raise ValueError('Real1.7B model layout differs')
        opt,sched=make_optimizer(model,current['budget']['total_updates'])
        return model,opt,sched
    collator=TaskCollator(tokenizer.pad_token_id)
    def eval_check(model):
        model.eval();batch={k:v.to(device) for k,v in collator(rows[0][:2]).items()}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            dense=float(model(**batch,use_cache=False).loss)
            sparse=float(answer_loss(model,batch,update_target_tokens=int((batch['labels']!=-100).sum())))
        result=dict(dense=dense,answer_only=sparse,within_original_tolerance=math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4))
        if not result['within_original_tolerance']:raise ValueError('Dense/answer-only diagnostic loss mismatch')
        return result
    replay_probe(factory,rows,collator,device,a.output,contract,record,eval_check=eval_check)
    corpus.evidence.recheck()
    for p,h in checks.items():
        if sha256(p)!=h:raise ValueError('Failed source changed during diagnosis')
    verify_stop(stop,source,review)
    for name,h in current['base_model_files_sha256'].items():
        if sha256(base/name)!=h:raise ValueError('Base changed during diagnosis')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--failed-run',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.failed_run=a.failed_run.resolve();a.review=a.review.resolve()
    if (a.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu)
            or not a.output.is_relative_to(ROOT/'artifacts/diagnostics') or 'pilot10' not in a.output.name
            or a.output.is_relative_to(a.failed_run)):
        p.error('Explicit one GPU and separate pilot10 diagnostic output required')
    git=revision();review=json.loads(a.review.read_text())
    subprocess.check_call(['git','ls-files','--error-unmatch',str(a.review.relative_to(ROOT))],cwd=ROOT,stdout=subprocess.DEVNULL)
    hashes={n:sha256(ROOT/n) for n in SOURCES};validate_review(review,a.output,a.failed_run,hashes)
    if any((ROOT/'artifacts').glob('**/'+a.output.name)):raise FileExistsError('Any historical diagnostic ID forbids reuse')
    torch.set_num_threads(2)
    # Keep real argv/cwd visible. No controller or launch retry is provided.
    with claim_gpus([a.gpu]),cpu_slot():
        initial=idle_unreserved(a.gpu);a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
        r=dict(kind='pilot10_sft_replay_diagnostic',status='running',experiment_id=a.output.name,output=str(a.output),
            git_revision=git,source_code_sha256=hashes,review_sha256=sha256(a.review),initial_idle=initial,
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],gpu=a.gpu,seed=42,
            started_utc=datetime.now(timezone.utc).isoformat(),release_gate=False,sft_release_allowed=False,
            automatic_retry_allowed=False,test_dispatch_allowed=False,full_dispatch_allowed=False,
            formal_hypothesis_result=False,original_failure_root_cause_established=False)
        dump_json(a.output/'run.json',r)
        try:
            execute(a,r,review)
            if any(sha256(ROOT/n)!=h for n,h in hashes.items()):raise ValueError('Diagnostic source changed')
            r['status']='diagnostic_completed'
        except BaseException:r.update(status='diagnostic_failed',error=traceback.format_exc());raise
        finally:
            if '_gpu_clock' in r:r['gpu_seconds']=time.monotonic()-r.pop('_gpu_clock')
            r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
                gpu_hours=r.get('gpu_seconds',0)/3600)
            r['evidence_files_sha256']={str(f.relative_to(a.output)):sha256(f) for f in a.output.rglob('*') if f.is_file() and f.name!='run.json'}
            dump_json(a.output/'run.json',r)


if __name__=='__main__':main()
