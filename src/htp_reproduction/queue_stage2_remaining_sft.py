"""Remaining ten task combinations: real GPU check, full SFT, CPU verification.

Existing E3-a given-route queues retain ownership of their two combinations.
No runner/training protocol is modified. Each stage has an immutable attempt.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT,dump_json,revision,sha256
from .gpu_guard import claim_gpus
from .h1_sources import CITY_COUNTS
from .queue_stage2_tasks import jobs as task_jobs,dependency_ready as task_ready,existing_attempts
from .queue_stage2_tasks import SOURCES as TASK_SOURCES
from .queue_stage2_tokenizers import eligible_gpus
from .stage2_gpu_check import idle
from .stage2_sft_core import CONFIG
from .stage2_sft_run import SOURCES as TRAIN_SOURCES,check_engineering_record,update_budget
from .stage2_sft_source import terminal_sft_record
from .verify_stage2_sft import SOURCES as VERIFY_SOURCES


TRAIN_MODULE='htp_reproduction.stage2_sft_run'
VERIFY_MODULE='htp_reproduction.verify_stage2_sft'
SOURCES=sorted(set(TASK_SOURCES+VERIFY_SOURCES+[
    'src/htp_reproduction/queue_stage2_remaining_sft.py','src/htp_reproduction/queue_stage2_tokenizers.py']))


def jobs(root=ROOT):
    result=[]
    for base in task_jobs(root):
        if base['stage']!='preflight':continue
        stem=f'stage2_{base["city"]}_{base["variant"].lower().replace("-","")}_{base["task"]}'
        engineering=root/'artifacts/stage2_sft'/f'{stem}_sft_engineering_seed42_attempt1'
        full=root/'artifacts/stage2_sft'/f'{stem}_full_sft_seed42_attempt1'
        terminal=root/'artifacts/checks'/f'{full.name}_terminal_verification_attempt1.json'
        for mode,output in [('engineering',engineering),('full',full),('verification',terminal)]:
            result.append(dict(city=base['city'],variant=base['variant'],task=base['task'],mode=mode,
                experiment_id=output.stem if mode=='verification' else output.name,
                corpus=base['corpus'],verification=base['verification'],preflight=base['output'],
                engineering=str(engineering),sft_run=str(full),output=str(output),
                queue=str(root/'artifacts/queues'/(output.stem if mode=='verification' else output.name)),
                task_dependency=base))
    return result


def readiness(job,root=ROOT):
    try:
        ok,reason=task_ready(job['task_dependency'])
        if not ok:return False,reason
        p=Path(job['preflight'])/'run.json'
        if not p.exists():return False,'waiting_cpu_preflight'
        r=json.loads(p.read_text());n=CITY_COUNTS[job['city']]['train']
        if (r.get('kind')!='stage2_sft_cpu_preflight' or r.get('status')!='completed' or r.get('mode')!='preflight'
                or r.get('seed')!=42 or r.get('full_train_rows')!=n or r.get('config')!=CONFIG
                or r.get('budget')!=update_budget(n) or any(r.get(k)!=job[k] for k in ['city','variant','task'])
                or r.get('source_task_run_sha256')!=sha256(Path(job['corpus'])/'run.json')
                or r.get('terminal_verification_sha256')!=sha256(job['verification'])
                or r.get('source_code_sha256')!={name:sha256(root/name) for name in TRAIN_SOURCES}):
            raise ValueError('waiting_exact_complete_cpu_preflight')
        if job['mode'] in ['full','verification']:
            ep=Path(job['engineering'])/'run.json'
            if not ep.exists():return False,'waiting_own_real_1p7b_engineering'
            eng=json.loads(ep.read_text());check_engineering_record(eng,r)
            if eng.get('experiment_id')!=Path(job['engineering']).name:raise ValueError('engineering_identity_mismatch')
        if job['mode']=='verification':
            fp=Path(job['sft_run'])/'run.json'
            if not fp.exists():return False,'waiting_own_full_sft'
            full=json.loads(fp.read_text());terminal_sft_record(full,train_rows=n)
            if (any(full.get(k)!=job[k] for k in ['city','variant','task'])
                    or full.get('experiment_id')!=Path(job['sft_run']).name
                    or full.get('source_task_run_sha256')!=r['source_task_run_sha256']
                    or full.get('terminal_verification_sha256')!=r['terminal_verification_sha256']
                    or full.get('source_code_sha256')!=r['source_code_sha256']
                    or full.get('engineering_gate',{}).get('path')!=job['engineering']
                    or full.get('engineering_gate',{}).get('run_sha256')!=sha256(ep)):
                raise ValueError('full_sft_identity_or_source_mismatch')
        return True,'ready_for_independent_deep_worker_authentication'
    except (OSError,ValueError,KeyError,TypeError) as error:return False,str(error)


def command(job,gpu=None):
    cmd=['uv','run','--frozen','python','-m']
    if job['mode']=='verification':
        if gpu is not None:raise ValueError('CPU verifier cannot allocate GPU')
        return cmd+[VERIFY_MODULE,'--sft-run',job['sft_run'],'--output',job['output']]
    if type(gpu) is not int or gpu<0:raise ValueError('Exactly one physical GPU required')
    cmd+=[TRAIN_MODULE,'--city',job['city'],'--variant',job['variant'],'--task',job['task'],
        '--mode',job['mode'],'--corpus',job['corpus'],'--verification',job['verification'],
        '--gpu',str(gpu),'--output',job['output']]
    if job['mode']=='full':cmd+=['--engineering-run',job['engineering']]
    return cmd


def processes(proc=Path('/proc'),root=ROOT):
    """True project argv reserves pending GPU starts before CUDA allocation."""
    found=[]
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
            if '-m' not in argv:continue
            module=argv[argv.index('-m')+1]
            if not module.startswith('htp_reproduction.') or (p/'cwd').resolve()!=root.resolve():continue
            output=None;gpus=[];unknown_gpu=False
            if '--output' in argv and argv.index('--output')+1<len(argv):
                output=str((root/argv[argv.index('--output')+1]).resolve())
            for flag in ['--gpu','--gpus']:
                if flag not in argv:continue
                try:gpus.extend(int(v) for v in argv[argv.index(flag)+1].split(','))
                except (ValueError,IndexError):unknown_gpu=True
            found.append(dict(pid=int(p.name),module=module,output=output,gpus=gpus,unknown_gpu=unknown_gpu,argv=argv))
        except (OSError,UnicodeDecodeError,IndexError):continue
    return found


def available_gpus(raw,live):
    if any(p['unknown_gpu'] for p in live):return []
    reserved={g for p in live for g in p['gpus']}
    return [g for g in eligible_gpus(raw) if g not in reserved]


def launch(job,gpu,state,children):
    # Caller owns the GPU launch lock; worker takes that same lock before its
    # CPU authentication and repeats physical idle checks before allocating CUDA.
    launch_git=revision();live=processes()
    if existing_attempts(job) or any(p['output']==job['output'] for p in live):raise RuntimeError('Existing attempt or real worker')
    ok,reason=readiness(job)
    if not ok:raise RuntimeError(reason)
    if gpu is None:
        if any(p['module']==VERIFY_MODULE for p in live):raise RuntimeError('CPU verifier already active')
    elif any(p['unknown_gpu'] or gpu in p['gpus'] for p in live):raise RuntimeError('GPU reserved by real project argv')
    q=Path(job['queue']);q.mkdir(parents=True,exist_ok=False);cmd=command(job,gpu)
    threads='1' if gpu is None else '2'
    settings=dict(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS=threads,TOKENIZERS_PARALLELISM='false')
    env=os.environ.copy();env.update(settings)
    with (q/'worker.log').open('x') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,start_new_session=True)
    children[job['output']]=dict(handle=child,mode=job['mode'],gpu=gpu)
    entry=dict(experiment_id=job['experiment_id'],mode=job['mode'],pid=child.pid,command=cmd,gpu=gpu,
        git_revision=launch_git,started_utc=datetime.now(timezone.utc).isoformat(),output=job['output'],
        environment=settings,log=str(q/'worker.log'),queue_pid=os.getpid())
    dump_json(q/'launch.json',entry);state['launches'].append(entry);print(json.dumps(entry),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    git=revision();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/gpu_locks/stage2_remaining_sft_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={n:sha256(ROOT/n) for n in SOURCES};todo=jobs();children={}
        state=dict(status='waiting',git_revision=git,queue_pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
            source_code_sha256=hashes,jobs=todo,interval_seconds=30,launches=[],no_retries=True,
            max_owned_cpu_verifiers=1,policy='Own CPU preflight -> own real engineering -> full fresh seed42 SFT -> CPU terminal verification; 10 remaining combinations only')
        while True:
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if any(sha256(ROOT/n)!=v for n,v in hashes.items()):state['status']='stopped_source_changed';break
            live=processes();state['verified_processes']=live
            owned={out:info['handle'].poll() for out,info in children.items()}
            state['owned_child_exit_codes']=owned;active={out for out,code in owned.items() if code is None}
            active.update(p['output'] for p in live if p['output'] is not None)
            pending=[];existing=[]
            for job in todo:
                history=existing_attempts(job)
                if history or job['output'] in active:existing.append(dict(experiment_id=job['experiment_id'],history=history))
                else:
                    ok,reason=readiness(job);pending.append(dict(**job,ready=ok,reason=reason))
            state.update(status='waiting',pending=pending,existing_attempts=existing)
            if not pending:state['status']='all_jobs_dispatched_or_existing';break
            cpu=next((j for j in pending if j['ready'] and j['mode']=='verification'),None)
            gpu_job=next((j for j in pending if j['ready'] and j['mode']!='verification'),None)
            if cpu and not any(p['module']==VERIFY_MODULE for p in live) and not any(
                    owned[out] is None and info['mode']=='verification' for out,info in children.items()):
                try:launch(cpu,None,state,children)
                except (RuntimeError,FileExistsError) as error:state['last_cpu_wait_reason']=str(error)
            try:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                state['resource_snapshot']=raw.strip().splitlines()
                candidates=available_gpus(raw,live);state['eligible_unreserved_gpus']=candidates
                if gpu_job:
                    for gpu in candidates:
                        if any(owned[out] is None and info['gpu']==gpu for out,info in children.items()):continue
                        try:
                            with claim_gpus([gpu]):idle(gpu);launch(gpu_job,gpu,state,children)
                            break
                        except (RuntimeError,FileExistsError) as error:state['last_gpu_wait_reason']=str(error)
            except subprocess.CalledProcessError as error:state.update(status='waiting_resource_query_error',last_gpu_wait_reason=str(error))
            dump_json(args.output/'state.json',state);time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__=='__main__':main()
