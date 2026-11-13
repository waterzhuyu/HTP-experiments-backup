"""Idle-GPU queue for new E3-a task SFT checks, then independent full runs."""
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
from .queue_stage2_tokenizers import eligible_gpus
from .stage2_gpu_check import idle
from .stage2_sft_run import SOURCES as RUN_SOURCES


SOURCES=RUN_SOURCES+['src/htp_reproduction/queue_stage2_sft.py','src/htp_reproduction/queue_stage2_tokenizers.py']


def job(city,mode,root=ROOT):
    suffix='sft_engineering' if mode=='engineering' else 'full_sft'
    name=f'stage2_{city}_e3a_given_route_{suffix}_seed42_attempt1'
    return dict(city=city,variant='E3-a',task='given_route',mode=mode,experiment_id=name,
        output=root/'artifacts/stage2_sft'/name,queue=root/'artifacts/queues'/name,
        corpus=root/'artifacts/stage2_tasks'/f'stage2_{city}_e3a_given_route_full_corpus_seed42_attempt1',
        verification=root/'artifacts/checks'/f'stage2_{city}_task_corpus_terminal_verification_attempt1.json')


def readiness(item,root=ROOT):
    if not item['verification'].exists():return False,'task terminal verification missing'
    v=json.loads(item['verification'].read_text())
    if v.get('status')!='passed':return False,'task terminal verification not passed'
    p=item['corpus']/'run.json'
    if not p.exists() or sha256(p)!=v.get('source_run_sha256'):return False,'task corpus differs from passed verification'
    if item['mode']=='full':
        eng=job(item['city'],'engineering',root)['output']/'run.json'
        if not eng.exists():return False,'real engineering not started'
        d=json.loads(eng.read_text())
        if d.get('status')!='completed' or d.get('checkpoint_replay',{}).get('passed') is not True:
            return False,'real engineering/replay not complete; no retries'
    return True,'ready; worker independently authenticates all data/model/code before CUDA'


def process_jobs(proc=Path('/proc')):
    result=[]
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError,PermissionError,ProcessLookupError,UnicodeError):continue
        if 'htp_reproduction.stage2_sft_run' not in args or '--output' not in args:continue
        i=args.index('--output')
        if i+1<len(args):result.append(dict(pid=int(p.name),output=str(Path(args[i+1]).resolve()),argv=args))
    return result


def already_owned(item,live):
    return item['output'].exists() or item['queue'].exists() or str(item['output']) in {p['output'] for p in live}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();git=revision()
    args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/gpu_locks/stage2_task_sft_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    jobs=[job(city,mode) for mode in ['engineering','full'] for city in ['chengdu','porto']]
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={n:sha256(ROOT/n) for n in SOURCES}
        state=dict(status='waiting',git_revision=git,queue_pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
            source_code_sha256=hashes,jobs=[{k:str(v) if isinstance(v,Path) else v for k,v in j.items()} for j in jobs],
            interval_seconds=30,launches=[],owned_child_exit_codes={},no_retries=True,
            policy='new task SFT only; each full run needs its own real engineering and fresh seed42 initialization')
        children={}
        while True:
            if any(sha256(ROOT/n)!=v for n,v in hashes.items()):
                state.update(status='stopped_source_changed');break
            try:
                state['checked_utc']=datetime.now(timezone.utc).isoformat();live=process_jobs();state['verified_processes']=live
                for name,child in children.items():
                    code=child.poll()
                    if code is not None:state['owned_child_exit_codes'][name]=code
                pending=[];ready=[]
                for item in jobs:
                    if already_owned(item,live):continue
                    ok,reason=readiness(item);pending.append(dict(experiment_id=item['experiment_id'],ready=ok,reason=reason))
                    if ok:ready.append(item)
                state['pending']=pending
                if not pending:state['status']='all_jobs_dispatched_or_existing';break
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                state.update(status='waiting',resource_snapshot=raw.strip().splitlines())
                if ready:
                    for gpu in eligible_gpus(raw):
                        try:
                            with claim_gpus([gpu]):
                                idle(gpu);launch_git=revision();item=ready[0]
                                if already_owned(item,process_jobs()) or not readiness(item)[0]:break
                                q=item['queue'];q.mkdir(parents=True,exist_ok=False)
                                command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_sft_run',
                                    '--city',item['city'],'--variant','E3-a','--task','given_route','--mode',item['mode'],
                                    '--corpus',str(item['corpus']),'--verification',str(item['verification']),
                                    '--gpu',str(gpu),'--output',str(item['output'])]
                                if item['mode']=='full':command+=['--engineering-run',str(job(item['city'],'engineering')['output'])]
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                                    OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
                                with (q/'worker.log').open('x') as log:
                                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL,start_new_session=True)
                                launch=dict(experiment_id=item['experiment_id'],launcher_pid=child.pid,command=command,gpu=gpu,
                                    git_revision=launch_git,started_utc=datetime.now(timezone.utc).isoformat(),output=str(item['output']),
                                    environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TOKENIZERS_PARALLELISM']})
                                dump_json(q/'launch.json',launch);state['launches'].append(launch);children[item['experiment_id']]=child
                                print(json.dumps(launch),flush=True)
                            break
                        except (RuntimeError,FileExistsError) as error:state['last_wait_reason']=str(error)
            except subprocess.CalledProcessError as error:state.update(status='waiting_resource_query_error',last_wait_reason=str(error))
            dump_json(args.output/'state.json',state);time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__=='__main__':main()
