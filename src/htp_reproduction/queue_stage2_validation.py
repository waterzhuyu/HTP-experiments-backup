"""Full VAL only: authenticated SFT -> inference -> CPU decoding/evaluation.

Thirty immutable stages across two cities, three variants and two tasks. TEST
has no dispatch path here: fair actual-cost protocol remains a separate gate.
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
from .queue_stage2_tasks import existing_attempts
from .queue_stage2_remaining_sft import processes,available_gpus,SOURCES as SCHEDULER_SOURCES
from .stage2_gpu_check import idle
from .stage2_sft_source import terminal_sft_record
from .stage2_inference_run import validate_inference_gate,SOURCES as INFERENCE_SOURCES
from .stage2_generation_decode_run import SOURCES as DECODE_SOURCES
from .stage2_generation_evaluate import SOURCES as GENERATION_SOURCES
from .stage2_destination_evaluate import SOURCES as DESTINATION_SOURCES


MODULES=dict(inference='htp_reproduction.stage2_inference_run',decode='htp_reproduction.stage2_generation_decode_run',
    generation_evaluation='htp_reproduction.stage2_generation_evaluate',destination_evaluation='htp_reproduction.stage2_destination_evaluate')
CPU_MODULES=set(MODULES.values())-{MODULES['inference']}
SOURCES=sorted(set(SCHEDULER_SOURCES+INFERENCE_SOURCES+DECODE_SOURCES+GENERATION_SOURCES+DESTINATION_SOURCES+[
    'src/htp_reproduction/queue_stage2_validation.py']))


def jobs(root=ROOT):
    result=[]
    for variant in ['E3-a','E3-c','E3-b']:
        for city in ['chengdu','porto']:
            for task in ['given_route','destination']:
                stem=f'stage2_{city}_{variant.lower().replace("-","")}_{task}'
                sft=root/'artifacts/stage2_sft'/f'{stem}_full_sft_seed42_attempt1'
                verification=root/'artifacts/checks'/f'{sft.name}_terminal_verification_attempt1.json'
                prefix=stem+'_full_validation'
                inference=root/'artifacts/stage2_inference'/f'{prefix}_inference_seed42_attempt1'
                decode=root/'artifacts/stage2_decoded'/f'{prefix}_decode_seed42_attempt1'
                evaluation=root/'artifacts/stage2_evaluation'/f'{prefix}_evaluation_seed42_attempt1'
                stages=[('inference',inference),('decode',decode),('generation_evaluation',evaluation)] if task=='given_route' else [
                    ('inference',inference),('destination_evaluation',evaluation)]
                for stage,output in stages:
                    result.append(dict(city=city,variant=variant,task=task,split='validation',stage=stage,
                        experiment_id=output.name,output=str(output),queue=str(root/'artifacts/queues'/output.name),
                        sft_run=str(sft),verification=str(verification),inference_run=str(inference),decode_run=str(decode)))
    return result


def read(path):
    path=Path(path)
    if not path.exists():raise ValueError('waiting_missing_dependency: '+str(path))
    return json.loads(path.read_text())


def full_validation(record,job,kind):
    count=CITY_COUNTS[job['city']]['validation']
    expected=dict(kind=kind,status='completed',seed=42,city=job['city'],variant=job['variant'],task=job['task'],
        split='validation',requested_unique_samples=count,completed_samples=count)
    if any(record.get(k)!=v for k,v in expected.items()) or record.get('full_unique_coverage') is not True:
        raise ValueError('waiting_exact_complete_full_VAL: '+kind)


def readiness(job):
    try:
        if job['split']!='validation':raise ValueError('TEST forbidden in this queue')
        if job['stage'] in ['decode','generation_evaluation'] and job['task']!='given_route':raise ValueError('Wrong decoder task')
        if job['stage']=='destination_evaluation' and job['task']!='destination':raise ValueError('Wrong destination task')
        sft_path=Path(job['sft_run'])/'run.json';sft=read(sft_path)
        terminal_sft_record(sft,train_rows=CITY_COUNTS[job['city']]['train'])
        if (any(sft.get(k)!=job[k] for k in ['city','variant','task'])
                or sft.get('experiment_id')!=Path(job['sft_run']).name):raise ValueError('SFT identity mismatch')
        v=read(job['verification']);validate_inference_gate(v,sft,job['sft_run'],sha256(sft_path))
        if job['stage']!='inference':
            raw_path=Path(job['inference_run'])/'run.json';raw=read(raw_path)
            full_validation(raw,job,'stage2_full_task_inference')
            if (raw.get('experiment_id')!=Path(job['inference_run']).name or raw.get('sft_run')!=job['sft_run']
                    or raw.get('verification')!=job['verification']
                    or raw.get('source_sft_run_sha256')!=sha256(sft_path)
                    or raw.get('terminal_verification_sha256')!=sha256(job['verification'])):
                raise ValueError('Raw inference is not from this exact terminal-verified SFT')
            if job['stage']=='generation_evaluation':
                decoded=read(Path(job['decode_run'])/'run.json');full_validation(decoded,job,'stage2_full_generated_gps_decode')
                if (decoded.get('inference_run')!=job['inference_run']
                        or decoded.get('source_inference_run_sha256')!=sha256(raw_path)
                        or decoded.get('source_inference_id')!=raw['experiment_id']
                        or decoded.get('source_inference_git')!=raw['git_revision']):
                    raise ValueError('Decoded artifact differs from its own full VAL inference')
        return True,'ready_for_worker_deep_authentication; full VAL exploration, not matched-budget TEST'
    except (OSError,ValueError,KeyError,TypeError) as error:return False,str(error)


def command(job,gpu=None):
    if job['split']!='validation':raise ValueError('TEST forbidden in this queue')
    cmd=['uv','run','--frozen','python','-m',MODULES[job['stage']]]
    if job['stage']=='inference':
        if type(gpu) is not int or gpu<0:raise ValueError('Exactly one physical GPU required')
        cmd+=['--sft-run',job['sft_run'],'--verification',job['verification'],'--split','validation','--gpu',str(gpu)]
    else:
        if gpu is not None:raise ValueError('CPU downstream stage must not allocate GPU')
        if job['stage']=='generation_evaluation':cmd+=['--decode-run',job['decode_run']]
        else:cmd+=['--inference-run',job['inference_run']]
    return cmd+['--output',job['output']]


def launch(job,gpu,state,children):
    launch_git=revision();live=processes()
    if existing_attempts(job) or any(p['output']==job['output'] for p in live):raise RuntimeError('Existing attempt or real worker')
    ready,reason=readiness(job)
    if not ready:raise RuntimeError(reason)
    if gpu is None:
        if any(p['module'] in CPU_MODULES for p in live):raise RuntimeError('CPU decode/evaluation already active')
    elif any(p['unknown_gpu'] or gpu in p['gpus'] for p in live):raise RuntimeError('GPU reserved by real project process')
    q=Path(job['queue']);q.mkdir(parents=True,exist_ok=False);cmd=command(job,gpu)
    threads='1' if gpu is None else '2';env=os.environ.copy()
    settings=dict(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS=threads,TOKENIZERS_PARALLELISM='false');env.update(settings)
    with (q/'worker.log').open('x') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True)
    children[job['output']]=dict(handle=child,gpu=gpu)
    entry=dict(experiment_id=job['experiment_id'],stage=job['stage'],split='validation',pid=child.pid,command=cmd,
        output=job['output'],gpu=gpu,log=str(q/'worker.log'),git_revision=launch_git,queue_pid=os.getpid(),
        environment=settings,started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(q/'launch.json',entry);state['launches'].append(entry);print(json.dumps(entry),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    git=revision();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/queues/stage2_validation_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={n:sha256(ROOT/n) for n in SOURCES};todo=jobs();children={}
        state=dict(status='waiting',git_revision=git,queue_pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
            jobs=todo,source_code_sha256=hashes,launches=[],interval_seconds=30,no_retries=True,
            max_owned_cpu_downstream_workers=1,split='validation',test_dispatch_allowed=False,
            policy='Complete own SFT plus passed terminal -> complete own full VAL raw predictions -> CPU downstream; no quality threshold, resampling or retries')
        while True:
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if any(sha256(ROOT/n)!=h for n,h in hashes.items()):state['status']='stopped_source_changed';break
            live=processes();state['verified_processes']=live
            owned={out:info['handle'].poll() for out,info in children.items()};state['owned_child_exit_codes']=owned
            active={out for out,code in owned.items() if code is None}|{p['output'] for p in live if p['output'] is not None}
            pending=[];existing=[]
            for job in todo:
                history=existing_attempts(job)
                if history or job['output'] in active:existing.append(dict(experiment_id=job['experiment_id'],history=history))
                else:
                    ok,reason=readiness(job);pending.append(dict(**job,ready=ok,reason=reason))
            state.update(status='waiting',pending=pending,existing_attempts=existing)
            if not pending:state['status']='all_jobs_dispatched_or_existing';break
            cpu=next((j for j in pending if j['ready'] and j['stage']!='inference'),None)
            gpu_job=next((j for j in pending if j['ready'] and j['stage']=='inference'),None)
            if cpu and not any(p['module'] in CPU_MODULES for p in live) and not any(
                    owned[out] is None and info['gpu'] is None for out,info in children.items()):
                try:launch(cpu,None,state,children)
                except (RuntimeError,FileExistsError) as error:state['last_cpu_wait_reason']=str(error)
            try:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                state['resource_snapshot']=raw.strip().splitlines();candidates=available_gpus(raw,live)
                state['eligible_unreserved_gpus']=candidates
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
