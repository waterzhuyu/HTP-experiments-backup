"""One CPU task preparation/verification/preflight worker after real full exports.

Ten remaining city/variant/task combinations; the two already complete E3-a
given-route combinations are deliberately absent. Each attempt is immutable.
Lightweight dispatch gates do not replace the workers' deep authentication.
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
from .h1_sources import CITY_COUNTS


MODULES=dict(corpus='htp_reproduction.stage2_task_corpus',
    verification='htp_reproduction.verify_stage2_task_corpus',preflight='htp_reproduction.stage2_sft_run')
# Explicit union of the workers and their transitive project dependencies. Do not
# import the training runner (and allocate a Torch runtime) in a waiting queue.
SOURCES=['src/htp_reproduction/'+n+'.py' for n in [
    'queue_stage2_tasks','stage2_task_corpus','stage2_task_source','stage2_encoded_source',
    'verify_stage2_task_corpus','verify_stage2_token_budget','stage2_token_budget','stage2_text',
    'stage2_destination_labels','stage2_destination','stage2_codec','stage2_segments',
    'stage2_sft_run','stage2_sft_core','stage2_sft_data','stage2_gpu_check','gpu_guard',
    'h1_sources','h1_probes','stage2_matching','common']]+['uv.lock']


def jobs(root=ROOT):
    result=[]
    settings=[(city,variant,task) for variant in ['E3-a','E3-c','E3-b']
        for city in ['chengdu','porto'] for task in ['destination','given_route']
        if (variant,task)!=('E3-a','given_route')]
    for city,variant,task in settings:
        short=variant.lower().replace('-','');stem=f'stage2_{city}_{short}_{task}'
        view='prefix80' if task=='destination' else 'full_native'
        corpus=root/'artifacts/stage2_tasks'/f'{stem}_full_corpus_seed42_attempt1'
        verification=root/'artifacts/checks'/f'{stem}_task_corpus_terminal_verification_attempt1.json'
        preflight=root/'artifacts/checks'/f'{stem}_sft_cpu_preflight_seed42_attempt1'
        for stage,output in [('corpus',corpus),('verification',verification),('preflight',preflight)]:
            result.append(dict(city=city,variant=variant,task=task,view=view,stage=stage,
                experiment_id=output.stem if stage=='verification' else output.name,
                corpus=str(corpus),verification=str(verification),output=str(output),
                queue=str(root/'artifacts/queues'/(output.stem if stage=='verification' else output.name)),
                encoded=str(root/'artifacts/stage2_encoded'/f'stage2_{city}_{short}_{view}_full_encoding_seed42_attempt1'),
                labels=str(root/'artifacts/stage2_destination'/f'stage2_{city}_full_destination_labels_seed42_attempt1'),
                budget_verification=str(root/'artifacts/checks'/f'stage2_{city}_token_budget_terminal_verification_attempt1.json')))
    return result


def record(path):
    path=Path(path)
    if not path.is_file():raise ValueError('waiting_missing_dependency: '+str(path))
    return json.loads(path.read_text())


def identity(r,job,kind):
    if (r.get('kind')!=kind or r.get('status')!='completed' or r.get('seed')!=42
            or any(r.get(k)!=job[k] for k in ['city','variant','view'])
            or r.get('counts')!=CITY_COUNTS[job['city']]
            or r.get('full_unique_coverage')!=sum(CITY_COUNTS[job['city']].values())):
        raise ValueError('waiting_completed_full_identity: '+kind)


def dependency_ready(job):
    try:
        counts=CITY_COUNTS[job['city']]
        if job['stage']=='corpus':
            r=record(Path(job['encoded'])/'run.json');identity(r,job,'stage2_full_encoded_corpus')
            for split,n in counts.items():
                s=r.get('splits',{}).get(split,{})
                if (s.get('status')!='completed' or s.get('expected')!=n or not s.get('full_unique_coverage')
                        or s.get('summary',{}).get('samples')!=n):raise ValueError('waiting_complete_encoded_split')
            if job['task']=='destination':
                labels=record(Path(job['labels'])/'run.json')
                if (labels.get('kind')!='stage2_full_destination_labels' or labels.get('status')!='completed'
                        or labels.get('seed')!=42 or labels.get('city')!=job['city'] or labels.get('counts')!=counts
                        or any(labels.get('splits',{}).get(s,{}).get('samples')!=n for s,n in counts.items())):
                    raise ValueError('waiting_complete_independent_labels')
        else:
            path=Path(job['corpus'])/'run.json';r=record(path);identity(r,job,'stage2_full_task_corpus')
            if r.get('task')!=job['task']:raise ValueError('task_identity_mismatch')
            for split,n in counts.items():
                s=r.get('splits',{}).get(split,{})
                if s.get('status')!='completed' or s.get('samples')!=n or not s.get('full_unique_coverage'):
                    raise ValueError('waiting_complete_task_split')
            if job['task']=='given_route':
                b=record(job['budget_verification'])
                if (b.get('kind')!='stage2_token_budget_terminal_verification' or b.get('status')!='passed'
                        or b.get('city')!=job['city']):raise ValueError('waiting_passed_full_train_cost_check')
            if job['stage']=='preflight':
                v=record(job['verification'])
                if (v.get('kind')!='stage2_task_corpus_terminal_verification' or v.get('status')!='passed'
                        or any(v.get(k)!=r.get(k) for k in ['city','variant','task','full_unique_coverage'])
                        or v.get('source_experiment_id')!=r['experiment_id']
                        or v.get('source_git_revision')!=r['git_revision'] or v.get('source_run_sha256')!=sha256(path)):
                    raise ValueError('waiting_passed_exact_task_verification')
                for split,n in counts.items():
                    s=v.get('splits',{}).get(split,{})
                    if (s.get('rows')!=n or s.get('complete_unique_ids') is not True
                            or s.get('all_text_and_token_boundaries_verified') is not True):
                        raise ValueError('waiting_complete_verified_split')
        return True,'ready_for_deep_authentication_in_worker'
    except (OSError,ValueError,KeyError,TypeError) as error:return False,str(error)


def command(job):
    cmd=['uv','run','--frozen','python','-m',MODULES[job['stage']]]
    if job['stage']=='verification':
        cmd+=['--corpus',job['corpus']]
        if job['task']=='given_route':cmd+=['--budget-verification',job['budget_verification']]
    else:
        cmd+=['--city',job['city'],'--variant',job['variant'],'--task',job['task']]
        if job['stage']=='corpus':
            cmd+=['--encoded',job['encoded'],'--model','/workspace/guozuyu/htp_models/Qwen3-1.7B']
            if job['task']=='destination':cmd+=['--labels',job['labels']]
        else:cmd+=['--mode','preflight','--corpus',job['corpus'],'--verification',job['verification']]
    return cmd+['--output',job['output']]


def existing_attempts(job):
    # Even a previous attempt with only a launch directory must be investigated,
    # never silently retried. A broken symlink also counts as existing evidence.
    return sorted({str(p) for key in ['output','queue'] for p in Path(job[key]).parent.glob(
        Path(job[key]).name.replace('attempt1','attempt*'))})


def live_workers(proc=Path('/proc'),root=ROOT):
    live={}
    for path in proc.iterdir():
        if not path.name.isdigit():continue
        try:
            argv=[v.decode() for v in (path/'cmdline').read_bytes().split(b'\0') if v]
            if '-m' not in argv or argv[argv.index('-m')+1] not in MODULES.values():continue
            if (path/'cwd').resolve()!=root.resolve():continue
            if argv[argv.index('-m')+1]==MODULES['preflight']:
                if '--mode' not in argv or argv[argv.index('--mode')+1]!='preflight':continue
            output=(str((root/argv[argv.index('--output')+1]).resolve()) if '--output' in argv
                else 'unknown_output_pid_'+path.name)
            live.setdefault(output,[]).append(dict(pid=int(path.name),argv=argv))
        except (OSError,ValueError,IndexError,UnicodeDecodeError):continue
    return live


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    rev=revision();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/queues/stage2_tasks_queue.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={name:sha256(ROOT/name) for name in SOURCES};todo=jobs();children={}
        state=dict(status='waiting',git_revision=rev,queue_pid=os.getpid(),jobs=todo,launches=[],
            source_code_sha256=hashes,started_utc=datetime.now(timezone.utc).isoformat(),interval_seconds=30,
            max_concurrent_workers=1,device='cpu',cpu_threads_per_worker=1,no_gpu_allocation=True,no_retries=True)
        while True:
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
                state.update(status='stopped_source_changed',reason='Review before scheduling');break
            live=live_workers();owned={out:child.poll() for out,child in children.items()}
            active=set(live)|{out for out,code in owned.items() if code is None}
            state.update(verified_processes=live,owned_child_exit_codes=owned,active_outputs=sorted(active))
            pending=[];existing=[]
            for job in todo:
                history=existing_attempts(job)
                if history or job['output'] in active:existing.append(dict(experiment_id=job['experiment_id'],history=history))
                else:
                    ready,reason=dependency_ready(job);pending.append(dict(**job,ready=ready,reason=reason))
            state.update(status='waiting',pending=pending,existing_attempts=existing)
            if not pending and not active:state['status']='all_jobs_dispatched_or_existing';break
            ready=next((job for job in pending if job['ready']),None)
            if ready and not active:
                try:
                    launch_revision=revision()
                    if existing_attempts(ready) or live_workers():raise RuntimeError('Attempt or CPU worker appeared before launch')
                    ok,reason=dependency_ready(ready)
                    if not ok:raise RuntimeError(reason)
                    q=Path(ready['queue']);q.mkdir(parents=True,exist_ok=False);cmd=command(ready)
                    env=os.environ.copy();settings=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false');env.update(settings)
                    with (q/'worker.log').open('x') as log:
                        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
                            stderr=subprocess.STDOUT,start_new_session=True)
                    children[ready['output']]=child
                    launch=dict(experiment_id=ready['experiment_id'],stage=ready['stage'],pid=child.pid,command=cmd,
                        output=ready['output'],log=str(q/'worker.log'),git_revision=launch_revision,queue_pid=os.getpid(),
                        environment=settings,started_utc=datetime.now(timezone.utc).isoformat(),device='cpu')
                    dump_json(q/'launch.json',launch);state['launches'].append(launch);print(json.dumps(launch),flush=True)
                except (RuntimeError,FileExistsError) as error:state['last_wait_reason']=str(error)
            dump_json(args.output/'state.json',state);time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__=='__main__':main()
