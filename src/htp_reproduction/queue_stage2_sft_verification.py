"""One CPU-only final SFT verifier at a time, after complete real training."""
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
from .stage2_sft_source import terminal_sft_record
from .verify_stage2_sft import SOURCES as VERIFY_SOURCES


MODULE='htp_reproduction.verify_stage2_sft'
SOURCES=[*VERIFY_SOURCES,'src/htp_reproduction/queue_stage2_sft_verification.py']


def jobs():
    result=[]
    for city in ['chengdu','porto']:
        eid=f'stage2_{city}_e3a_given_route_full_sft_seed42_attempt1'
        check=f'{eid}_terminal_verification_attempt1'
        result.append(dict(city=city,experiment_id=eid,check_id=check,
            sft_run=str(ROOT/'artifacts/stage2_sft'/eid),
            output=str(ROOT/'artifacts/checks'/(check+'.json')),queue=str(ROOT/'artifacts/queues'/check)))
    return result


def dependency_ready(job):
    path=Path(job['sft_run'])/'run.json'
    if not path.exists():return False,'waiting_full_sft_start'
    try:
        record=json.loads(path.read_text())
        if record.get('status')!='completed':return False,'full_sft_'+str(record.get('status','unknown'))
        terminal_sft_record(record,train_rows=CITY_COUNTS[job['city']]['train'])
        if (record.get('city')!=job['city'] or record.get('variant')!='E3-a'
                or record.get('task')!='given_route' or record.get('experiment_id')!=job['experiment_id']):
            raise ValueError('Requested source identity differs')
    except (ValueError,KeyError,TypeError):return False,'full_sft_terminal_contract_mismatch'
    return True,'ready_for_deep_authentication_in_worker'


def live_verifiers(proc_root=Path('/proc')):
    result={}
    for path in proc_root.iterdir():
        if not path.name.isdigit():continue
        try:
            argv=[p.decode() for p in (path/'cmdline').read_bytes().split(b'\0') if p]
            if '-m' not in argv or argv[argv.index('-m')+1]!=MODULE:continue
            if (path/'cwd').resolve()!=ROOT:continue
            output=argv[argv.index('--output')+1]
            result.setdefault(str(Path(output).resolve()),[]).append(dict(pid=int(path.name),argv=argv))
        except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError,UnicodeDecodeError):continue
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    rev=revision();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/queues/stage2_sft_verification_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources={n:sha256(ROOT/n) for n in SOURCES};todo=jobs();children={}
        state=dict(status='waiting',git_revision=rev,queue_pid=os.getpid(),jobs=todo,launches=[],
            source_code_sha256=sources,started_utc=datetime.now(timezone.utc).isoformat(),
            interval_seconds=30,max_concurrent_verifiers=1,device='cpu',cpu_threads_per_worker=1,
            no_retries=True,no_gpu_allocation=True)
        while True:
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if any(sha256(ROOT/n)!=digest for n,digest in sources.items()):
                state.update(status='stopped_source_changed',reason='Review implementation before scheduling');break
            live=live_verifiers();state['verified_processes']=live
            owned={out:child.poll() for out,child in children.items()};state['owned_child_exit_codes']=owned
            active=set(live)|{out for out,code in owned.items() if code is None}
            pending=[];existing=[]
            for job in todo:
                if Path(job['output']).exists() or Path(job['queue']).exists() or job['output'] in active:
                    existing.append(job['check_id'])
                else:
                    ready,reason=dependency_ready(job);pending.append(dict(**job,ready=ready,reason=reason))
            state.update(pending=pending,existing_attempts=existing,active_outputs=sorted(active),status='waiting')
            if not pending:
                state['status']='all_jobs_dispatched_or_existing';break
            if not active:
                ready=next((j for j in pending if j['ready']),None)
                if ready:
                    try:
                        launch_revision=revision();q=Path(ready['queue']);out=Path(ready['output'])
                        if q.exists() or out.exists():raise FileExistsError('Existing verification attempt never repeated')
                        q.mkdir(parents=True,exist_ok=False)
                        cmd=['uv','run','--frozen','python','-m',MODULE,'--sft-run',ready['sft_run'],'--output',str(out)]
                        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                            MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
                        with (q/'worker.log').open('x') as log:
                            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                stderr=subprocess.STDOUT,start_new_session=True)
                        children[str(out)]=child
                        launch=dict(check_id=ready['check_id'],source_experiment_id=ready['experiment_id'],pid=child.pid,
                            command=cmd,output=str(out),log=str(q/'worker.log'),git_revision=launch_revision,
                            queue_pid=os.getpid(),device='cpu',started_utc=datetime.now(timezone.utc).isoformat(),
                            environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS',
                                'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM']})
                        dump_json(q/'launch.json',launch);state['launches'].append(launch);print(json.dumps(launch),flush=True)
                    except (RuntimeError,FileExistsError) as error:state['last_wait_reason']=str(error)
            dump_json(args.output/'state.json',state);time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__=='__main__':main()
