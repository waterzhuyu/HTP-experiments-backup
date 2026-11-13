"""At most two CPU-only full exports after real terminal dependencies exist.

Never starts old reproduction, retrains a model, or repeats an existing attempt.
Actual /proc command lines plus owned child handles determine occupied slots.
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
from .stage2_encode_run import SOURCES as ENCODER_SOURCES


MODULE='htp_reproduction.stage2_encode_run'
SOURCES=[*ENCODER_SOURCES,'src/htp_reproduction/queue_stage2_encoding.py']


def jobs():
    settings=[(c,'E3-a','prefix80') for c in ['chengdu','porto']]
    settings += [(c,v,view) for c,v in [('chengdu','E3-c'),('chengdu','E3-b'),('porto','E3-c'),('porto','E3-b')]
        for view in ['full_native','prefix80']]
    result=[]
    for city,variant,view in settings:
        short=variant.lower().replace('-','')
        eid=f'stage2_{city}_{short}_{view}_full_encoding_seed42_attempt1'
        tokenizer=(ROOT/'artifacts/runs'/city/(f'htp_{city}_full_seed42' if variant=='E3-a'
            else f'stage2_{city}_{short}_full_tokenizer_seed42_attempt1'))
        result.append(dict(city=city,variant=variant,view=view,experiment_id=eid,
            tokenizer=str(tokenizer),matching=str(ROOT/'artifacts/stage2_prefix'/f'stage2_{city}_prefix80_full_matching_seed42_attempt1'),
            output=str(ROOT/'artifacts/stage2_encoded'/eid),queue=str(ROOT/'artifacts/queues'/eid)))
    return result


def dependency_ready(job):
    path=Path(job['tokenizer'])/'run.json'
    if not path.exists():return False,'waiting_tokenizer_start'
    t=json.loads(path.read_text())
    if t.get('status')!='completed':return False,'tokenizer_'+str(t.get('status','unknown'))
    if t.get('city')!=job['city'] or t.get('completed_epochs')!=100 or t.get('seed')!=42:
        return False,'tokenizer_terminal_contract_mismatch'
    if job['variant']!='E3-a' and (t.get('kind')!='stage2_full_tokenizer_training' or t.get('variant')!=job['variant']):
        return False,'tokenizer_kind_or_variant_mismatch'
    if job['view']=='prefix80':
        path=Path(job['matching'])/'run.json'
        if not path.exists():return False,'waiting_matching_start'
        m=json.loads(path.read_text());counts=CITY_COUNTS[job['city']]
        if m.get('status')!='completed':return False,'matching_'+str(m.get('status','unknown'))
        if (m.get('kind')!='stage2_matching_full-prefix' or m.get('city')!=job['city'] or m.get('seed')!=42
                or m.get('counts')!=counts or m.get('view')!='prefix80'
                or any(m.get('splits',{}).get(s,{}).get('status')!='completed'
                    or m['splits'][s].get('samples')!=n or not m['splits'][s].get('unique_full_coverage')
                    for s,n in counts.items())):
            return False,'matching_terminal_contract_mismatch'
    return True,'ready_for_deep_authentication_in_worker'


def live_exports():
    result={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            argv=[p.decode() for p in (path/'cmdline').read_bytes().split(b'\0') if p]
            if MODULE not in argv or '-m' not in argv or argv[argv.index('-m')+1]!=MODULE:continue
            if (path/'cwd').resolve()!=ROOT:continue
            output=argv[argv.index('--output')+1]
            result.setdefault(output,[]).append(dict(pid=int(path.name),argv=argv))
        except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError,UnicodeDecodeError):continue
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    rev=revision();args.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/queues/stage2_encoding_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources={n:sha256(ROOT/n) for n in SOURCES};todo=jobs();children={}
        state=dict(status='waiting',git_revision=rev,queue_pid=os.getpid(),jobs=todo,launches=[],
            source_code_sha256=sources,started_utc=datetime.now(timezone.utc).isoformat(),
            interval_seconds=30,max_concurrent_exports=2,device='cpu',cpu_threads_per_worker=1,
            no_retries=True,no_gpu_allocation=True)
        while True:
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if any(sha256(ROOT/n)!=digest for n,digest in sources.items()):
                state.update(status='stopped_source_changed',reason='Review implementation before scheduling');break
            live=live_exports();state['verified_processes']=live
            owned={out:child.poll() for out,child in children.items()};state['owned_child_exit_codes']=owned
            active=set(live)|{out for out,code in owned.items() if code is None}
            state['active_outputs']=sorted(active);pending=[];existing=[]
            for job in todo:
                if Path(job['output']).exists() or Path(job['queue']).exists() or job['output'] in active:
                    existing.append(job['experiment_id'])
                else:
                    ready,reason=dependency_ready(job);pending.append(dict(**job,ready=ready,reason=reason))
            state.update(pending=pending,existing_attempts=existing,status='waiting')
            if not pending:
                state['status']='all_jobs_dispatched_or_existing';break
            if len(active)<2:
                ready=next((j for j in pending if j['ready']),None)
                if ready:
                    try:
                        launch_revision=revision();q=Path(ready['queue']);out=Path(ready['output'])
                        if q.exists() or out.exists():raise FileExistsError('Existing attempt never repeated')
                        q.mkdir(parents=True,exist_ok=False)
                        cmd=['uv','run','--frozen','python','-m',MODULE,'--city',ready['city'],'--variant',ready['variant'],
                            '--view',ready['view'],'--tokenizer',ready['tokenizer'],'--cpu-threads','1','--output',str(out)]
                        if ready['view']=='prefix80':cmd+=['--matching',ready['matching']]
                        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                            MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
                        with (q/'worker.log').open('x') as log:
                            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                stderr=subprocess.STDOUT,start_new_session=True)
                        children[str(out)]=child
                        launch=dict(experiment_id=ready['experiment_id'],pid=child.pid,command=cmd,output=str(out),
                            log=str(q/'worker.log'),git_revision=launch_revision,queue_pid=os.getpid(),device='cpu',
                            started_utc=datetime.now(timezone.utc).isoformat(),environment={k:env[k] for k in
                                ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM']})
                        dump_json(q/'launch.json',launch);state['launches'].append(launch);print(json.dumps(launch),flush=True)
                    except (RuntimeError,FileExistsError) as error:state['last_wait_reason']=str(error)
            dump_json(args.output/'state.json',state);time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__=='__main__':main()
