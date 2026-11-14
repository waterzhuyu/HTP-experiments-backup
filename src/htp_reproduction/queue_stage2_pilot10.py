"""Only the six new pilot10 tokenizer attempts; never restores full queues."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle
from .queue_stage2_tokenizers import eligible_gpus

# Explicit repair attempts: both E3-c attempt1 failed before CUDA due to a depth guard.
JOBS=[('chengdu','E3-c',2),('porto','E3-c',2),('chengdu','E3-b',1),('porto','E3-b',1),('chengdu','E3-a',1),('porto','E3-a',1)]
SOURCES=['src/htp_reproduction/'+n+'.py' for n in ['queue_stage2_pilot10','stage2_pilot10_train',
    'stage234_pilot10','stage2_encoder','stage2_rqvae','stage2_native_data','stage2_segments',
    'stage2_vector_check','stage2_gpu_check','gpu_guard','common','h1_sources','queue_stage2_tokenizers']] + ['uv.lock']


def paths(city,variant,attempt=1):
    name=f'stage2_{city}_{variant.lower().replace("-", "")}_pilot10_tokenizer_seed42_attempt{attempt}'
    return name,ROOT/'artifacts/runs'/city/name,ROOT/'artifacts/queues'/name


def manifest(city):
    return ROOT/'artifacts/pilot10'/f'stage234_{city}_pilot10_population_seed42_attempt1'


def reserved_gpus():
    reserved=set()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            argv=p.joinpath('cmdline').read_bytes().split(b'\0')
            argv=[v.decode() for v in argv if v]
            if p.joinpath('cwd').resolve()!=ROOT or not any('htp_reproduction.' in v for v in argv):continue
            for i,v in enumerate(argv[:-1]):
                if v=='--gpu':reserved.add(int(argv[i+1]))
                if v=='--gpus':reserved.update(int(x) for x in argv[i+1].split(','))
        except (OSError,ValueError,UnicodeError):continue
    return reserved


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rev=revision();a.output=a.output.resolve()
    if not a.output.is_relative_to(ROOT/'artifacts/queues'):raise ValueError('Owned queue directory required')
    a.output.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'artifacts/gpu_locks/stage2_pilot10_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source={n:sha256(ROOT/n) for n in SOURCES}
        state=dict(queue_pid=os.getpid(),status='waiting',git_revision=rev,source_code_sha256=source,
            policy='10pct_only',test_dispatch_allowed=False,full_dispatch_allowed=False,
            interval_seconds=30,started_utc=datetime.now(timezone.utc).isoformat(),launches=[],existing_attempts=[])
        while True:
            if any(sha256(ROOT/n)!=h for n,h in source.items()):
                state.update(status='stopped_source_changed');dump_json(a.output/'state.json',state);return
            # A new engineering failure stops admission, never attempts an automatic retry.
            for launch in state['launches']:
                rp=Path(launch['output'])/'run.json'
                if rp.exists() and json.loads(rp.read_text()).get('status')=='failed':
                    state.update(status='stopped_child_failed',failed_experiment_id=launch['experiment_id'])
                    dump_json(a.output/'state.json',state);return
            pending=[]
            for city,variant,attempt in JOBS:
                name,out,q=paths(city,variant,attempt)
                if out.exists() or q.exists():
                    if name not in state['existing_attempts']:state['existing_attempts'].append(name)
                else:pending.append((city,variant,name,out,q))
            state['pending']=[x[2] for x in pending]
            state['checked_utc']=datetime.now(timezone.utc).isoformat()
            if not pending:
                state['status']='all_jobs_dispatched_or_existing';dump_json(a.output/'state.json',state);return
            try:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                reserved=reserved_gpus();state.update(resource_snapshot=raw.splitlines(),reserved_gpus=sorted(reserved))
                for gpu in eligible_gpus(raw):
                    if gpu in reserved:continue
                    try:
                        with claim_gpus([gpu]):
                            idle(gpu)
                            if gpu in reserved_gpus():continue
                            city,variant,name,out,q=pending[0];m=manifest(city)
                            mr=json.loads((m/'run.json').read_text())
                            if mr.get('status')!='completed' or mr.get('policy')!='stage234_pilot10_seed42_v1':
                                raise RuntimeError('Await exact completed manifest')
                            launch_rev=revision()
                            if out.exists() or q.exists():break
                            q.mkdir(parents=True,exist_ok=False)
                            cmd=['uv','run','--frozen','python','-m','htp_reproduction.stage2_pilot10_train',
                                '--city',city,'--variant',variant,'--manifest',str(m),'--gpu',str(gpu),'--output',str(out)]
                            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                            with (q/'worker.log').open('x') as log:
                                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,start_new_session=True)
                            launch=dict(experiment_id=name,pid=child.pid,gpu=gpu,command=cmd,output=str(out),
                                log=str(q/'worker.log'),git_revision=launch_rev,started_utc=datetime.now(timezone.utc).isoformat(),
                                manifest=str(m),manifest_sha256=sha256(m/'run.json'),queue_pid=os.getpid())
                            dump_json(q/'launch.json',launch);state['launches'].append(launch);print(json.dumps(launch),flush=True)
                        break
                    except (RuntimeError,FileNotFoundError) as error:state['last_wait_reason']=str(error)
                state['status']='waiting'
            except subprocess.CalledProcessError as error:state.update(status='waiting_resource_query_error',last_wait_reason=str(error))
            dump_json(a.output/'state.json',state);time.sleep(30)

if __name__=='__main__':main()
