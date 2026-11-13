"""Submit the remaining three new Stage2 tokenizer runs to idle GPUs only.

Never repairs/resumes an existing attempt or restarts reproduction queues.
An output or launch record of any status permanently excludes that attempt ID.
Processes are left for the evidence-based heartbeat to inspect and synchronize.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle


JOBS = [('chengdu', 'E3-b'), ('porto', 'E3-c'), ('porto', 'E3-b')]
SOURCES = ['src/htp_reproduction/stage2_train.py', 'src/htp_reproduction/stage2_encoder.py',
    'src/htp_reproduction/stage2_rqvae.py', 'src/htp_reproduction/stage2_native_data.py',
    'src/htp_reproduction/stage2_segments.py', 'src/htp_reproduction/stage2_vector_check.py',
    'src/htp_reproduction/gpu_guard.py', 'uv.lock']


def eligible_gpus(raw):
    rows = [tuple(int(v.strip()) for v in line.split(',')) for line in raw.splitlines() if line.strip()]
    return [index for index, memory, utilization in rows if memory <= 100 and utilization <= 1]


def paths(city, variant):
    name = f'stage2_{city}_{variant.lower().replace("-", "")}_full_tokenizer_seed42_attempt1'
    return name, ROOT / 'artifacts/runs' / city / name, ROOT / 'artifacts/queues' / name


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rev = revision()
    args.output.mkdir(parents=True, exist_ok=False)
    lock_path = ROOT / 'artifacts/gpu_locks/stage2_tokenizer_queue.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = {n:sha256(ROOT / n) for n in SOURCES}
        state = dict(status='waiting', git_revision=rev, started_utc=datetime.now(timezone.utc).isoformat(),
            queue_pid=os.getpid(), source_code_sha256=source, jobs=[dict(city=c, variant=v, experiment_id=paths(c,v)[0]) for c,v in JOBS],
            interval_seconds=30, launches=[], existing_attempts=[])
        while True:
            try:
                if any(sha256(ROOT / n) != digest for n,digest in source.items()):
                    state.update(status='stopped_source_changed', reason='Review before scheduling changed implementation')
                    break
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True)
                state['resource_snapshot'] = raw.strip().splitlines()
                state['checked_utc'] = datetime.now(timezone.utc).isoformat()
                pending = []
                for city,variant in JOBS:
                    name,out,q = paths(city, variant)
                    if out.exists() or q.exists():
                        if name not in state['existing_attempts']: state['existing_attempts'].append(name)
                    else: pending.append((city,variant,name,out,q))
                if not pending:
                    state['status'] = 'all_jobs_dispatched_or_existing'
                    break
                state.update(status='waiting', pending=[job[2] for job in pending])
                for gpu in eligible_gpus(raw):
                    try:
                        with claim_gpus([gpu]):
                            idle(gpu)
                            launch_revision = revision()
                            city,variant,name,out,q = pending[0]
                            # Output/record presence is checked again under the
                            # GPU lock. Never interpret a stale PID as permission
                            # to retry or overwrite a terminal/unknown attempt.
                            if out.exists() or q.exists(): break
                            q.mkdir(parents=True, exist_ok=False)
                            cmd = ['uv','run','--frozen','python','-m','htp_reproduction.stage2_train',
                                '--city',city,'--variant',variant,'--gpu',str(gpu),'--output',str(out)]
                            env = os.environ.copy()
                            env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
                            with (q/'worker.log').open('w') as log:
                                child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,start_new_session=True)
                            launch = dict(experiment_id=name, pid=child.pid, gpu=gpu, command=cmd, output=str(out),
                                log=str(q/'worker.log'), git_revision=launch_revision,
                                environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS']},
                                started_utc=datetime.now(timezone.utc).isoformat(), queue_pid=os.getpid())
                            dump_json(q/'launch.json',launch)
                            state['launches'].append(launch)
                            print(launch,flush=True)
                        # Child imports and claims its own lock before the next
                        # poll. Child also rechecks idle before allocating CUDA.
                        break
                    except (RuntimeError, FileExistsError) as error:
                        state['last_wait_reason'] = str(error)
            except subprocess.CalledProcessError as error:
                state.update(status='waiting_resource_query_error',last_wait_reason=str(error))
            dump_json(args.output/'state.json',state)
            time.sleep(30)
        dump_json(args.output/'state.json',state)


if __name__ == '__main__': main()
