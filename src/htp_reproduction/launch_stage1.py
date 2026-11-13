"""Guard idle cards and persist the exact launched command and exit status."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from .common import ROOT, dump_json, revision
from .gpu_guard import claim_gpus


def launch_claimed(args):
    revision()
    gpus = [int(x) for x in args.gpus.split(',')]
    if len(set(gpus)) != len(gpus):
        raise ValueError('Duplicate GPU')
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    state = {int(parts[0]): tuple(map(int, parts[1:]))
             for line in raw.splitlines() if (parts := line.split(','))}
    if any(state[g][0] > 100 or state[g][1] > 1 for g in gpus):
        raise RuntimeError(f'Requested cards not idle: {[(g,state[g]) for g in gpus]}')
    out = ROOT/'artifacts/runs'/args.city/args.exp_name
    if out.exists():
        raise FileExistsError(out)
    log = ROOT/'artifacts/logs'/(args.exp_name+'.log')
    if log.exists():
        raise FileExistsError(log)
    command = ['uv','run','--frozen','accelerate','launch','--multi_gpu','--num_processes',str(len(gpus)),
        '--num_machines','1','--mixed_precision','bf16','--main_process_port',str(args.port),
        '--num_cpu_threads_per_process','4','-m','htp_reproduction.train_stage1',
        '--city',args.city,'--exp-name',args.exp_name,'--seed','42','--expected-world-size',str(len(gpus)),
        '--data-dir','artifacts/data_v2']
    if args.smoke_steps:
        command += ['--smoke-steps',str(args.smoke_steps)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false')
    metadata = dict(experiment_id=args.exp_name, git_revision=revision(), command=shlex.join(command),
        environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM']},
        started_utc=datetime.now(timezone.utc).isoformat(), idle_preflight=state, log=str(log))
    path = ROOT/'artifacts/launches'/(args.exp_name+'.json')
    dump_json(path, metadata)
    started=time.monotonic()
    with log.open('w') as f:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    metadata.update(exit_code=result.returncode, elapsed_seconds=time.monotonic()-started)
    dump_json(path, metadata)
    if result.returncode and (out/'run.json').exists():
        record=json.loads((out/'run.json').read_text())
        if record['status']=='running':
            record.update(status='failed', error=f'Distributed process exited {result.returncode}; see {log}',
                          launcher_elapsed_seconds=metadata['elapsed_seconds'])
            dump_json(out/'run.json',record)
    raise SystemExit(result.returncode)


def main(args):
    with claim_gpus([int(x) for x in args.gpus.split(',')]):
        launch_claimed(args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--exp-name',required=True)
    p.add_argument('--gpus',default='4,5,6,7')
    p.add_argument('--port',type=int,default=29671)
    p.add_argument('--smoke-steps',type=int,default=0)
    main(p.parse_args())
