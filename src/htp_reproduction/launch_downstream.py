"""Idle-card guarded SFT/generation launcher with immutable attempt logs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .cuda_link import prepare_cuda_link


ALLOWED = {
    'sft': {'tokenizer_run','corpus','experiment_id','model','microbatch','smoke_steps',
            'checkpoint_steps','seed','resume','attempt_id','memory_audit'},
    'generate': {'model_run','output','experiment_id','batch_size','limit','seed','resume'},
}
MODULES = {'sft':'train_stage2', 'generate':'generate'}


def build_command(stage, config, gpus, port):
    unknown=set(config)-ALLOWED[stage]
    if unknown:raise ValueError('Unknown configuration keys: '+str(sorted(unknown)))
    if not re.fullmatch(r'[A-Za-z0-9_-]+',config.get('experiment_id','')):
        raise ValueError('Invalid experiment ID')
    world=len(gpus)
    allowed=(1,2,4) if stage=='sft' else (4,)
    if world not in allowed or len(set(gpus))!=world:
        raise ValueError('SFT requires1/2/4 distinct GPUs; current generation protocol requires4')
    required={'experiment_id','tokenizer_run','corpus'} if stage=='sft' else {'experiment_id','model_run','output'}
    if not required<=set(config):raise ValueError('Missing required configuration keys')
    if world==1:
        # torchrun supplies RANK/WORLD_SIZE/MASTER variables even for one GPU,
        # allowing Trainer's DeepSpeed initialization without an MPI fallback.
        command=['uv','run','--frozen','torchrun','--nnodes','1','--nproc_per_node','1',
            '--master_addr','127.0.0.1','--master_port',str(port),'-m','htp_reproduction.'+MODULES[stage]]
    else:
        command=['uv','run','--frozen','accelerate','launch','--multi_gpu','--num_processes',str(world),
            '--num_machines','1','--mixed_precision','bf16','--main_process_port',str(port),
            '--num_cpu_threads_per_process','4','-m','htp_reproduction.'+MODULES[stage]]
    for key,value in config.items():
        flag='--'+key.replace('_','-')
        if isinstance(value,bool):
            if stage!='generate' or key!='resume':raise ValueError('Unexpected boolean argument: '+key)
            if value:command.append(flag)
        elif value is not None:command.extend([flag,str(value)])
    return command+['--expected-world-size',str(world)]


def launch_claimed(args):
    rev=revision();config_path=Path(args.config).resolve();config=json.loads(config_path.read_text())
    gpus=[int(x) for x in args.gpus.split(',')]
    command=build_command(args.stage,config,gpus,args.port)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.attempt):raise ValueError('Invalid launch attempt')
    out=ROOT/'artifacts/sft'/config['experiment_id'] if args.stage=='sft' else Path(config['output']).resolve()
    if out.exists() and not config.get('resume'):raise FileExistsError(out)
    attempt=config['experiment_id']+'__'+args.attempt
    meta_path=ROOT/'artifacts/launches'/(attempt+'.json')
    log=ROOT/'artifacts/logs'/(attempt+'.log')
    if meta_path.exists() or log.exists():raise FileExistsError('Launch attempt already exists: '+attempt)
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    state={int(parts[0]):tuple(map(int,parts[1:])) for line in raw.splitlines() if (parts:=line.split(','))}
    if any(g not in state or state[g][0]>100 or state[g][1]>1 for g in gpus):
        raise RuntimeError('Requested GPUs not idle: '+str({g:state.get(g) for g in gpus}))
    overrides=dict(CUDA_VISIBLE_DEVICES=args.gpus,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
                   MAX_JOBS='2',TORCH_EXTENSIONS_DIR=str(ROOT/'artifacts/torch_extensions'))
    cuda_link=None
    if args.stage=='sft':
        compiler_env,cuda_link=prepare_cuda_link();overrides.update(compiler_env)
    metadata=dict(experiment_id=config['experiment_id'],stage=args.stage,attempt=args.attempt,
        git_revision=rev,command=shlex.join(command),environment=overrides,config=config,
        config_path=str(config_path),config_sha256=sha256(config_path),idle_preflight=state,
        started_utc=datetime.now(timezone.utc).isoformat(),log=str(log),output=str(out),status='running',
        cuda_link_compatibility=cuda_link)
    dump_json(meta_path,metadata);log.parent.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with log.open('x') as f:
        result=subprocess.run(command,cwd=ROOT,env=dict(os.environ,**overrides),stdout=f,stderr=subprocess.STDOUT)
    elapsed=time.monotonic()-started
    metadata.update(exit_code=result.returncode,elapsed_seconds=elapsed,
                    status='completed' if result.returncode==0 else 'failed')
    dump_json(meta_path,metadata)
    path=out/'run.json'
    record=json.loads(path.read_text()) if path.exists() else dict(experiment_id=config['experiment_id'],
        kind='official_'+args.stage+'_preflight',git_revision=rev,output=str(out),status='failed',
        scope='Child exited before creating its run record; no successful training/generation is claimed.')
    record['launcher_attempts']=record.get('launcher_attempts',[])+[str(meta_path)]
    record['launcher_exit_code']=result.returncode
    if result.returncode:
        record.update(status='failed',launcher_error=f'Distributed child exited {result.returncode}; see {log}',
                      launcher_elapsed_seconds=elapsed)
    elif record.get('status')!='completed':
        record.update(status='failed',launcher_error='Child exited zero without a completed run record')
    dump_json(path,record)
    raise SystemExit(result.returncode if result.returncode else (0 if record['status']=='completed' else 1))


def run(args):
    with claim_gpus([int(x) for x in args.gpus.split(',')]):
        launch_claimed(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=list(MODULES),required=True)
    p.add_argument('--config',required=True);p.add_argument('--gpus',required=True)
    p.add_argument('--attempt',required=True);p.add_argument('--port',type=int,default=29681)
    run(p.parse_args())
