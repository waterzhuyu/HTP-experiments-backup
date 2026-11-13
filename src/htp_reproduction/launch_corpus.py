"""One idle GPU for full official corpus extraction, with exact launch metadata."""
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
from .verify_stage1 import verify


def run(args):
    rev=revision()
    source=ROOT/'artifacts/runs'/args.city/f'htp_{args.city}_full_seed42'
    name=f'htp_{args.city}_full_corpus_seed42'
    output=ROOT/'artifacts/corpus'/name;log=ROOT/'artifacts/logs'/(name+'.log')
    launch=ROOT/'artifacts/launches'/(name+'.json')
    if output.exists() or log.exists() or launch.exists():raise FileExistsError('Corpus attempt already exists')
    training=json.loads((source/'run.json').read_text())
    if training['status']!='completed' or training['completed_epochs']!=100:
        raise ValueError('Full corpus requires completed100epoch RQ')
    check_path=source/'checkpoint_check.json'
    check=json.loads(check_path.read_text()) if check_path.exists() else verify(source)
    if check['status']!='passed' or check['checkpoint_sha256']!=training['checkpoint_sha256']:
        raise ValueError('Terminal RQ artifact verification did not pass')
    with claim_gpus([args.gpu]):
        raw=subprocess.check_output(['nvidia-smi',f'--id={args.gpu}',
            '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        memory,util=map(int,raw.strip().split(','))
        if memory>100 or util>1:raise RuntimeError('Corpus GPU is not idle')
        command=['uv','run','--frozen','python','-m','htp_reproduction.corpus','--tokenizer-run',str(source),
            '--output',str(output),'--experiment-id',name,'--device','cuda:0','--batch-size','512',
            '--smoke-rows','0','--seed','42']
        overrides=dict(CUDA_VISIBLE_DEVICES=str(args.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        record=dict(experiment_id=name,git_revision=rev,command=shlex.join(command),environment=overrides,
            started_utc=datetime.now(timezone.utc).isoformat(),idle_preflight=dict(memory_mib=memory,utilization=util),
            log=str(log),output=str(output),status='running')
        dump_json(launch,record);log.parent.mkdir(parents=True,exist_ok=True);started=time.monotonic()
        with log.open('x') as f:
            child=subprocess.run(command,cwd=ROOT,env=dict(os.environ,**overrides),stdout=f,stderr=subprocess.STDOUT)
        record.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,
                      elapsed_seconds=time.monotonic()-started)
        dump_json(launch,record)
        path=output/'run.json'
        if child.returncode:
            r=json.loads(path.read_text()) if path.exists() else dict(experiment_id=name,
                kind='official_corpus_preflight',git_revision=rev,city=args.city,output=str(output))
            r.update(status='failed',launcher_error=f'Corpus child exited {child.returncode}; see {log}')
            dump_json(path,r)
        raise SystemExit(child.returncode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--gpu',type=int,required=True);run(p.parse_args())
