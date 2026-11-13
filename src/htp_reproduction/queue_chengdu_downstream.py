"""After full SFT: CPU merge, one-idle-GPU full TEST generation, CPU metrics."""
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json, revision


TRAIN_ROWS={'chengdu':516534,'porto':513770}


def layout(city):
    if city not in TRAIN_ROWS:raise ValueError('Unsupported city')
    return {kind:ROOT/'artifacts'/folder/f'htp_{city}_full_{label}_1gpu_seed42'
        for kind,folder,label in [('sft','sft','sft'),('merge','merged','merge'),
            ('generate','generated','generation'),('decode','decoded','decode'),
            ('evaluate','evaluated','evaluation')]}


def validate_full_sft(r,city='chengdu'):
    """A completed smoke or early/truncated fit must never feed formal TEST."""
    if r.get('status')!='completed' or r.get('launcher_exit_code')!=0:
        raise ValueError('SFT child/launcher has not completed successfully')
    if city not in TRAIN_ROWS or r.get('kind')!='official_full_sft' or r.get('city')!=city:
        raise ValueError('Wrong source task/city')
    if r.get('smoke_steps')!=0 or r.get('seed')!=42 or r.get('world_size')!=1:
        raise ValueError('Requires the planned full single-GPU seed42 SFT')
    if r.get('train_rows')!=TRAIN_ROWS[city] or r.get('effective_batch')!=64:
        raise ValueError('Full TRAIN count or batch budget changed')
    a=r.get('resolved_training_arguments',{})
    if a.get('num_train_epochs')!=2 or a.get('max_steps')!=-1:
        raise ValueError('Full two-epoch budget was overridden')
    if r.get('global_step')!=2*math.ceil(TRAIN_ROWS[city]/64) or not math.isclose(r.get('epoch',0),2,abs_tol=1e-6):
        raise ValueError('Full two-epoch SFT has not executed every update')
    if r.get('corpus_run',{}).get('smoke_rows')!=0:
        raise ValueError('Source corpus is an engineering subset')
    loss=r.get('train_result',{}).get('train_loss')
    if loss is None or not math.isfinite(loss) or loss<=0:
        raise ValueError('Training loss must be finite and positive')


def steps(city='chengdu'):
    paths=layout(city)
    def cpu(module,out,source_flag,source,extra=()):
        return dict(module=module,out=out,command=['uv','run','--frozen','python','-m',
            'htp_reproduction.'+module,source_flag,str(source),'--output',str(out),
            '--experiment-id',out.name,*extra])
    return [cpu('merge',paths['merge'],'--sft-run',paths['sft']),
        dict(module='generate',out=paths['generate'],command=None),
        cpu('decode',paths['decode'],'--generation-run',paths['generate'],('--device','cpu','--batch-size','64')),
        cpu('evaluate',paths['evaluate'],'--decode-run',paths['decode'])]


def main(city='chengdu'):
    paths=layout(city);sft=paths['sft'];gen_config=f'configs/generate_{city}_full_1gpu_seed42.json'
    state=ROOT/f'artifacts/queues/{city}_downstream.json';state.parent.mkdir(parents=True,exist_ok=True)
    lock=(state.parent/f'{city}_downstream.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        path=sft/'run.json'
        r=json.loads(path.read_text()) if path.exists() else None
        if r and r.get('status')=='failed':
            dump_json(state,dict(status='sft_failed_needs_review',source=str(sft)));return
        if r and r.get('status')=='completed' and 'launcher_exit_code' in r:
            try:validate_full_sft(r,city)
            except ValueError as exc:
                dump_json(state,dict(status='sft_budget_gate_failed',error=str(exc)));return
            break
        dump_json(state,dict(status='waiting_for_full_sft',source=str(sft),
            observed_run_status=r.get('status') if r else 'not_started',checked_unix=time.time()))
        time.sleep(30)
    for step in steps(city):
        out=step['out'];run=out/'run.json';module=step['module']
        while True:
            if run.exists():
                r=json.loads(run.read_text())
                if r.get('status')!='completed':
                    dump_json(state,dict(status='existing_run_needs_review',output=str(out),run_status=r.get('status')));return
                if module=='generate' and r.get('launcher_exit_code')!=0:
                    dump_json(state,dict(status='generation_launcher_needs_review',output=str(out)));return
                break
            if out.exists():
                dump_json(state,dict(status='existing_directory_needs_review',output=str(out)));return
            if module=='generate':
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'],text=True)
                rows=[list(map(int,line.split(','))) for line in raw.splitlines()]
                idle=[r[0] for r in rows if r[1]<=100 and r[2]<=1]
                if not idle:
                    dump_json(state,dict(status='waiting_for_one_idle_gpu',target=out.name,checked_unix=time.time()))
                    time.sleep(30);continue
                command=['uv','run','--frozen','python','-m','htp_reproduction.launch_downstream',
                    '--stage','generate','--config',gen_config,'--gpus',str(idle[0]),
                    '--attempt','initial1gpu','--port',str(29685 if city=='chengdu' else 29695)]
                dump_json(state,dict(status='launching_generation',target=out.name,gpu=idle[0],command=command))
                result=subprocess.run(command,cwd=ROOT)
                if not out.exists():
                    attempt=ROOT/'artifacts/launches'/(out.name+'__initial1gpu.json')
                    if attempt.exists():
                        dump_json(state,dict(status='partial_attempt_needs_review',attempt=str(attempt)));return
                    dump_json(state,dict(status='generation_preflight_retry',exit_code=result.returncode,checked_unix=time.time()))
                    time.sleep(30)
                continue
            command=step['command'];log=ROOT/'artifacts/logs'/(out.name+'.log')
            meta=ROOT/'artifacts/launches'/(out.name+'.json')
            if log.exists() or meta.exists():
                dump_json(state,dict(status='existing_launch_needs_review',log=str(log)));return
            rev=revision();log.parent.mkdir(parents=True,exist_ok=True)
            overrides=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            launch=dict(experiment_id=out.name,git_revision=rev,command=command,
                environment=overrides,output=str(out),log=str(log),status='running',
                started_utc=datetime.now(timezone.utc).isoformat())
            dump_json(meta,launch);dump_json(state,dict(status='running_cpu_'+module,target=out.name,command=command))
            started=time.monotonic()
            with log.open('x') as f:
                result=subprocess.run(command,cwd=ROOT,env=dict(os.environ,**overrides),stdout=f,stderr=subprocess.STDOUT)
            launch.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,
                elapsed_seconds=time.monotonic()-started);dump_json(meta,launch)
            if not run.exists() or result.returncode:
                # Preserve even failures before the child can create run.json.
                r=json.loads(run.read_text()) if run.exists() else dict(experiment_id=out.name,
                    kind='official_'+module+'_preflight',git_revision=rev,output=str(out),gpu_hours=0,
                    scope='Child failed before its successful run record; no result claimed.')
                r.update(status='failed',launcher_exit_code=result.returncode,launcher_error='See '+str(log))
                dump_json(run,r)
        dump_json(state,dict(status='stage_completed',stage=module,output=str(out),checked_unix=time.time()))
    dump_json(state,dict(status='completed',evaluation=str(paths['evaluate']),
        scope=f'{city} downstream executions finished; inspect coverage and paper gates. Other city and H1-H4 still require separate evidence.'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--city',choices=list(TRAIN_ROWS),default='chengdu')
    main(p.parse_args().city)
