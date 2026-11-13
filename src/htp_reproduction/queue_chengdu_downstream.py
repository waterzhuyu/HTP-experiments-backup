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


SFT=ROOT/'artifacts/sft/htp_chengdu_full_sft_1gpu_seed42'
MERGE=ROOT/'artifacts/merged/htp_chengdu_full_merge_1gpu_seed42'
GEN=ROOT/'artifacts/generated/htp_chengdu_full_generation_1gpu_seed42'
DECODE=ROOT/'artifacts/decoded/htp_chengdu_full_decode_1gpu_seed42'
EVAL=ROOT/'artifacts/evaluated/htp_chengdu_full_evaluation_1gpu_seed42'
GEN_CONFIG='configs/generate_chengdu_full_1gpu_seed42.json'


def validate_full_sft(r):
    """A completed smoke or early/truncated fit must never feed formal TEST."""
    if r.get('status')!='completed' or r.get('launcher_exit_code')!=0:
        raise ValueError('SFT child/launcher has not completed successfully')
    if r.get('kind')!='official_full_sft' or r.get('city')!='chengdu':
        raise ValueError('Wrong source task/city')
    if r.get('smoke_steps')!=0 or r.get('seed')!=42 or r.get('world_size')!=1:
        raise ValueError('Requires the planned full single-GPU seed42 SFT')
    if r.get('train_rows')!=516534 or r.get('effective_batch')!=64:
        raise ValueError('Full TRAIN count or batch budget changed')
    a=r.get('resolved_training_arguments',{})
    if a.get('num_train_epochs')!=2 or a.get('max_steps')!=-1:
        raise ValueError('Full two-epoch budget was overridden')
    if r.get('global_step')!=2*math.ceil(516534/64) or not math.isclose(r.get('epoch',0),2,abs_tol=1e-6):
        raise ValueError('Full two-epoch SFT has not executed every update')
    if r.get('corpus_run',{}).get('smoke_rows')!=0:
        raise ValueError('Source corpus is an engineering subset')
    loss=r.get('train_result',{}).get('train_loss')
    if loss is None or not math.isfinite(loss) or loss<=0:
        raise ValueError('Training loss must be finite and positive')


def steps():
    def cpu(module,out,source_flag,source,extra=()):
        return dict(module=module,out=out,command=['uv','run','--frozen','python','-m',
            'htp_reproduction.'+module,source_flag,str(source),'--output',str(out),
            '--experiment-id',out.name,*extra])
    return [cpu('merge',MERGE,'--sft-run',SFT),
        dict(module='generate',out=GEN,command=None),
        cpu('decode',DECODE,'--generation-run',GEN,('--device','cpu','--batch-size','64')),
        cpu('evaluate',EVAL,'--decode-run',DECODE)]


def main():
    state=ROOT/'artifacts/queues/chengdu_downstream.json';state.parent.mkdir(parents=True,exist_ok=True)
    lock=(state.parent/'chengdu_downstream.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        path=SFT/'run.json'
        r=json.loads(path.read_text()) if path.exists() else None
        if r and r.get('status')=='failed':
            dump_json(state,dict(status='sft_failed_needs_review',source=str(SFT)));return
        if r and r.get('status')=='completed' and 'launcher_exit_code' in r:
            try:validate_full_sft(r)
            except ValueError as exc:
                dump_json(state,dict(status='sft_budget_gate_failed',error=str(exc)));return
            break
        dump_json(state,dict(status='waiting_for_full_sft',source=str(SFT),
            observed_run_status=r.get('status') if r else 'not_started',checked_unix=time.time()))
        time.sleep(30)
    for step in steps():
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
                    '--stage','generate','--config',GEN_CONFIG,'--gpus',str(idle[0]),
                    '--attempt','initial1gpu','--port','29685']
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
    dump_json(state,dict(status='completed',evaluation=str(EVAL),
        scope='Chengdu downstream executions finished; inspect coverage and paper gates. Porto and H1-H4 still required.'))


if __name__=='__main__':main()
