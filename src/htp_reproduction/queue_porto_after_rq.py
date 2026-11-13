"""Porto full RQ -> corpus -> single-GPU SFT -> full TEST, without restarts."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from .common import ROOT, dump_json, revision, sha256
from .queue_single_sft import smoke_ready
from .queue_chengdu_downstream import main as downstream, validate_full_sft


SFT_SOURCES=['uv.lock','src/htp_reproduction/train_stage2.py','src/htp_reproduction/runtime.py',
    'src/htp_reproduction/memory_check.py','third_party/htp/stage2_main.py','third_party/htp/config/ds_config.json']
COUNTS=dict(train=513770,validation=24223,test=59778)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def validate_rq(r,launch):
    expected=dict(status='completed',city='porto',seed=42,world_size=4,smoke_steps=0,
        training_dataset_rows=513770,completed_epochs=100,optimizer_steps=25100,effective_batch=2048)
    if any(r.get(k)!=v for k,v in expected.items()) or launch.get('exit_code')!=0:
        raise ValueError('Porto full100epoch RQ budget or successful launcher missing')


def validate_corpus(r,checkpoint):
    if (r.get('status')!='completed' or r.get('kind')!='official_frozen_corpus'
        or r.get('city')!='porto' or r.get('smoke_rows')!=0 or r.get('seed')!=42
        or r.get('checkpoint_sha256')!=checkpoint):raise ValueError('Wrong full Porto corpus')
    if {k:r.get('splits',{}).get(k,{}).get('samples') for k in COUNTS}!=COUNTS:
        raise ValueError('Porto corpus population differs')


def validate_smoke(r):
    if (not smoke_ready(r) or r.get('launcher_exit_code')!=0 or r.get('city')!='porto'
        or r.get('seed')!=42 or r.get('smoke_steps')!=2 or r.get('train_rows')!=64
        or r.get('memory_padding',{}).get('length')!=876):
        raise ValueError('Porto maximum-context engineering check failed')
    if any(r.get('source_sha256',{}).get(p)!=sha256(ROOT/p) for p in SFT_SOURCES):
        raise ValueError('SFT source changed since successful smoke')


class Queue:
    def __init__(self,state):self.state=state

    def status(self,status,**fields):
        dump_json(self.state,dict(status=status,checked_unix=time.time(),**fields))

    def cpu(self,name,module,args,result_path,success='passed',output=None):
        """Immutable CPU checks or dataset slice; never overwrite a prior attempt."""
        meta=ROOT/'artifacts/launches'/(name+'.json');log=ROOT/'artifacts/logs'/(name+'.log')
        r=read(result_path)
        if r is not None:
            if r.get('status')!=success:raise ValueError(f'Existing CPU result needs review: {result_path}')
            if meta.exists() and read(meta).get('exit_code')!=0:
                raise ValueError(f'CPU launcher not known successful: {meta}')
            return r
        if meta.exists() or log.exists() or (output is not None and output.exists()):
            raise FileExistsError(f'Partial/unknown CPU attempt needs review: {name}')
        rev=revision();command=['uv','run','--frozen','python','-m','htp_reproduction.'+module,*map(str,args)]
        env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
            RAYON_NUM_THREADS='4',TOKENIZERS_PARALLELISM='true' if module=='verify_corpus_context' else 'false')
        launch=dict(git_revision=rev,command=command,environment=env,status='running',
            started_utc=datetime.now(timezone.utc).isoformat(),result=str(result_path),log=str(log))
        dump_json(meta,launch);log.parent.mkdir(parents=True,exist_ok=True)
        self.status('running_cpu_'+module,target=name,command=command);started=time.monotonic()
        with log.open('x') as f:
            child=subprocess.run(command,cwd=ROOT,env=dict(os.environ,**env),stdout=f,stderr=subprocess.STDOUT)
        launch.update(exit_code=child.returncode,status='completed' if child.returncode==0 else 'failed',
            elapsed_seconds=time.monotonic()-started);dump_json(meta,launch)
        r=read(result_path)
        if child.returncode or r is None or r.get('status')!=success:
            # Pre-run failures remain launch evidence, never a fabricated completed experiment.
            raise RuntimeError(f'CPU stage failed; preserve {meta} and {result_path}')
        return r

    def gpu(self,name,out,command_prefix,meta,log,corpus=False):
        while True:
            r=read(out/'run.json')
            if r is not None:
                launch=read(meta) or {}
                if r.get('status')!='completed' or launch.get('exit_code')!=0:
                    raise ValueError(f'Existing/unknown GPU run needs review: {out}')
                return r
            if out.exists() or meta.exists() or log.exists():
                raise FileExistsError(f'Partial GPU attempt needs review: {out}')
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True)
            rows=[list(map(int,line.split(','))) for line in raw.splitlines()]
            idle=[r[0] for r in rows if r[1]<=100 and r[2]<=1]
            if not idle:
                self.status('waiting_for_one_idle_gpu',target=name,idle_gpus=[]);time.sleep(30);continue
            command=[*command_prefix,'--gpu' if corpus else '--gpus',str(idle[0])]
            self.status('launching',target=name,gpu=idle[0],command=command)
            child=subprocess.run(command,cwd=ROOT)
            if not any(p.exists() for p in [out,meta,log]):
                self.status('preflight_retry',target=name,exit_code=child.returncode);time.sleep(30)
            # A recorded attempt can never be auto-repeated, even if the child failed.

    def run(self):
        rq=ROOT/'artifacts/runs/porto/htp_porto_full_seed42'
        rqlaunch=ROOT/'artifacts/launches/htp_porto_full_seed42.json'
        while True:
            r=read(rq/'run.json');launch=read(rqlaunch) or {}
            if r and r.get('status')=='failed':raise ValueError('RQ failed; preserve original run')
            if 'exit_code' in launch and launch['exit_code']!=0:raise ValueError('RQ launcher failed')
            if r and r.get('status')=='completed' and 'exit_code' in launch:
                validate_rq(r,launch);break
            self.status('waiting_for_full_rq',source=str(rq),observed_status=r.get('status') if r else None,
                completed_epochs=r.get('completed_epochs',0) if r else 0)
            time.sleep(30)
        check=self.cpu('htp_porto_full_rq_artifact_check','verify_stage1',['--run',rq],rq/'checkpoint_check.json')
        if check.get('checkpoint_sha256')!=r.get('checkpoint_sha256'):
            raise ValueError('RQ verification/checkpoint differs')
        name='htp_porto_full_corpus_seed42';corpus=ROOT/'artifacts/corpus'/name
        cr=self.gpu(name,corpus,['uv','run','--frozen','python','-m','htp_reproduction.launch_corpus','--city','porto'],
            ROOT/'artifacts/launches'/(name+'.json'),ROOT/'artifacts/logs'/(name+'.log'),corpus=True)
        validate_corpus(cr,r['checkpoint_sha256'])
        self.cpu('htp_porto_full_corpus_context_check','verify_corpus_context',
            ['--corpus',corpus,'--audit',ROOT/'artifacts/checks/htp_porto_full_train_context_audit',
             '--output',corpus/'context_check.json'],corpus/'context_check.json')
        name='htp_porto_corpus64_fullrq_cpu_seed42';subset=ROOT/'artifacts/corpus'/name
        sr=self.cpu(name,'subset_corpus',['--source',corpus,'--output',subset,'--experiment-id',name,'--rows','64'],
            subset/'run.json',success='completed',output=subset)
        if (sr.get('kind')!='official_frozen_corpus_subset' or sr.get('smoke_rows')!=64
            or sr.get('source_corpus_record_sha256')!=sha256(corpus/'run.json')):
            raise ValueError('Engineering subset source changed')
        for mode,port in [('smoke64',29693),('full',29694)]:
            config=f'configs/sft_porto_{mode}_1gpu_seed42.json';c=read(ROOT/config);name=c['experiment_id']
            out=ROOT/'artifacts/sft'/name
            result=self.gpu(name,out,['uv','run','--frozen','python','-m','htp_reproduction.launch_downstream',
                '--stage','sft','--config',config,'--attempt','initial1gpu','--port',str(port)],
                ROOT/'artifacts/launches'/(name+'__initial1gpu.json'),ROOT/'artifacts/logs'/(name+'__initial1gpu.log'))
            if mode=='smoke64':validate_smoke(result)
            else:validate_full_sft(result,'porto')
        self.status('running_downstream',child_state=str(ROOT/'artifacts/queues/porto_downstream.json'))
        downstream('porto')
        child=read(ROOT/'artifacts/queues/porto_downstream.json')
        if not child or child.get('status')!='completed':raise ValueError('Porto downstream requires review')
        self.status('completed',scope='Execution chain complete; inspect independent Table1/coverage gates. H1-H4 pending.')


def main():
    state=ROOT/'artifacts/queues/porto_after_rq.json';state.parent.mkdir(parents=True,exist_ok=True)
    lock=(state.parent/'porto_after_rq.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue=Queue(state)
    try:queue.run()
    except BaseException:
        queue.status('needs_review',error=traceback.format_exc());raise


if __name__=='__main__':main()
