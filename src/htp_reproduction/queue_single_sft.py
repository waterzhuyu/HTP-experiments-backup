"""One-idle-GPU SFT smoke then full training, independent of Porto's queue."""
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json, sha256


CONFIGS=['configs/sft_chengdu_smoke64_1gpu_seed42.json','configs/sft_chengdu_full_1gpu_seed42.json']


def smoke_ready(record):
    updates=record.get('new_token_sample_max_update',{})
    loss=record.get('train_result',{}).get('train_loss')
    norm=record.get('loss_normalization',{})
    return (record.get('status')=='completed' and record.get('global_step')==2
        and record.get('world_size')==1 and record.get('effective_batch')==64
        and bool(updates) and all(math.isfinite(v) and v>0 for v in updates.values())
        and loss is not None and math.isfinite(loss) and loss>0
        and norm.get('model_accepts_loss_kwargs') is True
        and norm.get('average_tokens_across_devices') is True)


def main():
    state=ROOT/'artifacts/queues/single_sft.json';state.parent.mkdir(parents=True,exist_ok=True)
    lock=(state.parent/'single_sft.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i,config_path in enumerate(CONFIGS):
        config=json.loads((ROOT/config_path).read_text());name=config['experiment_id']
        out=ROOT/'artifacts/sft'/name;run=out/'run.json'
        while True:
            if run.exists():
                record=json.loads(run.read_text())
                if record.get('status')!='completed':
                    dump_json(state,dict(status='existing_run_needs_review',output=str(out),run_status=record.get('status')))
                    return
                if i==0:
                    if not smoke_ready(record):
                        dump_json(state,dict(status='engineering_gate_failed',output=str(out)));return
                    required=['uv.lock','src/htp_reproduction/train_stage2.py','src/htp_reproduction/runtime.py',
                        'src/htp_reproduction/memory_check.py','third_party/htp/stage2_main.py','third_party/htp/config/ds_config.json']
                    if any(record.get('source_sha256',{}).get(p)!=sha256(ROOT/p) for p in required):
                        dump_json(state,dict(status='smoke_source_changed_requires_review',output=str(out)));return
                break
            if out.exists():
                dump_json(state,dict(status='existing_directory_needs_review',output=str(out)));return
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True)
            rows=[list(map(int,line.split(','))) for line in raw.splitlines()]
            idle=[r[0] for r in rows if r[1]<=100 and r[2]<=1]
            if not idle:
                dump_json(state,dict(status='waiting_for_one_idle_gpu',idle_gpus=[],target=name,checked_unix=time.time()))
                time.sleep(30);continue
            command=['uv','run','--frozen','python','-m','htp_reproduction.launch_downstream',
                '--stage','sft','--config',config_path,'--gpus',str(idle[0]),'--attempt','initial1gpu','--port',str(29683+i)]
            dump_json(state,dict(status='launching',target=name,gpu=idle[0],command=command,checked_unix=time.time()))
            result=subprocess.run(command,cwd=ROOT)
            if not out.exists():
                # The launcher creates immutable attempt files only after idle
                # preflight; preserve any unexpected partial attempt for review.
                attempt=ROOT/'artifacts/launches'/(name+'__initial1gpu.json')
                if attempt.exists():
                    dump_json(state,dict(status='partial_attempt_needs_review',attempt=str(attempt)));return
                dump_json(state,dict(status='preflight_retry',exit_code=result.returncode,checked_unix=time.time()))
                time.sleep(30)
    dump_json(state,dict(status='completed',scope='Single-GPU Chengdu smoke and fullSFT finished; generation still required.'))


if __name__=='__main__':main()
