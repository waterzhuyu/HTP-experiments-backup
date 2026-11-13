"""Use idle cards for ready stage0 prerequisites, then full Porto RQ."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json


def main():
    state_path=ROOT/'artifacts/queues/porto_full.json'
    state_path.parent.mkdir(parents=True,exist_ok=True)
    lock=(state_path.parent/'porto_full.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=ROOT/'artifacts/runs/porto/htp_porto_full_seed42'
    while True:
        if out.exists():
            dump_json(state_path,dict(status='existing_run',output=str(out)))
            return
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True)
        rows=[list(map(int,line.split(','))) for line in raw.splitlines()]
        idle=[r[0] for r in rows if r[1]<=100 and r[2]<=1]
        if len(idle)<4:
            dump_json(state_path,dict(status='waiting_for_four_idle_gpus',idle_gpus=idle,
                checked_unix=time.time(),target='htp_porto_full_seed42'))
            time.sleep(30)
            continue
        chosen=','.join(map(str,idle[:4]))
        # If Chengdu finishes before other users free four cards, extract its
        # full GPU corpus before immediately occupying the same cards for Porto.
        # SFT smoke is only two updates, and catches hardware integration early.
        chengdu=ROOT/'artifacts/runs/chengdu/htp_chengdu_full_seed42/run.json'
        corpus=ROOT/'artifacts/corpus/htp_chengdu_full_corpus_seed42'
        smoke=ROOT/'artifacts/sft/htp_chengdu_sft_smoke64_seed42'
        training=json.loads(chengdu.read_text()) if chengdu.exists() else {}
        if training.get('status')=='completed' and not corpus.exists():
            command=['uv','run','--frozen','python','-m','htp_reproduction.launch_corpus',
                     '--city','chengdu','--gpu',str(idle[0])]
            dump_json(state_path,dict(status='prioritized_chengdu_full_corpus',command=command,checked_unix=time.time()))
            child=subprocess.run(command,cwd=ROOT)
            if not corpus.exists():time.sleep(30)
            continue
        if not smoke.exists():
            command=['uv','run','--frozen','python','-m','htp_reproduction.launch_downstream',
                '--stage','sft','--config','configs/sft_chengdu_smoke64_seed42.json',
                '--gpus',chosen,'--attempt','initial','--port','29681']
            dump_json(state_path,dict(status='prioritized_sft_two_update_smoke',command=command,checked_unix=time.time()))
            child=subprocess.run(command,cwd=ROOT)
            if not smoke.exists():time.sleep(30)
            continue
        command=['uv','run','--frozen','python','-m','htp_reproduction.launch_stage1',
            '--city','porto','--exp-name','htp_porto_full_seed42','--gpus',chosen,'--port','29672']
        dump_json(state_path,dict(status='launching',gpus=chosen,command=command,checked_unix=time.time()))
        result=subprocess.run(command,cwd=ROOT)
        if out.exists():
            dump_json(state_path,dict(status='finished' if result.returncode==0 else 'run_failed',
                gpus=chosen,command=command,exit_code=result.returncode,output=str(out)))
            return
        # Idle state can change or a report commit can be briefly in progress.
        # No experiment directory means the preflight rejected before training.
        dump_json(state_path,dict(status='preflight_retry',exit_code=result.returncode,checked_unix=time.time()))
        time.sleep(30)


if __name__=='__main__':
    main()
