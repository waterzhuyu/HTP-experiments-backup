"""Reviewed Porto OOM retry: preserve failed outputs, wait for one idle GPU.

This is one explicitly reviewed retry, not an unlimited failure/restart loop.
The previous RQ/corpus/smoke are reused; full SFT and downstream get new IDs.
"""
import fcntl
import os
from pathlib import Path
import traceback

from .common import ROOT, sha256
from .queue_porto_after_rq import Queue, read, validate_corpus, validate_rq, validate_smoke
from .queue_chengdu_downstream import validate_full_sft


OLD_ID = 'htp_porto_full_sft_1gpu_seed42'
RETRY_ID = OLD_ID + '_retry1'
ATTEMPT = 'resource_retry1'
SFT_CONFIG = 'configs/sft_porto_full_1gpu_seed42_retry1.json'
GEN_CONFIG = 'configs/generate_porto_full_1gpu_seed42_retry1.json'


def paths():
    return {key: ROOT/'artifacts'/folder/f'htp_porto_full_{label}_1gpu_seed42_retry1'
        for key,folder,label in [('sft','sft','sft'),('merge','merged','merge'),
            ('generate','generated','generation'),('decode','decoded','decode'),('evaluate','evaluated','evaluation')]}


def reject_live_old_work(proc_root=Path('/proc')):
    """Inspect actual argv/cwd, never infer exit from a stale status or lock."""
    for proc in proc_root.iterdir():
        if not proc.name.isdigit(): continue
        try:
            argv=(proc/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            if OLD_ID not in argv and 'htp_reproduction.queue_porto_after_rq' not in argv:
                continue
            cwd=str((proc/'cwd').resolve())
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            # This launcher never changes UID. Unrelated other-user system
            # processes do not need their cwd inspected; unknown own work does.
            if proc.stat().st_uid != os.getuid():
                continue
            raise RuntimeError('Cannot inspect process; retry needs review') from exc
        if cwd==str(ROOT) or cwd.startswith(str(ROOT)+'/'):
            if OLD_ID in argv or 'htp_reproduction.queue_porto_after_rq' in argv:
                raise RuntimeError(f'Prior Porto work still live: PID{proc.name}')


def validate_reviewed_failure(old, launch, audit, retry_config):
    if old.get('experiment_id')!=OLD_ID or old.get('status')!='failed' or old.get('city')!='porto':
        raise ValueError('Only the reviewed failed Porto full SFT can be retried')
    if launch.get('exit_code')!=1 or launch.get('status')!='failed' or old.get('launcher_exit_code')!=1:
        raise ValueError('Prior launcher must be confirmed terminal')
    if 'torch.OutOfMemoryError' not in old.get('error','') or 'Process 169662' not in old.get('error',''):
        raise ValueError('Failure differs from reviewed external-allocation OOM')
    if audit.get('kind')!='failure_evidence_audit' or audit.get('status')!='passed':
        raise ValueError('Verified failure evidence is required')
    expected=dict(launch['config'],experiment_id=RETRY_ID)
    if retry_config!=expected:
        raise ValueError('Retry may change experiment ID only; full budget and sources fixed')
    required=dict(microbatch=2,smoke_steps=0,checkpoint_steps=500,seed=42)
    if any(retry_config.get(k)!=v for k,v in required.items()):
        raise ValueError('Reviewed full single-seed SFT controls changed')
    if audit.get('checkpoint_directories')!=[] or audit.get('adapter_files')!=[]:
        raise ValueError('A checkpoint exists: this from-base retry needs separate review')


def preflight():
    old=read(ROOT/'artifacts/sft'/OLD_ID/'run.json')
    launch=read(ROOT/'artifacts/launches'/(OLD_ID+'__initial1gpu.json'))
    audit=read(ROOT/'artifacts/sft'/OLD_ID/'artifact_check.json')
    config=read(ROOT/SFT_CONFIG)
    if any(x is None for x in [old,launch,audit,config]):raise ValueError('Missing retry prerequisites')
    validate_reviewed_failure(old,launch,audit,config)
    required_files={str(ROOT/'artifacts/sft'/OLD_ID/'run.json'),str(ROOT/'artifacts/sft'/OLD_ID/'steps.jsonl'),
        str(ROOT/'artifacts/launches'/(OLD_ID+'__initial1gpu.json')),str(ROOT/'artifacts/logs'/(OLD_ID+'__initial1gpu.log'))}
    if set(audit.get('sha256',{}))!=required_files:raise ValueError('Failure evidence file set differs')
    for file,digest in audit['sha256'].items():
        if sha256(file)!=digest:raise ValueError('Original failed evidence changed')
    for file,digest in old['source_sha256'].items():
        if sha256(ROOT/file)!=digest:raise ValueError('Frozen SFT implementation changed')
    work=Path(old['runtime']['experiment_work_dir'])
    if list(work.rglob('checkpoint-*')) or list(work.rglob('adapter_model.safetensors')):
        raise ValueError('Original recovery artifacts now exist; do not discard them')
    reject_live_old_work()
    rq=ROOT/'artifacts/runs/porto/htp_porto_full_seed42'
    run=read(rq/'run.json');validate_rq(run,read(ROOT/'artifacts/launches/htp_porto_full_seed42.json'))
    if sha256(rq/'rqvae/rqvae.pt')!=run['checkpoint_sha256']:raise ValueError('RQ changed')
    corpus=ROOT/'artifacts/corpus/htp_porto_full_corpus_seed42'
    cr=read(corpus/'run.json');validate_corpus(cr,run['checkpoint_sha256'])
    context=read(corpus/'context_check.json')
    if not context or context.get('status')!='passed' or context.get('samples')!=513770:
        raise ValueError('Complete TRAIN context check required')
    validate_smoke(read(ROOT/'artifacts/sft/htp_porto_sft_smoke64_1gpu_seed42/run.json'))
    # Keep generation fixed as well, with independent source/output identities.
    original=read(ROOT/'configs/generate_porto_full_1gpu_seed42.json')
    revised=read(ROOT/GEN_CONFIG)
    expected=dict(original,experiment_id=paths()['generate'].name,
        model_run=str(paths()['merge'].relative_to(ROOT)),output=str(paths()['generate'].relative_to(ROOT)))
    if revised!=expected:raise ValueError('Retry generation controls changed')


def gpu_stage(queue,key,config,port):
    out=paths()[key]
    result=queue.gpu(out.name,out,['uv','run','--frozen','python','-m','htp_reproduction.launch_downstream',
        '--stage','sft' if key=='sft' else 'generate','--config',config,'--attempt',ATTEMPT,'--port',str(port)],
        ROOT/'artifacts/launches'/(out.name+'__'+ATTEMPT+'.json'),
        ROOT/'artifacts/logs'/(out.name+'__'+ATTEMPT+'.log'))
    return result


def run(queue):
    preflight()
    sft=gpu_stage(queue,'sft',SFT_CONFIG,29696)
    validate_full_sft(sft,'porto')
    p=paths()
    queue.cpu(p['merge'].name,'merge',['--sft-run',p['sft'],'--output',p['merge'],
        '--experiment-id',p['merge'].name],p['merge']/'run.json',success='completed',output=p['merge'])
    generated=gpu_stage(queue,'generate',GEN_CONFIG,29697)
    if generated.get('launcher_exit_code')!=0:raise ValueError('Generation launcher did not succeed')
    for key,module,source_flag,source,extra in [
        ('decode','decode','--generation-run',p['generate'],['--device','cpu','--batch-size','64']),
        ('evaluate','evaluate','--decode-run',p['decode'],[])]:
        out=p[key]
        queue.cpu(out.name,module,[source_flag,source,'--output',out,'--experiment-id',out.name,*extra],
            out/'run.json',success='completed',output=out)
    queue.status('completed',evaluation=str(p['evaluate']),
        scope='Retry execution chain ended; inspect fullTEST coverage and Table1 gates. FormalH1-H4 still separate.')


def main():
    state=ROOT/'artifacts/queues/porto_sft_retry1.json';state.parent.mkdir(parents=True,exist_ok=True)
    lock=(state.parent/'porto_sft_retry1.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue=Queue(state)
    try:run(queue)
    except BaseException:
        queue.status('needs_review',error=traceback.format_exc());raise


if __name__=='__main__':main()
