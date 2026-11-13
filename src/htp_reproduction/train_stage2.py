"""Official SFT entry point with external path/recording and resume hooks."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time
import traceback

import torch
import torch.distributed as dist
from transformers import TrainerCallback, set_seed

from .common import ROOT, UPSTREAM, dump_json, load_upstream, revision, sha256
from .runtime import prepare_runtime, sft_batch_plan
from .memory_check import TrainingMaximumPadder


def run(args):
    rev=revision();started=time.monotonic()
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    if world!=args.expected_world_size:raise ValueError('Unexpected SFT world size')
    batch_plan=sft_batch_plan(world,args.microbatch)
    if args.memory_audit and not args.smoke_steps:raise ValueError('Fixed maximum padding is an engineering-smoke check only')
    if args.resume and not args.attempt_id:raise ValueError('Resume requires a new explicit attempt ID')
    if args.attempt_id and not args.attempt_id.replace('_','').replace('-','').isalnum():
        raise ValueError('Invalid attempt ID')
    source=Path(args.tokenizer_run).resolve();corpus=Path(args.corpus).resolve()
    cr=json.loads((corpus/'run.json').read_text())
    if cr['status']!='completed':raise ValueError('Corpus is not completed')
    if not args.smoke_steps and cr['smoke_rows']:
        raise ValueError('Full SFT cannot consume an engineering corpus')
    if Path(cr['source_run']).resolve()!=source:raise ValueError('Corpus/RQ source mismatch')
    if sha256(source/'rqvae/rqvae.pt')!=cr['checkpoint_sha256']:
        raise ValueError('Corpus checkpoint fingerprint differs')
    runtime=ROOT/'artifacts/runtime'/args.experiment_id
    out=ROOT/'artifacts/sft'/args.experiment_id
    ready=out/f"ready_{args.attempt_id or 'initial'}.json"
    record=dict(experiment_id=args.experiment_id,kind='official_full_sft',status='running',
        git_revision=rev,seed=args.seed,city=cr['city'],tokenizer_run=str(source),
        corpus=str(corpus),corpus_run=cr,base_model=str(Path(args.model).resolve()),
        world_size=world,smoke_steps=args.smoke_steps,microbatch=args.microbatch,
        effective_batch=batch_plan['effective_batch'],batch_plan=batch_plan,
        checkpoint_steps=args.checkpoint_steps,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        memory_audit=str(Path(args.memory_audit).resolve()) if args.memory_audit else None,memory_padding=None,
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        started_utc=datetime.now(timezone.utc).isoformat(),output=str(out))
    if rank==0:
        if ready.exists():raise FileExistsError('This launch attempt was already prepared')
        out.mkdir(parents=True,exist_ok=bool(args.resume))
        record['source_sha256']={str(p.relative_to(ROOT)):sha256(p) for p in
            [ROOT/'uv.lock',ROOT/'src/htp_reproduction/train_stage2.py',ROOT/'src/htp_reproduction/runtime.py',
             ROOT/'src/htp_reproduction/memory_check.py',
             UPSTREAM/'stage2_main.py',UPSTREAM/'config/ds_config.json']}
        if args.memory_audit:
            audit_path=Path(args.memory_audit)/'run.json';audit=json.loads(audit_path.read_text())
            if audit['status']!='completed' or audit['city']!=cr['city']:raise ValueError('Context audit not ready or wrong city')
            index=Path(cr['config']['data_dir'])/cr['city']/'train_index.npy'
            if sha256(index)!=audit['train_index_sha256']:raise ValueError('Context audit TRAIN split differs')
            record['memory_padding']=dict(length=int(audit['context_quantiles']['1']),audit_sha256=sha256(audit_path),
                method='Pad every engineering-smoke batch to fullTRAIN maximum; added attention_mask0/labels-100. No truncation or extra loss targets.')
        record['base_model_files_sha256']={p.name:sha256(p) for p in Path(args.model).iterdir()
            if p.is_file() and p.suffix in ['.json','.safetensors','.model']}
        record['corpus_parquet_sha256']={split:sha256(corpus/f'llm_{split}_traj.parquet')
                                        for split in ['train','validation','test']}
        for split,value in record['corpus_parquet_sha256'].items():
            if value!=cr['splits'][split]['parquet_sha256']:raise ValueError('Corpus artifact changed: '+split)
        if args.resume:
            old=json.loads((out/'run.json').read_text())
            for key in ['seed','tokenizer_run','corpus','base_model','world_size','smoke_steps','microbatch',
                        'source_sha256','base_model_files_sha256','corpus_parquet_sha256']:
                if old[key]!=record[key]:raise ValueError('Resume control changed: '+key)
            if old.get('memory_padding')!=record['memory_padding']:raise ValueError('Resume memory-padding controls changed')
            record['git_revision']=old['git_revision']
            record['resume_history']=old.get('resume_history',[])+[dict(revision=rev,checkpoint=args.resume)]
            resolved=json.loads((runtime/'ready.json').read_text())
        else:
            resolved=prepare_runtime(runtime,source,corpus,args.microbatch,args.smoke_steps,args.checkpoint_steps,world_size=world)
        record['runtime']=resolved
        record['upstream_sft_sha256']=sha256(UPSTREAM/'stage2_main.py')
        dump_json(out/'run.json',record)
        dump_json(ready,dict(git_revision=rev))
    else:
        deadline=time.monotonic()+180
        while not ready.exists():
            if time.monotonic()>deadline:raise TimeoutError('Main-rank SFT preparation failed')
            time.sleep(1)
        record=json.loads((out/'run.json').read_text());resolved=record['runtime']
    set_seed(args.seed)
    load_upstream()
    import stage2_main as upstream
    original_trainer=upstream.Trainer

    class Progress(TrainerCallback):
        def on_log(self,training_args,state,control,logs=None,**kwargs):
            if state.is_world_process_zero:
                record.update(global_step=state.global_step,max_steps=state.max_steps,epoch=state.epoch,
                              elapsed_seconds=time.monotonic()-started,last_log=logs)
                dump_json(out/'run.json',record)
                with (out/'steps.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=state.global_step,epoch=state.epoch,logs=logs))+'\n')

    class RecordedTrainer(original_trainer):
        def __init__(self,*a,**kw):
            kw['callbacks']=list(kw.get('callbacks') or [])+[Progress()]
            if record['memory_padding']:
                kw['data_collator']=TrainingMaximumPadder(kw['data_collator'],record['memory_padding']['length'])
            super().__init__(*a,**kw)
            if len(self.train_dataset)!=cr['splits']['train']['samples']:
                raise ValueError('SFT training dataset size changed')
            if self.args.world_size!=world:raise ValueError('HF actual world size mismatch')
            if self.args.per_device_train_batch_size*self.args.gradient_accumulation_steps*world!=64:
                raise ValueError('SFT effective batch must remain64')
            if self.args.gradient_accumulation_steps>1 and not self.model_accepts_loss_kwargs:
                raise ValueError('Accumulated SFT requires model num_items_in_batch loss normalization')
            if not self.args.average_tokens_across_devices:
                raise ValueError('SFT requires global supervised-token normalization')
            record['loss_normalization']=dict(model_accepts_loss_kwargs=self.model_accepts_loss_kwargs,
                average_tokens_across_devices=self.args.average_tokens_across_devices,
                rule='HF4.57.6 num_items_in_batch over accumulation group, cross-rank token sum; Trainer disables extra DeepSpeed GAS loss scaling.')
            record['trainable_parameters']=sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.token_initial={k:p.detach().flatten()[:8192].cpu().clone()
                for k,p in self.model.named_parameters() if 'trainable_tokens_delta' in k}
            if not self.token_initial:raise ValueError('No trainable new-token parameters found')
            record['train_rows']=len(self.train_dataset)
            record['resolved_training_arguments']=self.args.to_dict()
            if rank==0:dump_json(out/'run.json',record)

        def train(self,*a,**kw):
            if args.resume:kw['resume_from_checkpoint']=args.resume
            result=super().train(*a,**kw)
            record['train_result']=result.metrics
            record['global_step']=self.state.global_step
            record['epoch']=self.state.epoch
            params=dict(self.model.named_parameters())
            record['new_token_sample_max_update']={k:float((params[k].detach().flatten()[:len(v)].cpu()-v).abs().max())
                for k,v in self.token_initial.items()}
            record['new_token_sample_note']='First8192 scalar parameters per trainable token matrix; update diagnostic, not all-row coverage.'
            return result

    upstream.Trainer=RecordedTrainer
    original_cwd=Path.cwd()
    try:
        os.chdir(resolved['work'])
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK','0')))
        torch.cuda.reset_peak_memory_stats()
        upstream.main(upstream.ParserArguments(seed=args.seed,city=cr['city'],
            exp_name=resolved['exp_name'],model_name=record['base_model']))
        torch.cuda.synchronize()
        memory=torch.tensor([torch.cuda.max_memory_allocated()/2**20],device=torch.cuda.current_device())
        memories=[torch.zeros_like(memory) for _ in range(world)]
        if dist.is_initialized():dist.all_gather(memories,memory)
        else:memories=[memory]
        record['peak_memory_mib_per_rank']=[float(x.item()) for x in memories]
        adapter=Path(resolved['experiment_work_dir'])/resolved['stage2_config']['training_args']['output_dir']/'saved_lora_model'
        if rank==0:
            record['adapter']=str(adapter)
            record['adapter_sha256']=sha256(adapter/'adapter_model.safetensors')
            record['adapter_files_sha256']={p.name:sha256(p) for p in adapter.iterdir() if p.is_file()}
        record['status']='completed'
    except BaseException:
        record['status']='failed';record['error']=traceback.format_exc();raise
    finally:
        os.chdir(original_cwd)
        record['elapsed_seconds']=time.monotonic()-started
        record['gpu_hours']=record['elapsed_seconds']*world/3600
        if rank==0:dump_json(out/'run.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokenizer-run',required=True)
    p.add_argument('--corpus',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    p.add_argument('--microbatch',type=int,default=16);p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--checkpoint-steps',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--expected-world-size',type=int,default=4);p.add_argument('--resume')
    p.add_argument('--attempt-id')
    p.add_argument('--memory-audit')
    run(p.parse_args())
