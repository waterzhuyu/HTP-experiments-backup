"""E5 CPU preflight, real 1.7B engineering and complete two-epoch SFT.

This independent entry point reuses the pinned optimizer/loss implementation,
without changing E3 queues or relabelling E5 inputs as E3 artifacts.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle
from .stage2_sft_core import (CONFIG, adapter_state, answer_loss, build_model,
    make_optimizer, restore_checkpoint, save_checkpoint, train_update)
from .stage2_sft_data import full_epoch_update_indices
from .stage2_sft_run import index_digest, update_budget
from .stage2_text import TaskCollator
from .stage3_e5 import E5Rule
from .stage3_e5_model_source import load_terminal_e5
from .stage3_e5_sft_data import VerifiedE5TaskDataset, engineering_groups, require_train_cost
from .stage3_e5_task_corpus import SOURCES as TASK_SOURCES, pin_hashes
from .stage3_e5_task_source import E5TaskCorpus
from .verify_stage3_e5_task_corpus import SOURCES as TERMINAL_SOURCES

SOURCES=sorted(set(TASK_SOURCES+TERMINAL_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage3_e5_sft_run','stage3_e5_sft_data','stage2_sft_core','stage2_sft_data','stage2_sft_run',
    'verify_stage3_e5_cost','gpu_guard','stage2_gpu_check']]))
CONTRACT_KEYS=['city','variant','task','seed','rule_name','rule','model_provenance',
    'data_order','config','budget','source_task_run_sha256','terminal_verification_sha256',
    'cost_crosscheck','base_model','base_model_files_sha256','source_code_sha256']
BASE_MODEL=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B')


def check_engineering_record(eng,current):
    if (eng.get('kind')!='stage3_e5_sft_engineering' or eng.get('status')!='completed'
            or eng.get('mode')!='engineering' or eng.get('optimizer_steps')!=2
            or eng.get('physical_optimizer_updates')!=3 or eng.get('engineering_only') is not True
            or eng.get('checkpoint_replay',{}).get('passed') is not True
            or eng.get('full_training_completed') is not False):
        raise ValueError('Own completed real 1.7B E5 engineering/replay required')
    for key in CONTRACT_KEYS:
        if key not in current or eng.get(key)!=current[key]:
            raise ValueError('E5 engineering/full control differs: '+key)
    loss=eng.get('real_gpu_loss_equivalence',{})
    if (any(type(loss.get(k)) not in (int,float) or not math.isfinite(loss[k]) or loss[k]<0
            for k in ['dense','answer_only'])
            or not math.isclose(loss['dense'],loss['answer_only'],rel_tol=2e-4,abs_tol=2e-4)):
        raise ValueError('Finite matching real GPU losses required')
    updates=eng.get('new_parameter_max_updates',{})
    if (not updates or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in updates.values())
            or not any(v>0 for k,v in updates.items() if 'trainable_tokens_delta' in k)):
        raise ValueError('Engineering must prove finite added-token parameter updates')


def authenticate(args,record):
    digest=sha256(args.rules_config);rules=json.loads(args.rules_config.read_text())
    rule=None if args.rule=='road_only' else E5Rule(**rules['rules'][args.rule])
    model,source,rule,provenance=load_terminal_e5(ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42',
        args.tokenizer,expected_rule=rule,paired_protocol_path=args.paired_protocol)
    del model
    e=source['evidence'];e.check(args.rules_config,digest)
    if source['city']!=args.city:raise ValueError('E5 SFT city/source differs')
    corpus=E5TaskCorpus(args.corpus,source,task=args.task,expected_rule=rule,expected_model_provenance=provenance)
    manifest=corpus.record
    if manifest['rule_name']!=args.rule:raise ValueError('Explicit E5 task working point differs')
    dataset=VerifiedE5TaskDataset(corpus,'train',args.verification)
    tokenizer=AutoTokenizer.from_pretrained(corpus.path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocabulary=json.loads((corpus.path/'shared_vocabulary.json').read_text())
    if len(tokenizer)!=vocabulary['vocabulary_size']:raise ValueError('Saved E5 vocabulary differs')
    base=Path(manifest['tokenizer_base']).resolve()
    if base!=BASE_MODEL.resolve():raise ValueError('Fixed local Qwen3-1.7B backbone required')
    files={p.name:sha256(p) for p in base.iterdir() if p.is_file() and p.suffix in {'.json','.safetensors','.txt','.model'}}
    if not any(k.endswith('.safetensors') for k in files):raise ValueError('Complete local 1.7B weights missing')
    if args.task=='given_route':
        cost=args.cost_verification or ROOT/f'artifacts/checks/stage3_{args.city}_e5_full_train_rule_cost_seed42_attempt1_terminal_verification_attempt1.json'
        cost_check=require_train_cost(corpus,dataset,cost,rule_name=args.rule,rules_config=args.rules_config)
    else:
        if np.any(dataset.target_tokens!=2):raise ValueError('Destination answer must be one road plus EOS')
        cost_check=dict(applicable=False,reason='Destination answer exactly one road plus EOS',rows=len(dataset),target_tokens=2)
    record.update(rule=None if rule is None else asdict(rule),rule_name=args.rule,model_provenance=provenance,
        config=CONFIG.copy(),budget=update_budget(len(dataset)),data_order=dataset.order_evidence,
        cost_crosscheck=cost_check,source_task_run_sha256=sha256(corpus.path/'run.json'),
        source_task_git=manifest['git_revision'],terminal_verification_sha256=sha256(args.verification),
        base_model=str(base),base_model_files_sha256=files,full_train_rows=len(dataset),task_counts=manifest['counts'],
        vocabulary={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}},
        unused_splits='VAL/TEST provenance only; no loss, tuning or generation here',
        actual_budget_matched=False,formal_hypothesis_result=False,scientific_gate_verified=False)
    if args.mode=='full':
        if args.engineering_run is None:raise ValueError('Full E5 SFT requires its own completed engineering run')
        root=args.engineering_run.resolve();eng=e.record(root/'run.json');check_engineering_record(eng,record)
        adapter=Path(eng['adapter']).resolve()
        if adapter!=root/'adapter':raise ValueError('Engineering adapter outside its own run')
        pin_hashes(e,eng['adapter_sha256'],root=adapter)
        record['engineering_gate']=dict(path=str(root),run_sha256=sha256(root/'run.json'),passed=True,
            initialization='Fresh seed42 base/LoRA/added rows; engineering weights never warm-start full SFT')
    record['source_sha256']=e.hashes.copy()
    contract={k:record[k] for k in CONTRACT_KEYS}
    return corpus,dataset,tokenizer,vocabulary,base,contract


def preflight(args,record):
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,record)
    # Canonical indices of every physical shard boundary, plus canonical ends.
    inverse=np.empty(len(dataset),dtype=np.int64)
    inverse[dataset.canonical_to_physical]=np.arange(len(dataset))
    physical=[i for end in dataset.ends for i in [end-1,end] if i<len(dataset)]
    indices=sorted(set([0,len(dataset)-1]+[int(inverse[i]) for i in physical]))
    collator=TaskCollator(tokenizer.pad_token_id)
    for index in indices:
        row=dataset[index];batch=collator([row])
        if (batch['input_ids'].shape[1]!=len(row['input_ids'])
                or dataset.trip_id(index)!=int(corpus.source['ids']['train'][index])):
            raise ValueError('Canonical E5 row/physical shard boundary differs')
    samplers=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(dataset),epoch=epoch));order=[i for g in groups for i in g]
        if sorted(order)!=list(range(len(dataset))):raise ValueError('Complete E5 epoch permutation differs')
        samplers.append(dict(epoch=epoch+1,rows=len(order),updates=len(groups),tail=len(groups[-1]),
            index_sha256=index_digest(order),traj_id_order_sha256=index_digest(dataset.canonical_ids[order])))
    worst=engineering_groups(dataset)
    record.update(reader_shard_boundary_positions_checked=len(indices),complete_epoch_samplers=samplers,
        engineering_groups=[dict(samples=len(g),index_sha256=index_digest(g),
            traj_ids_sha256=index_digest(dataset.canonical_ids[g]),
            max_context=int((dataset.prefix_tokens+dataset.target_tokens)[g].max()),
            max_target=int(dataset.target_tokens[g].max())) for g in worst],
        compact_cached_arrow_bytes=sum(t.nbytes for t in dataset.cache.values()),gpu_hours=0,
        limitation='CPU source/ID/cost/reader/sampler check only; no 1.7B forward or optimizer. Full E5 RQ weights loaded only for authentication.')
    corpus.evidence.recheck()
    for name,digest in record['base_model_files_sha256'].items():
        if sha256(base/name)!=digest:raise ValueError('Base model changed during CPU preflight')
    for name,digest in record['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('E5 SFT implementation changed during preflight')
    record['status']='completed'


def engineering(model,optimizer,scheduler,dataset,collator,device,output,contract,record):
    groups=engineering_groups(dataset);rows=[[dataset[i] for i in g] for g in groups]
    record['engineering_selection']=dict(rule='64 longest full TRAIN contexts, then64 longest targets; stable canonical index ties',
        groups=[dict(samples=len(g),index_sha256=index_digest(g),traj_ids_sha256=index_digest(dataset.canonical_ids[g])) for g in groups],
        repeated_rows_between_groups=len(set(groups[0])&set(groups[1])),not_formal_subset=True)
    batch={k:v.to(device) for k,v in collator(rows[0][:2]).items()}
    count=int((batch['labels']!=-100).sum());model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        dense=float(model(**batch,use_cache=False).loss)
        sparse=float(answer_loss(model,batch,update_target_tokens=count))
    if not math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4):raise ValueError('Real GPU E5 dense/answer-only loss differs')
    del batch
    record['real_gpu_loss_equivalence']=dict(dense=dense,answer_only=sparse,absolute_difference=abs(dense-sparse),
        tolerance=dict(rtol=2e-4,atol=2e-4),evaluation_mode=True,
        all_gradient_equivalence='Tiny CPU Qwen tests only; not claimed for full1.7B GPU here')
    initial=adapter_state(model)
    first=train_update(model,optimizer,scheduler,rows[0],collator,device)
    checkpoint=output/'checkpoints/update_000001'
    save_checkpoint(checkpoint,model,optimizer,scheduler,contract=contract,progress=dict(global_step=1,mode='engineering'))
    second=train_update(model,optimizer,scheduler,rows[1],collator,device);expected=adapter_state(model)
    changed={k:float((expected[k]-initial[k]).abs().max()) for k in expected}
    if not any(v>0 for k,v in changed.items() if 'trainable_tokens_delta' in k):raise ValueError('E5 added tokens did not update')
    record['steps']=[first,second];record['new_parameter_max_updates']=changed
    return checkpoint,rows[1],second,expected


def fit_full(model,optimizer,scheduler,dataset,collator,device,output,contract,record):
    """Two entire epochs; public CLI has no reduced budget or CPU fitting mode."""
    step=0;record['epochs']=[]
    if record['budget']!=update_budget(len(dataset)):raise ValueError('Fixed complete two-epoch E5 budget required')
    for epoch in range(2):
        seen=np.zeros(len(dataset),dtype=bool);start=time.monotonic();loss_sum=0.;tokens=0;order=[]
        for indices in full_epoch_update_indices(len(dataset),epoch=epoch):
            if seen[indices].any():raise ValueError('Duplicate E5 TRAIN index')
            seen[indices]=True;order.extend(indices);before=time.monotonic()
            metrics=train_update(model,optimizer,scheduler,[dataset[i] for i in indices],collator,device,
                autocast_bf16=torch.device(device).type=='cuda')
            step+=1;loss_sum+=metrics['loss']*metrics['supervised_tokens'];tokens+=metrics['supervised_tokens']
            event=dict(global_step=step,epoch=epoch+1,epoch_samples=len(order),index_sha256=index_digest(indices),
                traj_ids_sha256=index_digest(dataset.canonical_ids[indices]),seconds=time.monotonic()-before,**metrics)
            with (output/'steps.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
            record.update(optimizer_steps=step,last_step=event)
            if step%10==0 or step==1:dump_json(output/'run.json',record);print(json.dumps(event),flush=True)
            if step%500==0:
                path=output/'checkpoints'/f'update_{step:06d}'
                meta=save_checkpoint(path,model,optimizer,scheduler,contract=contract,
                    progress=dict(global_step=step,epoch=epoch,epoch_samples=len(order),epoch_order_sha256=index_digest(order)))
                record['latest_checkpoint']=dict(path=str(path),state_sha256=meta['state_sha256'])
                dump_json(output/'run.json',record)
        if not seen.all() or len(order)!=len(dataset):raise ValueError('Incomplete unique E5 TRAIN epoch')
        path=output/'checkpoints'/f'epoch_{epoch+1:03d}'
        meta=save_checkpoint(path,model,optimizer,scheduler,contract=contract,
            progress=dict(global_step=step,epoch=epoch+1,epoch_samples=0,epoch_order_sha256=index_digest(order)))
        record['epochs'].append(dict(epoch=epoch+1,samples=len(order),unique_rows=int(seen.sum()),
            mean_target_token_loss=loss_sum/tokens,supervised_tokens=tokens,index_order_sha256=index_digest(order),
            traj_id_order_sha256=index_digest(dataset.canonical_ids[order]),seconds=time.monotonic()-start,
            checkpoint=str(path),checkpoint_sha256=meta['state_sha256']))
        record['completed_epochs']=epoch+1;dump_json(output/'run.json',record)
    if step!=record['budget']['total_updates']:raise ValueError('E5 full optimizer budget differs')
    record.update(full_training_completed=True,engineering_only=False,
        limitation='Complete E5 task SFT only; generated quality and matched inference budget remain separate.')


def execute(args,record):
    output=args.output;record['initial_idle']=idle(args.gpu)
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,record)
    dump_json(output/'run.json',record)
    record['launch_idle_recheck']=idle(args.gpu);device=torch.device('cuda:0')
    torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device);start=time.monotonic()
    record['_gpu_clock']=start;record['gpu_started_utc']=datetime.now(timezone.utc).isoformat()
    model,details=build_model(base,vocabulary,device);record['model']=details
    optimizer,scheduler=make_optimizer(model,record['budget']['total_updates']);collator=TaskCollator(tokenizer.pad_token_id)
    dump_json(output/'run.json',record)
    if args.mode=='engineering':
        checkpoint,rows,metrics,expected=engineering(model,optimizer,scheduler,dataset,collator,device,output,contract,record)
        del model,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()
        model,_=build_model(base,vocabulary,device);optimizer,scheduler=make_optimizer(model,record['budget']['total_updates'])
        restored=restore_checkpoint(checkpoint,model,optimizer,scheduler,contract=contract)
        if restored!=dict(global_step=1,mode='engineering'):raise ValueError('Wrong engineering replay position')
        replay=train_update(model,optimizer,scheduler,rows,collator,device);actual=adapter_state(model)
        if set(actual)!=set(expected) or any(not torch.allclose(actual[k],expected[k],rtol=2e-4,atol=2e-6) for k in expected):
            raise ValueError('E5 GPU checkpoint replay changed adapter/token parameters')
        if not math.isclose(replay['loss'],metrics['loss'],rel_tol=2e-4,abs_tol=2e-4):raise ValueError('E5 replay loss differs')
        record['checkpoint_replay']=dict(passed=True,metrics=replay,
            max_parameter_difference=max(float((actual[k]-expected[k]).abs().max()) for k in expected),
            checked_adapter_tensors=len(expected),rtol=2e-4,atol=2e-6,optimizer_scheduler_rng_restored=True)
        record.update(optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,full_training_completed=False,
            limitation='Two real longest-length groups and replay only; not formal training or quality evidence')
        del rows,actual,expected
    else:fit_full(model,optimizer,scheduler,dataset,collator,device,output,contract,record)
    final=output/'adapter';model.save_pretrained(final,safe_serialization=True,save_embedding_layers=False)
    tokenizer.save_pretrained(final);dump_json(final/'shared_vocabulary.json',vocabulary)
    record['adapter_sha256']={str(p.relative_to(final)):sha256(p) for p in final.rglob('*') if p.is_file()}
    corpus.evidence.recheck()
    for name,digest in record['base_model_files_sha256'].items():
        if sha256(base/name)!=digest:raise ValueError('Base model changed during E5 SFT')
    for name,digest in record['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('E5 SFT pinned source changed')
    torch.cuda.synchronize(device)
    record.update(gpu_seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,adapter=str(final),status='completed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--mode',choices=['preflight','engineering','full'],required=True)
    p.add_argument('--corpus',type=Path,required=True);p.add_argument('--verification',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--cost-verification',type=Path);p.add_argument('--engineering-run',type=Path)
    p.add_argument('--gpu',type=int);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.mode=='preflight' and (args.gpu is not None or os.environ.get('CUDA_VISIBLE_DEVICES')!=''):
        p.error('CPU preflight requires explicit empty CUDA visibility')
    if args.mode!='preflight' and (args.gpu is None or args.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu)):
        p.error('Exactly the claimed physical GPU must be visible')
    if args.task=='destination' and args.cost_verification is not None:p.error('Native target cost check applies only to given-route')
    args.output=args.output.resolve();args.corpus=args.corpus.resolve();args.verification=args.verification.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('Large SFT artifacts remain in authoritative remote artifacts')
    git=revision();args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    torch.set_num_threads(1 if args.mode=='preflight' else 2)
    kinds=dict(preflight='stage3_e5_sft_cpu_preflight',engineering='stage3_e5_sft_engineering',full='stage3_e5_full_sft')
    record=dict(experiment_id=args.output.name,kind=kinds[args.mode],status='running',mode=args.mode,
        city=args.city,variant='E5',task=args.task,seed=42,gpu=args.gpu,rule_name=args.rule,
        tokenizer_run=str(args.tokenizer.resolve()),paired_protocol=str(args.paired_protocol.resolve()),
        rules_config=str(args.rules_config.resolve()),git_revision=git,
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},started_utc=datetime.now(timezone.utc).isoformat(),
        corpus=str(args.corpus),verification=str(args.verification),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        full_resume_cli='Not implemented; engineering checkpoint replay does not permit automatic full-run restart')
    dump_json(args.output/'run.json',record)
    try:
        if args.mode=='preflight':preflight(args,record)
        else:
            with claim_gpus([args.gpu]):execute(args,record)
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        if '_gpu_clock' in record:record['gpu_seconds']=time.monotonic()-record.pop('_gpu_clock')
        record.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
            gpu_hours=record.get('gpu_seconds',0.)/3600)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':main()
