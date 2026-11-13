"""New task SFT, separate from cancelled reproduction; full seed42 or GPU check."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from .common import ROOT,dump_json,revision,sha256
from .gpu_guard import claim_gpus
from .h1_sources import verified_rq_source
from .stage2_gpu_check import idle
from .stage2_sft_core import CONFIG,adapter_state,answer_loss,build_model,make_optimizer,restore_checkpoint,save_checkpoint,train_update
from .stage2_sft_data import VerifiedTaskDataset,full_epoch_update_indices
from .stage2_task_source import TaskCorpus
from .stage2_text import TaskCollator


SOURCES=['src/htp_reproduction/'+name+'.py' for name in ['stage2_sft_run','stage2_sft_core','stage2_sft_data',
    'stage2_task_source','stage2_task_corpus','stage2_text','stage2_encoded_source','stage2_destination_labels',
    'stage2_destination','stage2_codec','stage2_segments','h1_sources','h1_probes','stage2_matching','common',
    'gpu_guard','stage2_gpu_check']]+['uv.lock']


def update_budget(samples):
    if type(samples) is not int or samples<1:raise ValueError('Positive full TRAIN population required')
    per_epoch=math.ceil(samples/64)
    return dict(samples=samples,epochs=2,updates_per_epoch=per_epoch,total_updates=2*per_epoch,
        final_update_samples=samples%64 or 64,full_samples_over_training=2*samples)


def index_digest(indices):return hashlib.sha256(np.asarray(indices,dtype=np.int64).tobytes()).hexdigest()


def check_engineering_record(eng,current):
    if (eng.get('kind')!='stage2_task_sft_engineering' or eng.get('status')!='completed'
            or eng.get('optimizer_steps')!=2 or eng.get('physical_optimizer_updates')!=3
            or eng.get('checkpoint_replay',{}).get('passed') is not True
            or not eng.get('real_gpu_loss_equivalence') or eng.get('full_training_completed') is not False):
        raise ValueError('Completed real 1.7B engineering and checkpoint replay required')
    for key in ['city','variant','task','seed','config','budget','source_task_run_sha256',
            'terminal_verification_sha256','base_model','base_model_files_sha256','source_code_sha256']:
        if eng.get(key)!=current.get(key):raise ValueError('Engineering/full SFT control differs: '+key)
    if not any(value>0 for key,value in eng.get('new_parameter_max_updates',{}).items() if 'trainable_tokens_delta' in key):
        raise ValueError('Engineering did not verify added-token updates')


def engineering_groups(dataset):
    """Two real worst-length groups, explicitly engineering and never a pilot."""
    prefix=[];target=[]
    for shard in dataset.shards:
        table=pq.read_table(shard['path'],columns=['prefix_tokens','target_tokens'])
        prefix.extend(table['prefix_tokens'].to_pylist());target.extend(table['target_tokens'].to_pylist())
    prefix=np.asarray(prefix,dtype=np.int64);target=np.asarray(target,dtype=np.int64)
    if len(prefix)!=len(dataset) or len(dataset)<64:raise ValueError('Complete real task lengths required')
    ids=np.arange(len(dataset));context=prefix+target
    return [np.lexsort((ids,-context))[:64].tolist(),np.lexsort((ids,-target))[:64].tolist()]


def authenticate(args,r):
    manifest=json.loads((args.corpus/'run.json').read_text())
    source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42')
    corpus=TaskCorpus(args.corpus,source,variant=args.variant,task=args.task)
    if manifest['city']!=args.city:raise ValueError('Task corpus city differs')
    dataset=VerifiedTaskDataset(corpus,'train',args.verification)
    tokenizer=AutoTokenizer.from_pretrained(corpus.path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocabulary=json.loads((corpus.path/'shared_vocabulary.json').read_text())
    if len(tokenizer)!=vocabulary['vocabulary_size']:raise ValueError('Saved shared vocabulary size differs')
    base=Path(manifest['tokenizer_base']).resolve()
    files={p.name:sha256(p) for p in base.iterdir() if p.is_file() and p.suffix in ['.json','.safetensors','.txt','.model']}
    if not any(k.endswith('.safetensors') for k in files):raise ValueError('Fixed local model weights missing')
    r.update(config=CONFIG.copy(),budget=update_budget(len(dataset)),source_task_run_sha256=sha256(corpus.path/'run.json'),
        source_task_git=manifest['git_revision'],terminal_verification_sha256=sha256(args.verification),
        base_model=str(base),base_model_files_sha256=files,source_sha256=corpus.evidence.hashes.copy(),
        full_train_rows=len(dataset),task_counts=manifest['counts'],vocabulary={k:v for k,v in vocabulary.items() if k not in ['added_tokens','added_ids']},
        unused_splits='VAL/TEST authenticated as immutable data provenance only; no loss, tuning or generation here',
        actual_budget_matched=False,formal_hypothesis_result=False)
    if args.mode=='full':
        if args.engineering_run is None:raise ValueError('Full SFT requires its own completed engineering run')
        eng=corpus.evidence.record(args.engineering_run/'run.json');check_engineering_record(eng,r)
        for name,digest in eng['adapter_sha256'].items():corpus.evidence.check(Path(eng['adapter'])/name,digest)
        r['engineering_gate']=dict(path=str(args.engineering_run.resolve()),run_sha256=sha256(args.engineering_run/'run.json'),
            passed=True,initialization='Fresh seed42 base/adapter initialization; never warm-start engineering weights')
    contract={k:r[k] for k in ['city','variant','task','config','budget','source_task_run_sha256',
        'terminal_verification_sha256','base_model','base_model_files_sha256','source_code_sha256']}
    return corpus,dataset,tokenizer,vocabulary,base,contract


def engineering(model,optimizer,scheduler,dataset,collator,device,output,contract,r):
    groups=engineering_groups(dataset);rows=[[dataset[i] for i in indices] for indices in groups]
    r['engineering_selection']=dict(rule='64 longest real complete contexts, then 64 longest real targets; stable index ties',
        groups=[dict(samples=len(g),index_sha256=index_digest(g)) for g in groups],
        repeated_rows_between_groups=len(set(groups[0])&set(groups[1])),not_formal_subset=True)
    batch={k:v.to(device) for k,v in collator(rows[0][:2]).items()};count=int((batch['labels']!=-100).sum())
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        dense=float(model(**batch,use_cache=False).loss)
        sparse=float(answer_loss(model,batch,update_target_tokens=count))
    if not math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4):raise ValueError('Real GPU dense/answer-only loss differs')
    del batch
    r['real_gpu_loss_equivalence']=dict(dense=dense,answer_only=sparse,absolute_difference=abs(dense-sparse),
        tolerance=dict(rtol=2e-4,atol=2e-4),evaluation_mode=True,all_gradient_equivalence='CPU tiny-Qwen tests, not claimed for real GPU here')
    initial=adapter_state(model)
    first=train_update(model,optimizer,scheduler,rows[0],collator,device)
    checkpoint=output/'checkpoints/update_000001'
    save_checkpoint(checkpoint,model,optimizer,scheduler,contract=contract,progress=dict(global_step=1,mode='engineering'))
    second=train_update(model,optimizer,scheduler,rows[1],collator,device);expected=adapter_state(model)
    changed={k:float((expected[k]-initial[k]).abs().max()) for k in expected};del initial
    if not any(value>0 for key,value in changed.items() if 'trainable_tokens_delta' in key):raise ValueError('Added token parameters did not update')
    r['steps']=[first,second];r['new_parameter_max_updates']=changed
    # The caller releases the first GPU model/optimizer before making the replay copy.
    return checkpoint,rows[1],second,expected


def preflight(args,r):
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,r)
    indices=sorted(set([0,len(dataset)-1]+[i for end in dataset.ends for i in [end-1,end] if i<len(dataset)]))
    collator=TaskCollator(tokenizer.pad_token_id)
    for index in indices:
        row=dataset[index];batch=collator([row]);assert batch['input_ids'].shape[1]==len(row['input_ids'])
        if dataset.trip_id(index)!=int(corpus.source['ids']['train'][index]):
            raise ValueError('Canonical given-route sample index differs')
    samplers=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(dataset),epoch=epoch));order=[i for group in groups for i in group]
        if sorted(order)!=list(range(len(dataset))):raise ValueError('Full epoch permutation differs')
        samplers.append(dict(epoch=epoch+1,rows=len(order),updates=len(groups),tail=len(groups[-1]),index_sha256=index_digest(order)))
    worst=engineering_groups(dataset)
    r.update(reader_shard_boundary_positions_checked=len(indices),complete_epoch_samplers=samplers,
        engineering_groups=[dict(samples=len(g),index_sha256=index_digest(g),
            max_context=max(len(dataset[i]['input_ids']) for i in g),
            max_target=max(sum(v!=-100 for v in dataset[i]['labels']) for i in g)) for g in worst],
        compact_cached_arrow_bytes=sum(t.nbytes for t in dataset.cache.values()),gpu_hours=0,
        limitation='CPU authentication and reader/collator/sampler checks only; no 1.7B model loaded, GPU check, SFT or quality result.')
    corpus.evidence.recheck()
    for name,digest in r['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('SFT implementation changed during CPU preflight')
    r['status']='completed'


def execute(args,r):
    output=args.output.resolve();r['initial_idle']=idle(args.gpu)
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,r)
    dump_json(output/'run.json',r)
    # All CPU source authentication happened before CUDA initialization.
    r['launch_idle_recheck']=idle(args.gpu);device=torch.device('cuda:0')
    torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device);gpu_start=time.monotonic()
    r['_gpu_clock']=gpu_start;r['gpu_started_utc']=datetime.now(timezone.utc).isoformat()
    model,details=build_model(base,vocabulary,device);r['model']=details
    optimizer,scheduler=make_optimizer(model,r['budget']['total_updates']);collator=TaskCollator(tokenizer.pad_token_id)
    dump_json(output/'run.json',r)
    if args.mode=='engineering':
        checkpoint,rows,expected_metrics,expected=engineering(model,optimizer,scheduler,dataset,collator,device,
            output,contract,r)
        del model,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()
        model,_=build_model(base,vocabulary,device);optimizer,scheduler=make_optimizer(model,r['budget']['total_updates'])
        restored=restore_checkpoint(checkpoint,model,optimizer,scheduler,contract=contract)
        if restored!=dict(global_step=1,mode='engineering'):raise ValueError('Wrong replay position')
        replay=train_update(model,optimizer,scheduler,rows,collator,device);actual=adapter_state(model)
        differences={k:float((actual[k]-expected[k]).abs().max()) for k in expected}
        if any(not torch.allclose(actual[k],expected[k],rtol=2e-4,atol=2e-6) for k in expected):raise ValueError('Real GPU checkpoint replay changed adapter/token update')
        if not math.isclose(replay['loss'],expected_metrics['loss'],rel_tol=2e-4,abs_tol=2e-4):raise ValueError('Real GPU replay loss differs')
        r['checkpoint_replay']=dict(passed=True,metrics=replay,max_parameter_difference=max(differences.values()),
            checked_adapter_tensors=len(expected),rtol=2e-4,atol=2e-6,optimizer_scheduler_rng_restored=True)
        r.update(optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,
            full_training_completed=False,limitation='Two real longest-length groups plus update2 checkpoint replay; no formal full-data SFT or quality result.')
        del actual,expected,rows
    else:
        step=0;r['epochs']=[]
        for epoch in range(2):
            seen=np.zeros(len(dataset),dtype=bool);epoch_start=time.monotonic();epoch_loss=0.;epoch_targets=0;order=[];seen_count=0
            for indices in full_epoch_update_indices(len(dataset),epoch=epoch):
                if seen[indices].any():raise ValueError('Duplicate TRAIN index within epoch')
                seen[indices]=True;order.extend(indices);seen_count+=len(indices);before=time.monotonic()
                metrics=train_update(model,optimizer,scheduler,[dataset[i] for i in indices],collator,device)
                step+=1;epoch_loss+=metrics['loss']*metrics['supervised_tokens'];epoch_targets+=metrics['supervised_tokens']
                event=dict(global_step=step,epoch=epoch+1,epoch_samples=seen_count,index_sha256=index_digest(indices),
                    seconds=time.monotonic()-before,**metrics)
                with (output/'steps.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                r.update(optimizer_steps=step,last_step=event,gpu_seconds=time.monotonic()-gpu_start)
                if step%10==0 or step==1:dump_json(output/'run.json',r);print(json.dumps(event),flush=True)
                if step%500==0:
                    p=output/'checkpoints'/f'update_{step:06d}'
                    meta=save_checkpoint(p,model,optimizer,scheduler,contract=contract,
                        progress=dict(global_step=step,epoch=epoch,epoch_samples=seen_count,epoch_order_sha256=index_digest(order)))
                    r['latest_checkpoint']=dict(path=str(p),state_sha256=meta['state_sha256']);dump_json(output/'run.json',r)
            if not seen.all() or len(order)!=len(dataset):raise ValueError('Incomplete unique full TRAIN epoch')
            p=output/'checkpoints'/f'epoch_{epoch+1:03d}'
            meta=save_checkpoint(p,model,optimizer,scheduler,contract=contract,
                progress=dict(global_step=step,epoch=epoch+1,epoch_samples=0,epoch_order_sha256=index_digest(order)))
            r['epochs'].append(dict(epoch=epoch+1,samples=len(order),unique_rows=int(seen.sum()),
                mean_target_token_loss=epoch_loss/epoch_targets,supervised_tokens=epoch_targets,
                index_order_sha256=index_digest(order),seconds=time.monotonic()-epoch_start,checkpoint=str(p),checkpoint_sha256=meta['state_sha256']))
            r['completed_epochs']=epoch+1;dump_json(output/'run.json',r)
        if step!=r['budget']['total_updates']:raise ValueError('Full optimizer budget differs')
        r.update(full_training_completed=True,engineering_only=False,
            limitation='Complete task SFT only. Full TEST generation, GPS decode, destination metrics and matched inference budget remain separate.')
    final=output/'adapter';model.save_pretrained(final,safe_serialization=True,save_embedding_layers=False)
    tokenizer.save_pretrained(final);dump_json(final/'shared_vocabulary.json',vocabulary)
    r['adapter_sha256']={str(p.relative_to(final)):sha256(p) for p in final.rglob('*') if p.is_file()}
    corpus.evidence.recheck()
    for name,digest in r['base_model_files_sha256'].items():
        if sha256(base/name)!=digest:raise ValueError('Base model changed during SFT')
    for name,digest in r['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Pinned SFT implementation changed')
    torch.cuda.synchronize(device);r.update(gpu_seconds=time.monotonic()-gpu_start,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
        adapter=str(final),status='completed')


def main():
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--variant',choices=['E3-a','E3-b','E3-c'],required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--mode',choices=['preflight','engineering','full'],required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--verification',type=Path,required=True);p.add_argument('--gpu',type=int);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--engineering-run',type=Path)
    args=p.parse_args();git=revision()
    if args.mode!='preflight' and (args.gpu is None or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu)):
        raise ValueError('Exactly the claimed physical GPU must be visible')
    if args.mode=='preflight' and (args.gpu is not None or os.environ.get('CUDA_VISIBLE_DEVICES')!=''):
        raise ValueError('CPU preflight must have no visible GPU')
    args.output=args.output.resolve();args.corpus=args.corpus.resolve();args.verification=args.verification.resolve()
    args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    kinds=dict(preflight='stage2_sft_cpu_preflight',engineering='stage2_task_sft_engineering',full='stage2_full_task_sft')
    r=dict(experiment_id=args.output.name,kind=kinds[args.mode],
        status='running',mode=args.mode,city=args.city,variant=args.variant,task=args.task,seed=42,gpu=args.gpu,
        git_revision=git,source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},started_utc=datetime.now(timezone.utc).isoformat(),
        corpus=str(args.corpus),verification=str(args.verification),
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_sft_run',*sys.argv[1:]],
        full_resume_cli='Not implemented; save/replay verified in engineering, no automatic full-run restart')
    dump_json(args.output/'run.json',r)
    try:
        if args.mode=='preflight':preflight(args,r)
        else:
            with claim_gpus([args.gpu]):execute(args,r)
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        if '_gpu_clock' in r:r['gpu_seconds']=time.monotonic()-r.pop('_gpu_clock')
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=r.get('gpu_seconds',0.)/3600)
        dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
