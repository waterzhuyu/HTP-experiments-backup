"""Full E5 VAL inference from its own passed complete-SFT terminal."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import set_seed

from .common import ROOT,dump_json,revision,sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle
from .stage2_inference_core import (BATCH_SIZE,DESTINATION_SCHEMA,GENERATION_SCHEMA,InferencePopulation,
    destination_batch,generate_batch,generation_config,model_batch,write_prediction_shard)
from .stage2_sft_run import index_digest
from .stage3_e5_sft_source import E5SftSource
from .stage3_e5_inference_source import VERIFY_SOURCES,common_generation_cap,require_gate

SOURCES=sorted(set(VERIFY_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_inference_inputs','stage2_inference_core','stage2_inference_run','stage3_e5_inference_source',
    'stage3_e5_inference_run']]))
DESTINATION_POLICY='One next-token distribution; rank all static roads, stable lower road-ID ties; retain full-vocabulary diagnostics'


def infer_population(model,population,tokenizer,*,capacity,context_capacity,road_ids,device,output,record):
    """Real model loop; CPU is for synthetic tests only, CLI always claims a GPU."""
    device=torch.device(device);output=Path(output);is_generation=population.task=='given_route'
    if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen eval inference required')
    if len(set(road_ids))!=len(road_ids):raise ValueError('Actual complete road IDs must be one-to-one')
    config=generation_config(model,tokenizer,capacity) if is_generation else None
    if not is_generation and capacity!=1:raise ValueError('Destination reserves exactly one output position')
    if config:record['generation_config']=config.to_dict()
    else:record['classification_policy']=DESTINATION_POLICY
    record['inherited_base_generation_config']=model.generation_config.to_dict()
    schema=GENERATION_SCHEMA if config else DESTINATION_SCHEMA
    folder=output/'predictions';folder.mkdir(exist_ok=False);record['shards']=[]
    pending=[];completed=0;model_seconds=0.;prefix_tokens=0;generated=0;eos_count=0;cap_count=0
    def save_pending():
        nonlocal pending
        path=folder/f'chunk_{len(record["shards"]):06d}.parquet';write_prediction_shard(path,pending,schema)
        record['shards'].append(dict(path=str(path),rows=len(pending),sha256=sha256(path)));pending=[]
    def synchronize():
        if device.type=='cuda':torch.cuda.synchronize(device)
    set_seed(42)
    for number,rows in enumerate(population.batches()):
        batch=model_batch(rows,tokenizer,context_capacity=context_capacity,reserved_output_tokens=capacity,device=device)
        synchronize();started=time.monotonic()
        with torch.autocast(device.type,dtype=torch.bfloat16):
            predictions=generate_batch(model,batch,config) if config else destination_batch(model,batch,road_ids)
        synchronize();seconds=time.monotonic()-started;model_seconds+=seconds
        prefix_tokens+=sum(batch['prefix_lengths']);batch_generated=0
        for i,row in enumerate(rows):
            result={k:row[k] for k in ['traj_id','prefix_tokens','match_status']}
            if config:
                pred=predictions[i];tokens=pred['generated_token_ids']
                answer=tokenizer.decode(tokens[:-1] if pred['stopped_on_eos'] else tokens,
                    skip_special_tokens=False,clean_up_tokenization_spaces=False)
                result.update(**pred,answer_text=answer,given_route=row['given_route'])
                batch_generated+=pred['generated_tokens'];eos_count+=int(pred['stopped_on_eos']);cap_count+=int(pred['hit_generation_cap'])
            else:result.update({k:v[i] for k,v in predictions.items()})
            pending.append(result)
            if len(pending)==1024:save_pending()
        completed+=len(rows);generated+=batch_generated
        event=dict(batch=number+1,samples=len(rows),completed_samples=completed,ids_sha256=index_digest(batch['traj_ids']),
            prefix_tokens=sum(batch['prefix_lengths']),padded_input_slots=int(batch['input_ids'].numel()),
            generated_tokens=batch_generated if config else None,inference_seconds=seconds)
        with (output/'batches.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        if number%20==0:
            record.update(completed_samples=completed,inference_seconds=model_seconds);dump_json(output/'run.json',record)
            print(json.dumps(event),flush=True)
    if pending:save_pending()
    actual=np.concatenate([pq.read_table(s['path'],columns=['traj_id'])['traj_id'].to_numpy() for s in record['shards']])
    if completed!=len(population) or not np.array_equal(actual,population.ids):raise ValueError('Incomplete/reordered E5 predictions')
    record.update(completed_samples=completed,full_unique_coverage=True,inference_seconds=model_seconds,
        mean_inference_seconds_per_trip=model_seconds/completed,mean_prefix_tokens=prefix_tokens/completed,
        generated_tokens=generated if config else None,mean_generated_tokens=generated/completed if config else None,
        eos_stopped_samples=eos_count if config else None,generation_cap_samples=cap_count if config else None,
        output_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p!=output/'run.json'})


def execute(args,r):
    r['initial_idle']=idle(args.gpu)
    source=E5SftSource(args.sft_run,city=args.city,task=args.task,tokenizer_run=args.tokenizer,
        rule_name=args.rule,rules_config=args.rules_config,paired_protocol=args.paired_protocol)
    require_gate(source,args.verification);s=source.record;e=source.evidence
    population=InferencePopulation(source.corpus,args.split);tokenizer=source.tokenizer
    cap,derivation=common_generation_cap(e,args.rules_config) if args.task=='given_route' else (1,None)
    r.update(city=s['city'],variant='E5',task=s['task'],rule_name=s['rule_name'],rule=s['rule'],model_provenance=s['model_provenance'],
        requested_unique_samples=len(population),source_sft_run_sha256=sha256(source.path/'run.json'),source_sft_git_revision=s['git_revision'],
        source_corpus=str(source.corpus.path),source_task_run_sha256=sha256(source.corpus.path/'run.json'),
        terminal_verification_sha256=sha256(args.verification),max_new_tokens=cap,cap_derivation=derivation,
        context_capacity=source.corpus.record['context_capacity'],batch_size=BATCH_SIZE,full_unique_coverage=False,
        inference_order='Canonical frozen trip ID ascending; batch16 with final incomplete batch retained',
        answer_access='Only prefix IDs/mask/positions enter model; no stored answer/labels/GPS',
        actual_budget_matched=False,formal_hypothesis_result=False,source_sha256=e.hashes.copy())
    dump_json(args.output/'run.json',r);before=time.monotonic();model=source.load_cpu_model()
    r['cpu_model_load_seconds']=time.monotonic()-before;r['model_loading']='BF16 base + exact FP32 LoRA/TrainableTokens; frozen eval, no merge'
    r['launch_idle_recheck']=idle(args.gpu);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device);r['_gpu_clock']=time.monotonic();model=model.to(device)
    roads=tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(source.source['cfg']['num_roads'])])
    infer_population(model,population,tokenizer,capacity=cap,context_capacity=r['context_capacity'],road_ids=roads,
        device=device,output=args.output,record=r)
    e.recheck()
    for name,digest in r['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('E5 inference source changed')
    torch.cuda.synchronize(device)
    r.update(status='completed',source_sha256=e.hashes.copy(),peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
        limitation='Actual full VAL predictions only; same cap is not fair inference budget. No formal E5 conclusion; no retry/repair/drop of invalid or capped outputs. Independent scoring follows.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sft-run',type=Path,required=True);p.add_argument('--verification',type=Path,required=True)
    p.add_argument('--city',choices=['chengdu','porto'],required=True);p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--split',choices=['validation'],required=True,help='Formal TEST dispatch awaits paired scientific budget/criteria')
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):p.error('Exactly one claimed physical GPU must be visible')
    args.output=args.output.resolve();args.sft_run=args.sft_run.resolve();args.verification=args.verification.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('Raw E5 artifacts stay on authoritative remote workspace')
    git=revision();start=time.monotonic();torch.set_num_threads(2);args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage3_e5_full_task_inference',status='running',seed=42,split=args.split,
        city=args.city,variant='E5',task=args.task,rule_name=args.rule,
        gpu=args.gpu,git_revision=git,sft_run=str(args.sft_run),verification=str(args.verification),
        tokenizer_run=str(args.tokenizer.resolve()),paired_protocol=str(args.paired_protocol.resolve()),rules_config=str(args.rules_config.resolve()),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],test_dispatch_allowed=False,
        resume='Not implemented; keep all failed/partial output and use independent reviewed attempts')
    dump_json(args.output/'run.json',r)
    try:
        with claim_gpus([args.gpu]):execute(args,r)
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        if '_gpu_clock' in r:r['gpu_seconds']=time.monotonic()-r.pop('_gpu_clock')
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=r.get('gpu_seconds',0.)/3600)
        dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
