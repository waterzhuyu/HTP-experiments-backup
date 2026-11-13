"""Complete VAL/TEST generation or destination predictions from verified SFT."""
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
from .h1_sources import CITY_COUNTS
from .stage2_gpu_check import idle
from .stage2_inference_core import (BATCH_SIZE,DESTINATION_SCHEMA,GENERATION_SCHEMA,InferencePopulation,
    destination_batch,generate_batch,generation_capacity,generation_config,model_batch,write_prediction_shard)
from .stage2_sft_run import index_digest
from .stage2_sft_source import SftSource
from .verify_stage2_sft import SOURCES as VERIFY_SOURCES


SOURCES=[*VERIFY_SOURCES,'src/htp_reproduction/stage2_inference_inputs.py',
    'src/htp_reproduction/stage2_inference_core.py','src/htp_reproduction/stage2_inference_run.py']


def validate_inference_gate(verification,record,run_path,run_sha):
    expected=dict(kind='stage2_sft_terminal_verification',status='passed',sft_run=str(Path(run_path).resolve()),
        source_experiment_id=record['experiment_id'],source_git_revision=record['git_revision'],
        source_run_sha256=run_sha,city=record['city'],variant=record['variant'],task=record['task'])
    if (any(verification.get(k)!=v for k,v in expected.items())
            or verification.get('synthetic_probe',{}).get('finite_logits') is not True
            or verification.get('training_audit',{}).get('final_adapter_equals_epoch2') is not True):
        raise ValueError('Passed full SFT terminal/load verification of this exact source required')


def require_inference_gate(source,path):
    evidence=source.evidence;baseline=evidence.hashes.copy();v=evidence.record(path)
    validate_inference_gate(v,source.record,source.path,sha256(source.path/'run.json'))
    if any(v['verified_artifact_sha256'].get(k)!=h for k,h in baseline.items()):
        raise ValueError('Terminal-verified SFT fingerprints differ')
    for name,digest in v['source_code_sha256'].items():evidence.check(ROOT/name,digest)
    for name,digest in v['verified_artifact_sha256'].items():evidence.check(name,digest)
    return v


def full_train_generation_cap(evidence):
    maxima=[];records=[]
    for city in ['chengdu','porto']:
        path=ROOT/'artifacts/stage2_text'/f'stage2_{city}_full_train_token_budget_seed42_attempt1/run.json'
        check=ROOT/'artifacts/checks'/f'stage2_{city}_token_budget_terminal_verification_attempt1.json'
        r=evidence.record(path);v=evidence.record(check)
        if (r.get('kind')!='stage2_full_train_text_budget_audit' or r.get('status')!='completed'
                or r.get('city')!=city or r.get('samples')!=CITY_COUNTS[city]['train']
                or r.get('full_train_only') is not True or v.get('kind')!='stage2_token_budget_terminal_verification'
                or v.get('status')!='passed'
                or v.get('source_run_sha256')!=evidence.hashes[str(path)]
                or v.get('source_experiment_id')!=r.get('experiment_id')):
            raise ValueError('Both complete TRAIN token audits and passed exact terminal reports required')
        for variant in ['E3-a','E3-b','E3-c']:
            maximum=r['variants'][variant]['target_tokens']['max'];maxima.append(maximum)
            records.append(dict(city=city,variant=variant,full_train_rows=r['samples'],max_target_tokens=maximum))
    return generation_capacity(maxima),dict(rule='256 * ceil(max of six full TRAIN answer+EOS maxima / 256)',
        sources=records,no_validation_or_test_lengths_used=True,cap_is_not_matched_inference_budget=True)


def execute(args,r):
    r['initial_idle']=idle(args.gpu)
    source=SftSource(args.sft_run);require_inference_gate(source,args.verification);s=source.record;e=source.evidence
    if s['task'] not in ['given_route','destination']:raise ValueError('Unsupported complete SFT task')
    population=InferencePopulation(source.corpus,args.split);tokenizer=source.tokenizer
    capacity,cap_source=full_train_generation_cap(e) if s['task']=='given_route' else (1,None)
    r.update(city=s['city'],variant=s['variant'],task=s['task'],requested_unique_samples=len(population),
        source_sft_run_sha256=sha256(source.path/'run.json'),source_sft_git_revision=s['git_revision'],
        source_corpus=str(source.corpus.path),source_task_run_sha256=sha256(source.corpus.path/'run.json'),
        terminal_verification_sha256=sha256(args.verification),max_new_tokens=capacity,cap_derivation=cap_source,
        context_capacity=source.corpus.record['context_capacity'],batch_size=BATCH_SIZE,full_unique_coverage=False,
        inference_order='Canonical frozen trip ID ascending; fixed batch16 with final incomplete batch retained',
        answer_access='Stored boundary validated; only prefix input_ids/mask/positions go to model, no stored answer/label/GPS',
        decoding='Raw generated text/tokens or destination road ranking only; GPS decode and metrics are separate',
        actual_budget_matched=False,formal_hypothesis_result=False,source_sha256=e.hashes.copy())
    dump_json(args.output/'run.json',r);before=time.monotonic();model=source.load_cpu_model()
    r['cpu_model_load_seconds']=time.monotonic()-before
    r['model_loading']='BF16 base + exact FP32 LoRA/TrainableTokens; all frozen eval, no merge'
    config=generation_config(model,tokenizer,capacity) if s['task']=='given_route' else None
    if config:r['generation_config']=config.to_dict()
    else:r['classification_policy']='One next-token distribution; rank all static roads, stable lower road-ID ties; retain full-vocabulary diagnostics'
    r['inherited_base_generation_config']=model.generation_config.to_dict()
    r['launch_idle_recheck']=idle(args.gpu);device=torch.device('cuda:0')
    torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device);r['_gpu_clock']=time.monotonic()
    model=model.to(device);set_seed(42);torch.cuda.synchronize(device)
    if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Only frozen eval inference allowed')
    road_ids=tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(source.source['cfg']['num_roads'])])
    if len(set(road_ids))!=len(road_ids):raise ValueError('Actual road vocabulary is not one-to-one')
    schema=GENERATION_SCHEMA if config else DESTINATION_SCHEMA
    folder=args.output/'predictions';folder.mkdir(exist_ok=False);r['shards']=[]
    pending=[];completed=0;model_seconds=0.;prefix_tokens=0;generated=0;eos_count=0;cap_count=0
    def save_pending():
        nonlocal pending
        p=folder/f'chunk_{len(r["shards"]):06d}.parquet';write_prediction_shard(p,pending,schema)
        r['shards'].append(dict(path=str(p),rows=len(pending),sha256=sha256(p)));pending=[]
    for batch_number,rows in enumerate(population.batches()):
        batch=model_batch(rows,tokenizer,context_capacity=r['context_capacity'],reserved_output_tokens=capacity,device=device)
        torch.cuda.synchronize(device);started=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            predictions=generate_batch(model,batch,config) if config else destination_batch(model,batch,road_ids)
        torch.cuda.synchronize(device);seconds=time.monotonic()-started;model_seconds+=seconds
        prefix_tokens+=sum(batch['prefix_lengths']);batch_generated=0
        for i,row in enumerate(rows):
            result={k:row[k] for k in ['traj_id','prefix_tokens','match_status']}
            if config:
                pred=predictions[i];tokens=pred['generated_token_ids']
                text=tokenizer.decode(tokens[:-1] if pred['stopped_on_eos'] else tokens,
                    skip_special_tokens=False,clean_up_tokenization_spaces=False)
                result.update(**pred,answer_text=text,given_route=row['given_route'])
                batch_generated+=pred['generated_tokens'];eos_count+=int(pred['stopped_on_eos']);cap_count+=int(pred['hit_generation_cap'])
            else:result.update({k:v[i] for k,v in predictions.items()})
            pending.append(result)
            if len(pending)==1024:save_pending()
        completed+=len(rows);generated+=batch_generated
        event=dict(batch=batch_number+1,samples=len(rows),completed_samples=completed,ids_sha256=index_digest(batch['traj_ids']),
            prefix_tokens=sum(batch['prefix_lengths']),padded_input_slots=int(batch['input_ids'].numel()),
            generated_tokens=batch_generated if config else None,inference_seconds=seconds)
        with (args.output/'batches.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        if batch_number%20==0:
            r.update(completed_samples=completed,inference_seconds=model_seconds);dump_json(args.output/'run.json',r)
            print(json.dumps(event),flush=True)
    if pending:save_pending()
    actual=np.concatenate([pq.read_table(shard['path'],columns=['traj_id'])['traj_id'].to_numpy() for shard in r['shards']])
    if completed!=len(population) or not np.array_equal(actual,population.ids):raise ValueError('Incomplete or reordered written predictions')
    e.recheck()
    for name,digest in r['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Inference implementation changed')
    torch.cuda.synchronize(device)
    r.update(status='completed',completed_samples=completed,full_unique_coverage=True,inference_seconds=model_seconds,
        mean_inference_seconds_per_trip=model_seconds/completed,mean_prefix_tokens=prefix_tokens/completed,
        generated_tokens=generated if config else None,mean_generated_tokens=generated/completed if config else None,
        eos_stopped_samples=eos_count if config else None,generation_cap_samples=cap_count if config else None,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
        output_sha256={str(p.relative_to(args.output)):sha256(p) for p in args.output.rglob('*') if p.is_file() and p.name!='run.json'},
        source_sha256=e.hashes.copy(),limitation='Full real model inference only. Unmatched budgets; no formal H2 decision. Generation parse/GPS decode and destination metrics are separate; no resampling of invalid or long outputs.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--sft-run',type=Path,required=True);p.add_argument('--verification',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();git=revision();start=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):raise ValueError('Exactly the claimed physical GPU must be visible')
    args.sft_run=args.sft_run.resolve();args.verification=args.verification.resolve();args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=args.output.name,kind='stage2_full_task_inference',status='running',seed=42,split=args.split,
        gpu=args.gpu,git_revision=git,sft_run=str(args.sft_run),verification=str(args.verification),
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_inference_run',*sys.argv[1:]],
        resume='Not implemented; preserve every partial output and use independent reviewed attempts')
    dump_json(args.output/'run.json',r)
    try:
        with claim_gpus([args.gpu]):execute(args,r)
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        if '_gpu_clock' in r:r['gpu_seconds']=time.monotonic()-r.pop('_gpu_clock')
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=r.get('gpu_seconds',0.)/3600)
        dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
