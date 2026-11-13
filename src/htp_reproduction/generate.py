"""Official unrestricted generation with complete coverage and atomic batch logs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import re
import shlex
import sys
import time
import traceback

from accelerate import Accelerator
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import yaml

from .common import ROOT, UPSTREAM, dump_json, load_upstream, revision, sha256
from .generation_schema import parse_and_validate, generated_token_count

load_upstream()
from stage3_pattern_generation import TestDataset, TestCollator


def atomic_batch(path, record):
    tmp=path.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(path)


def run(args):
    rev=revision();started=time.monotonic();set_seed(args.seed)
    accelerator=Accelerator(mixed_precision='bf16');world=accelerator.num_processes
    if world not in (1,2,4) or world!=args.expected_world_size:raise ValueError('Generation world size differs or is unsupported')
    if args.batch_size<1 or args.limit<0:raise ValueError('Positive batch size and nonnegative limit required')
    source=Path(args.model_run).resolve();merged=json.loads((source/'run.json').read_text())
    if merged['status']!='completed':raise ValueError('Merged model not completed')
    if merged['sft_smoke_steps'] and not args.limit:raise ValueError('Full generation cannot use an SFT smoke adapter')
    model_dir=Path(merged['merged_model']);corpus=Path(merged['corpus'])
    test=corpus/'llm_test_traj.parquet'
    cfg=yaml.safe_load((Path(merged['tokenizer_run'])/'stage1_config.yaml').read_text())
    controls=dict(model_run=str(source),merged_manifest=merged['merged_files_sha256'],
        corpus_test_sha256=sha256(test),world_size=world,batch_size=args.batch_size,seed=args.seed,
        limit=args.limit,max_new_tokens=256,temperature=.7,
        batching_policy='Per-rank batches, original Accelerate even_batches; one GPU has no DDP tail padding. World changes RNG assignment, not TEST coverage or sampler parameters.',
        wrapper_sha256=sha256(ROOT/'src/htp_reproduction/generate.py'),
        parser_sha256=sha256(ROOT/'src/htp_reproduction/generation_schema.py'),
        upstream_sha256=sha256(UPSTREAM/'stage3_pattern_generation.py'),uv_lock_sha256=sha256(ROOT/'uv.lock'))
    out=Path(args.output).resolve()
    r=dict(experiment_id=args.experiment_id,kind='official_generation',status='running',
        git_revision=rev,city=merged['city'],controls=controls,model_run=str(source),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        tokenizer_run=merged['tokenizer_run'],corpus=str(corpus),output=str(out),
        started_utc=datetime.now(timezone.utc).isoformat(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if accelerator.is_main_process:
        if args.resume:
            old=json.loads((out/'run.json').read_text())
            if old['controls']!=controls:raise ValueError('Generation resume controls changed')
            if old['status']=='completed':raise ValueError('Generation already completed; do not repeat')
            r['git_revision']=old['git_revision']
            r['resume_history']=old.get('resume_history',[])+[dict(revision=rev,previous_elapsed=old.get('elapsed_seconds'))]
        else:out.mkdir(parents=True,exist_ok=False)
        for name,h in merged['merged_files_sha256'].items():
            if sha256(model_dir/name)!=h:raise ValueError('Merged model changed: '+name)
        dump_json(out/'run.json',r)
    accelerator.wait_for_everyone()
    r=json.loads((out/'run.json').read_text())
    rank_dir=out/f'rank_{accelerator.process_index:02d}';rank_dir.mkdir(exist_ok=bool(args.resume))
    try:
        model=AutoModelForCausalLM.from_pretrained(model_dir,torch_dtype=torch.bfloat16)
        tokenizer=AutoTokenizer.from_pretrained(model_dir);tokenizer.pad_token=tokenizer.eos_token
        dataset=TestDataset(test)
        if args.limit:dataset.df=dataset.df.iloc[:args.limit].copy()
        expected_ids=[int(x) for x in dataset.df.traj_id]
        if len(set(expected_ids))!=len(expected_ids):raise ValueError('Duplicate corpus trip IDs')
        loader=DataLoader(dataset,batch_size=args.batch_size,collate_fn=TestCollator(args,tokenizer),
            shuffle=False,num_workers=0,pin_memory=True,drop_last=False)
        model,loader=accelerator.prepare(model,loader);model=accelerator.unwrap_model(model);model.eval()
        if accelerator.is_main_process:
            r['requested_unique_samples']=len(expected_ids)
            r['inherited_generation_config']=model.generation_config.to_dict()
            r['effective_overrides']=dict(max_new_tokens=256,temperature=.7,return_dict_in_generate=True,
                output_scores=False,output_logits=False,output_attentions=False)
            dump_json(out/'run.json',r)
        files=sorted(rank_dir.glob('batch_*.pt'))
        if [p.stem for p in files]!=[f'batch_{i:06d}' for i in range(len(files))]:
            raise ValueError('Noncontiguous batch recovery files')
        last=torch.load(files[-1],weights_only=True,map_location='cpu') if files else None
        restored_rng=False
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for batch_idx,batch in enumerate(loader):
                batch_ids=[int(x) for x in batch['traj_ids']]
                dest=rank_dir/f'batch_{batch_idx:06d}.pt'
                if dest.exists():
                    old_batch=torch.load(dest,weights_only=True,map_location='cpu')
                    if old_batch['traj_ids']!=batch_ids:raise ValueError('Resumed dataloader order changed')
                    accelerator.wait_for_everyone()
                    continue
                if last is not None and not restored_rng:
                    # Restore after iterator creation/skipping has consumed any
                    # dataloader CPU RNG; sampling itself only uses torch RNG.
                    torch.set_rng_state(last['cpu_rng']);torch.cuda.set_rng_state(last['cuda_rng'])
                    restored_rng=True
                inputs=tokenizer(batch['inputs'],return_tensors='pt',padding=True,truncation=False)
                inputs={k:v.to(model.device) for k,v in inputs.items()}
                torch.cuda.synchronize();t0=time.monotonic()
                output=model.generate(input_ids=inputs['input_ids'],attention_mask=inputs.get('attention_mask'),
                    max_new_tokens=256,output_scores=False,return_dict_in_generate=True,temperature=.7,
                    output_logits=False,output_attentions=False)
                torch.cuda.synchronize();seconds=time.monotonic()-t0
                texts=tokenizer.batch_decode(output['sequences'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                emitted=output['sequences'][:,inputs['input_ids'].shape[1]:].cpu().tolist()
                rows=[]
                for tid,prompt,text,token_ids in zip(batch_ids,batch['inputs'],texts,emitted,strict=True):
                    row=dict(traj_id=tid,raw_text=text,generated_token_ids=token_ids,
                             generated_tokens=generated_token_count(token_ids,model.generation_config.eos_token_id))
                    row['has_pattern_end_marker']='<|t_end|>' in text
                    row['hit_generation_cap_without_eos']=row['generated_tokens']==256 and not any(
                        x in (model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,list)
                              else [model.generation_config.eos_token_id]) for x in token_ids)
                    try:
                        row.update(parse_and_validate(text,cfg['num_roads']));row['valid']=True
                        given=[int(x) for x in re.findall(r'<road_(\d+)>',prompt)]
                        row['given_route_unchanged']=row['generated_road_seq']==given
                    except (ValueError,IndexError,KeyError,SyntaxError) as exc:
                        row.update(valid=False,error=type(exc).__name__+': '+str(exc))
                    rows.append(row)
                atomic_batch(dest,dict(traj_ids=batch_ids,rows=rows,generation_seconds=seconds,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
                if accelerator.is_main_process and batch_idx%20==0:
                    r['rank0_completed_batches']=batch_idx+1;r['batches_per_rank']=len(loader)
                    dump_json(out/'run.json',r)
                    print(json.dumps(dict(rank0_completed_batches=batch_idx+1,batches_per_rank=len(loader))),flush=True)
                accelerator.wait_for_everyone()
        peak=torch.tensor([torch.cuda.max_memory_allocated()/2**20],device=accelerator.device)
        peaks=accelerator.gather(peak).cpu().tolist()
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            selected=[];seen_valid=set();attempts=[];total_seconds=0.;unique_attempted=set()
            # Match upstream gather_object order and first-valid deduplication.
            for rank in range(world):
                for p in sorted((out/f'rank_{rank:02d}').glob('batch_*.pt')):
                    b=torch.load(p,weights_only=True,map_location='cpu');total_seconds+=b['generation_seconds']
                    for row in b['rows']:
                        attempts.append(row);unique_attempted.add(row['traj_id'])
                        if row['valid'] and row['traj_id'] not in seen_valid:
                            seen_valid.add(row['traj_id']);selected.append({k:row[k] for k in
                                ['traj_id','pattern_list','sampling_type','generated_road_seq','decoded_point_count']})
            if unique_attempted!=set(expected_ids):raise ValueError('Not every requested trip was attempted')
            with (out/'generated_patterns.pkl').open('wb') as f:pickle.dump(selected,f)
            failures=[dict(traj_id=x['traj_id'],error=x['error']) for x in attempts if not x['valid']]
            dump_json(out/'invalid_attempts.json',failures)
            r.update(status='completed',unique_attempted=len(unique_attempted),successful_unique=len(selected),
                valid_unique_rate=len(selected)/len(expected_ids),total_slots_including_ddp_padding=len(attempts),
                ddp_duplicate_slots=len(attempts)-len(expected_ids),invalid_slots=len(failures),
                given_route_change_slots=sum(not x['given_route_unchanged'] for x in attempts if x['valid']),
                accepted_without_pattern_end_slots=sum(x['valid'] and not x['has_pattern_end_marker'] for x in attempts),
                generation_cap_without_eos_slots=sum(x['hit_generation_cap_without_eos'] for x in attempts),
                mean_generated_tokens_per_slot=sum(x['generated_tokens'] for x in attempts)/len(attempts),
                generation_gpu_seconds_sum=total_seconds,peak_memory_mib_per_rank=peaks,
                generated_patterns_sha256=sha256(out/'generated_patterns.pkl'),
                coverage_note='Every unique request attempted. Keep first valid in official rank-gather order; tail duplicates come from original Accelerate even_batches, not manual resampling.')
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;r['gpu_hours']=r['elapsed_seconds']*world/3600
        if accelerator.is_main_process:dump_json(out/'run.json',r)
    accelerator.end_training()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--expected-world-size',type=int,default=4)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',action='store_true');run(p.parse_args())
