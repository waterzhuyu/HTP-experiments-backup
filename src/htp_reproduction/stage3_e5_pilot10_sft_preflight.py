"""CPU-only own E5 pilot10 SFT source, reader, sampler and token preflight.

No GPU, engineering, fitting, VAL inference, TEST, retry or resume entry point.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from transformers import AutoTokenizer
from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_training import LAYOUTS, code_paths
from .stage3_e5_pilot10_task_corpus import load_export, verify_code, source_evidence
from .stage3_e5_pilot10_task_source import E5Pilot10TaskCorpus
from .stage3_e5_pilot10_sft_data import (VerifiedE5Pilot10TaskDataset, engineering_groups,
    training_token_accounting, require_selected_train_cost)
from .stage2_sft_core import CONFIG
from .stage2_sft_data import full_epoch_update_indices
from .stage2_sft_run import index_digest, update_budget
from .stage2_text import TaskCollator

SOURCES=code_paths(__file__)
BASE_MODEL=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B')


def authenticate(args,record):
    args.model=BASE_MODEL
    source,export,provenance,certificates=load_export(args)
    corpus=E5Pilot10TaskCorpus(args.corpus,source,task=args.task,layout=args.layout,
        expected_model_provenance=provenance,expected_certificates=certificates,encoded=args.encoded,tokenizer=args.tokenizer,model=BASE_MODEL,
        matching=args.matching,labels=args.labels)
    manifest=corpus.record;e=source['evidence']
    dataset=VerifiedE5Pilot10TaskDataset(corpus,'train',args.verification)
    tokenizer=AutoTokenizer.from_pretrained(corpus.path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocabulary=json.loads((corpus.path/'shared_vocabulary.json').read_text())
    if len(tokenizer)!=vocabulary['vocabulary_size']:raise ValueError('Saved shared vocabulary differs')
    base=Path(manifest['tokenizer_base']).resolve()
    if base!=BASE_MODEL.resolve():raise ValueError('Fixed local Qwen3-1.7B required')
    files={p.name:sha256(p) for p in base.iterdir() if p.is_file() and p.suffix in {'.json','.safetensors','.txt','.model'}}
    if not any(k.endswith('.safetensors') for k in files):raise ValueError('Complete local1.7B weights missing')
    record.update(model_provenance=provenance,population_manifest=str(source['population_manifest']),
        config=CONFIG.copy(),budget=update_budget(len(dataset)),data_order=dataset.order_evidence,
        training_token_accounting=training_token_accounting(dataset,args.task),
        source_task_run_sha256=sha256(corpus.path/'run.json'),source_task_git=manifest['git_revision'],
        terminal_verification_sha256=sha256(owned(args.verification)/'run.json'),base_model=str(base),base_model_files_sha256=files,
        selected_train_rows=len(dataset),task_counts=manifest['counts'],
        vocabulary={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}},
        unused_splits='Selected VAL provenance only; no VAL loss/tuning/generation, no TEST task data',
        actual_budget_matched=False,formal_hypothesis_result=False,
        initialization='Planned only, not executed: fresh seed42 Qwen3-1.7B base/LoRA/added-token initialization; never inherit engineering weights')
    record.update(**certificates,selected_train_cost=require_selected_train_cost(corpus,dataset,args.cost_run,args.layout),
        stage2_winner_verified=False,training_dispatch_allowed=False,sft_release_allowed=False,
        numerical_gate='Existing SFT replay mismatch unresolved; this CPU preflight cannot release training')
    record['source_sha256']=e.hashes.copy()
    return corpus,dataset,tokenizer,vocabulary,base
def preflight(args,record):
    corpus,dataset,tokenizer,vocabulary,base=authenticate(args,record)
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
            raise ValueError('Canonical pilot10 row/physical shard boundary differs')
    samplers=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(dataset),epoch=epoch));order=[i for g in groups for i in g]
        if sorted(order)!=list(range(len(dataset))):raise ValueError('Complete pilot10 epoch permutation differs')
        samplers.append(dict(epoch=epoch+1,rows=len(order),updates=len(groups),tail=len(groups[-1]),
            index_sha256=index_digest(order),traj_id_order_sha256=index_digest(dataset.canonical_ids[order])))
    worst=engineering_groups(dataset)
    record.update(reader_shard_boundary_positions_checked=len(indices),complete_epoch_samplers=samplers,
        engineering_groups=[dict(samples=len(g),index_sha256=index_digest(g),
            traj_ids_sha256=index_digest(dataset.canonical_ids[g]),
            max_context=int((dataset.prefix_tokens+dataset.target_tokens)[g].max()),
            max_target=int(dataset.target_tokens[g].max())) for g in worst],
        compact_cached_arrow_bytes=sum(t.nbytes for t in dataset.cache.values()),gpu_hours=0,
        limitation='CPU source/ID/cost/reader/sampler check only; no 1.7B forward or optimizer. Own100epoch10% E5 RQ weights loaded only for authentication. No E5 SFT training CLI or release gate is provided.')
    corpus.evidence.recheck()
    for name,digest in record['base_model_files_sha256'].items():
        if sha256(base/name)!=digest:raise ValueError('Base model changed during CPU preflight')
    for name,digest in record['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('pilot10 SFT implementation changed during preflight')
    record['status']='completed'


def arguments():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--layout',choices=LAYOUTS,required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    for name in ['tokenizer','manifest','cost-run','cost-terminal','model-terminal','encoded','encoded-terminal','corpus','verification','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);p.add_argument('--labels',type=Path)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Explicit empty CUDA_VISIBLE_DEVICES required')
    if any(os.environ.get(n)!='1' for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']):
        p.error('Explicit single-thread CPU environment required')
    if (a.task=='destination')!=(a.matching is not None) or (a.task=='destination')!=(a.labels is not None):
        p.error('Explicit matching and labels required exactly for destination')
    return a


def run_locked(a):
    git=revision();output=owned(a.output)
    if 'pilot10' not in output.name:raise ValueError('Independent pilot10 output ID required')
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    record=dict(experiment_id=output.name,kind='stage3_e5_pilot10_sft_cpu_preflight',status='running',
        city=a.city,layout=a.layout,task=a.task,seed=42,population_policy=POLICY,data_fraction=.1,
        device='cpu',cpu_threads=1,git_revision=git,source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        started_utc=datetime.now(timezone.utc).isoformat(),output=str(output),corpus=str(owned(a.corpus)),
        verification=str(owned(a.verification)),tokenizer_run=str(owned(a.tokenizer)),
        population_manifest=str(owned(a.manifest)),full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        training_dispatch_allowed=False,sft_release_allowed=False,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(output/'run.json',record)
    try:
        preflight(a,record);verify_code(record,source_evidence(record),SOURCES)
    except BaseException:record.update(status='failed',error=traceback.format_exc());raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(output/'run.json',record)


def main():
    a=arguments();torch.set_num_threads(1)
    with cpu_slot():run_locked(a)


if __name__=='__main__':main()
