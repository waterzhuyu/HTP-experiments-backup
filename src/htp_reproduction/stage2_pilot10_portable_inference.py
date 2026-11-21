"""Produce complete fixed pilot10 VAL predictions from a verified portable adapter."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage234_pilot10 import POLICY
from .stage2_inference_core import BATCH_SIZE, InferencePopulation, generation_capacity
from .stage2_pilot10_corpus_snapshot import CITIES, VARIANTS
from .stage2_pilot10_inference_run import SOURCES as INFERENCE_SOURCES, infer_population
from .stage2_pilot10_portable_sft_run import owned
from .stage2_pilot10_task_corpus import verify_code
from .verify_stage2_pilot10_portable_sft import SOURCES as TERMINAL_SOURCES, load_completed

SOURCES=sorted(set(INFERENCE_SOURCES+TERMINAL_SOURCES+[str(Path(__file__).resolve().relative_to(ROOT))]))


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_terminal(path,args,run,audit,tokenizer,evidence):
    path=owned(path)
    v=evidence.record(path)
    expected=dict(kind='stage2_pilot10_portable_sft_terminal',status='passed',
        sft_run=str(owned(args.sft_run)),source_run_sha256=sha256(owned(args.sft_run)/'run.json'),
        source_experiment_id=run['experiment_id'],source_git_revision=run['git_revision'],
        city=run['city'],variant=run['variant'],task=run['task'],seed=42,device='cpu',test_dispatch_allowed=False,
        training_audit=audit)
    if any(v.get(k)!=value for k,value in expected.items()):
        raise ValueError('Passed terminal of the exact portable adapter is required')
    probe=v['synthetic_probe']
    if (probe['finite_logits'] is not True or probe['no_real_trip_or_target_input'] is not True
            or probe['vocabulary_size']!=len(tokenizer) or probe['tokens']!=probe['cache_sequence_length']):
        raise ValueError('Terminal cache/logits probe differs')
    if any(v['artifact_sha256'].get(n)!=h for n,h in evidence.hashes.items() if n!=str(path)):
        raise ValueError('Current source differs from terminal-verified artifacts')
    verify_code(v,evidence,TERMINAL_SOURCES)
    return v


def common_cap(path,digest,evidence):
    path=owned(path)
    evidence.check(path,digest)
    inventory=json.loads(path.read_bytes())
    choices=[t for t in inventory['tasks'] if t['task']=='given_route']
    if sorted((t['city'],t['variant']) for t in choices)!=sorted((c,v) for c in CITIES for v in VARIANTS):
        raise ValueError('Six fixed given-route TRAIN populations required')
    summaries=[]
    for task in choices:
        rel=Path(task['corpus'])/'run.json'
        p=owned(ROOT/rel)
        evidence.check(p,inventory['files'][str(rel)])
        source=json.loads(p.read_bytes())
        if (source['city'],source['variant'],source['task'])!=(task['city'],task['variant'],'given_route'):
            raise ValueError('Unexpected imported given-route task identity')
        size=0
        maximum=0
        for shard in source['splits']['train']['shards']:
            shard_path=owned(Path(shard['path']))
            rel=str(shard_path.relative_to(ROOT))
            if inventory['files'].get(rel)!=shard['sha256']:
                raise ValueError('TC shard differs from transfer inventory')
            evidence.check(shard_path,shard['sha256'])
            table=pq.read_table(shard_path,columns=['target_tokens'])
            if table.num_rows!=shard['rows']:
                raise ValueError('Unexpected target ledger size')
            lengths=table['target_tokens'].to_numpy()
            size+=len(lengths)
            maximum=max(maximum,int(lengths.max()))
        if size!=source['counts']['train'] or maximum!=source['splits']['train']['token_lengths']['target']['max']:
            raise ValueError('Generation cap differs from certified TRAIN lengths')
        summaries.append(dict(city=task['city'],variant=task['variant'],rows=size,max_target_tokens=maximum))
    return generation_capacity([x['max_target_tokens'] for x in summaries]),summaries


def execute(args,record):
    model,tokenizer,trained,corpus,_,audit=load_completed(args.sft_run,args.snapshot,args.snapshot_sha256)
    evidence=corpus.evidence
    terminal=validate_terminal(args.verification,args,trained,audit,tokenizer,evidence)
    population=InferencePopulation(corpus,'validation')
    cap,train_cap=common_cap(args.snapshot,args.snapshot_sha256,evidence) if trained['task']=='given_route' else (1,None)
    roads=tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(corpus.record['num_roads'])])
    record.update(city=trained['city'],variant=trained['variant'],task=trained['task'],
        model_provenance=trained['model_provenance'],source_sft_run_sha256=terminal['source_run_sha256'],
        source_sft_git_revision=trained['git_revision'],transfer_manifest_sha256=args.snapshot_sha256,
        source_corpus=str(corpus.path),source_task_run_sha256=trained['source_task_run_sha256'],
        terminal_verification_sha256=evidence.hashes[str(owned(args.verification))],
        sdpa_backend=trained['sdpa_backend'],batch_size=BATCH_SIZE,context_capacity=corpus.record['context_capacity'],
        max_new_tokens=cap,cap_derivation=train_cap,requested_unique_samples=len(population),
        answer_access='Prefix IDs and mask only enter Qwen; targets remain outside forward',
        expected_inputs={k:trained[k] for k in ('city','variant','task','tokenizer_run','population_manifest',
            'corpus','verification','encoded','matching','labels')})
    record['launch_idle_recheck']=idle_unreserved(args.gpu)
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    record['_gpu_clock']=time.monotonic()
    dump_json(args.output/'run.json',record)
    backend=sdpa_kernel(SDPBackend.MATH) if trained['sdpa_backend']=='math' else nullcontext()
    with backend:
        model=model.to(device)
        infer_population(model,population,tokenizer,capacity=cap,context_capacity=record['context_capacity'],
            road_ids=roads,device=device,output=args.output,record=record)
    evidence.recheck()
    record.update(status='completed',source_sha256=evidence.hashes.copy(),
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('sft-run','snapshot','verification','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--snapshot-sha256',required=True)
    parser.add_argument('--gpu',type=int,required=True)
    args=parser.parse_args()
    if args.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        parser.error('Explicit matching CUDA device required')
    torch.set_num_threads(2)
    args.output=owned(args.output)
    git=revision()
    started=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    hashes={n:sha256(ROOT/n) for n in SOURCES}
    record=dict(kind='stage2_pilot10_portable_inference',experiment_id=args.output.name,status='running',
        git_revision=git,source_code_sha256=hashes,started_utc=now(),seed=42,gpu=args.gpu,
        data_fraction=.1,population_policy=POLICY,split='validation',sft_run=str(owned(args.sft_run)),
        verification=str(owned(args.verification)),actual_budget_matched=False,
        formal_hypothesis_result=False,test_dispatch_allowed=False,full_dispatch_allowed=False,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',record)
    try:
        with claim_gpus([args.gpu]):
            idle_unreserved(args.gpu)
            execute(args,record)
        if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
            raise ValueError('Inference code changed while running')
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        gpu_clock=record.pop('_gpu_clock',None)
        record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started,
            gpu_hours=0 if gpu_clock is None else (time.monotonic()-gpu_clock)/3600)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':
    main()
