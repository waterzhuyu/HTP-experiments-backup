"""Own CPU-certified 100epoch pilot10 E5 tokenizer -> selected TRAIN/VAL real codes."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_encode_run import (new_summary, add_summary,
    codebook_statistics, write_encoded_chunk)
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_training import code_paths, LAYOUTS
from .stage3_e5_pilot10_encoding import input_batches, export_chunk, load_model
from dataclasses import asdict

SOURCES=code_paths(__file__)

def export_split(model,iterator,*,source,split,view,layout,folder,progress):
    if split not in SPLITS:raise ValueError('Pilot export forbids TEST')
    expected=source['ids'][split].tolist();n=source['counts'][split]
    if len(expected)!=n or len(set(expected))!=n:raise ValueError('Canonical pilot population differs')
    folder=Path(folder);folder.mkdir(exist_ok=False);cursor=0
    summary=new_summary();chunks=[]
    state=dict(status='running',expected=n,summary=summary,chunks=chunks)
    progress(state)
    for i,payload in enumerate(iterator):
        ids=([int(r['record']['traj_id']) for r in payload] if view=='full_native' else [v.traj_id for v in payload[0]])
        if len(ids)!=min(2048,n-cursor) or not ids or ids!=expected[cursor:cursor+2048]:
            raise ValueError('Encoding input lost canonical pilot identity/order/tail')
        rows=export_chunk(model,payload,view=view,layout=layout,cfg=source['cfg'])
        chunks.append(write_encoded_chunk(folder/f'chunk_{i:06d}.jsonl',rows,ids))
        add_summary(summary,rows);cursor+=len(ids);progress(state)
    if cursor!=n or summary['samples']!=n:raise ValueError('Incomplete selected pilot export')
    summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
    state.update(status='completed',selected_unique_coverage=True)
    progress(state);return state


def execute(a,output,record):
    model,source,rule,proof,certificate=load_model(a)
    e=source['evidence']
    record.update(counts=source['counts'],num_roads=source['cfg']['num_roads'],
        resolved_model_config=source['cfg'],model_provenance=proof,model_terminal=certificate,
        rule=None if rule is None else asdict(rule),source_sha256=e.hashes,splits={},
        population_manifest=str(source['population_manifest']),
        matching_path=None if a.matching is None else str(owned(a.matching)),
        precision='CPU frozen FP32, autocast disabled, encoder batch1, codebook_hit restored',
        encoder_inputs='Selected MBR-normalized GPS/lengths; E5 adds own observed occurrence/rule block IDs',
        decoder='Not executed',training='None; own100epoch pilot10 source completely frozen',
        actual_budget_matched=False,no_future_inputs=a.view=='prefix80')
    dump_json(output/'run.json',record)
    for split in SPLITS:
        def progress(state):
            record['splits'][split]=state;dump_json(output/'run.json',record)
            print(dict(split=split,status=state['status'],rows=state['summary']['samples'],expected=state['expected']),flush=True)
        iterator=input_batches(source,split,view=a.view,matching=a.matching)
        export_split(model,iterator,source=source,split=split,view=a.view,layout=a.layout,
            folder=output/split,progress=progress)
    e.recheck()
    for split in SPLITS:
        for chunk in record['splits'][split]['chunks']:
            if sha256(chunk['path'])!=chunk['sha256']:raise ValueError('Encoded output changed during export')
    record.update(selected_unique_coverage=sum(source['counts'].values()),verified_source_files=len(e.hashes),
        limitation='Selected10% own E5 real codes only; raw input fingerprints and rule supports recorded. No independent encoder/RQ replay, SFT, GPS quality, fair-budget or scientific conclusion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--layout',choices=LAYOUTS,required=True)
    p.add_argument('--view',choices=['full_native','prefix80'],required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    for flag in ('cost-run','cost-terminal','model-terminal'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--matching',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Explicit empty CUDA_VISIBLE_DEVICES required; CPU only')
    if (a.view=='prefix80')!=(a.matching is not None):p.error('Matching required exactly for prefix80')
    torch.set_num_threads(1);git=revision();started=time.monotonic();output=owned(a.output)
    if 'pilot10' not in output.name:p.error('Independent pilot10 output ID required')
    with cpu_slot():
        output.mkdir(parents=True,exist_ok=False)
        record=dict(experiment_id=output.name,kind='stage3_e5_pilot10_encoded_corpus',status='running',
            city=a.city,layout=a.layout,view=a.view,seed=42,population_policy=POLICY,data_fraction=.1,
            git_revision=git,device='cpu',cpu_threads=1,encoder_batch_size=1,
            full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
            started_utc=datetime.now(timezone.utc).isoformat(),
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
        dump_json(output/'run.json',record)
        try:
            execute(a,output,record)
            for name,digest in record['source_code_sha256'].items():
                if sha256(ROOT/name)!=digest:raise ValueError('Encoding source changed during run')
            record['status']='completed'
        except BaseException:record.update(status='failed',error=traceback.format_exc());raise
        finally:
            record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
            dump_json(output/'run.json',record)



if __name__=='__main__':main()
