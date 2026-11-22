#!/usr/bin/env python3
"""Replay a transferred Porto destination terminal and complete VAL input on CPU."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from htp_reproduction.common import ROOT, dump_json, revision, sha256
from htp_reproduction.stage2_inference_core import BATCH_SIZE, InferencePopulation, prefix_batch
from htp_reproduction.stage2_pilot10_portable_inference import SOURCES, validate_terminal
from htp_reproduction.stage2_pilot10_portable_sft_run import owned
from htp_reproduction.verify_stage2_pilot10_portable_sft import load_completed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=('E3-a','E3-b','E3-c'),required=True)
    for name in ('sft-run','verification','snapshot','output'):
        p.add_argument('--'+name,type=Path,required=True)
        if name!='output':
            p.add_argument('--'+name+'-sha256',required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Backup readiness uses empty CUDA visibility')
    for name in ('sft_run','verification','snapshot','output'):
        setattr(a,name,owned(getattr(a,name)))
    if sha256(a.sft_run/'run.json')!=a.sft_run_sha256 or sha256(a.verification)!=a.verification_sha256:
        raise ValueError('Foreign or changed transferred run or certificate')
    torch.set_num_threads(1)
    baseline={name:sha256(ROOT/name) for name in SOURCES}
    path=Path(__file__).resolve().relative_to(ROOT)
    baseline[str(path)]=sha256(ROOT/path)
    root=a.output
    with root.open('x') as f:
        f.write('{}\n')
    r=dict(kind='stage2_porto_destination_val_backup_readiness',status='running',city='porto',
           variant=a.variant,task='destination',data_fraction=.1,seed=42,test_dispatch_allowed=False,
           sft_run=str(a.sft_run),sft_sha256=a.sft_run_sha256,verification=str(a.verification),
           verification_sha256=a.verification_sha256,snapshot=str(a.snapshot),snapshot_sha256=a.snapshot_sha256,
           device='cpu',gpu_hours=0,git_revision=revision(),source_code_sha256=baseline,
           command=['uv','run','--frozen','python',str(path),*sys.argv[1:]],
           started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(root,r)
    try:
        model,tok,sft,corpus,_,audit=load_completed(a.sft_run,a.snapshot,a.snapshot_sha256)
        proof=validate_terminal(a.verification,SimpleNamespace(sft_run=a.sft_run),sft,audit,tok,corpus.evidence)
        if (sft['city'],sft['variant'],sft['task'],sft['optimizer_steps'])!=('porto',a.variant,'destination',1606):
            raise ValueError('Exact full Porto destination run required')
        pop=InferencePopulation(corpus,'validation')
        n=prefix_total=max_prefix=0
        layout=hashlib.sha256()
        width=len(tok)
        for rows in pop.batches(BATCH_SIZE):
            input_batch=prefix_batch(rows,pad_token_id=tok.pad_token_id,vocabulary_size=width,
                context_capacity=corpus.record['context_capacity'],reserved_output_tokens=1)
            lengths=[row['prefix_tokens'] for row in rows]
            if input_batch['attention_mask'].sum(1).tolist()!=lengths:
                raise ValueError('Actual model-facing prefixes differ from original VAL lengths')
            for row in rows:
                count=row['prefix_tokens']
                layout.update(np.asarray([row['traj_id'],count],dtype='<i8').tobytes())
                layout.update(np.asarray(row['input_ids'][:count],dtype='<i4').tobytes())
            n+=len(rows)
            prefix_total+=sum(lengths)
            max_prefix=max(max_prefix,max(lengths))
        if n!=2422 or model.training or any(p.requires_grad or p.device.type!='cpu' for p in model.parameters()):
            raise ValueError('Expected restored frozen CPU model and complete Porto VAL')
        corpus.evidence.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in baseline.items()):
            raise ValueError('Backup readiness source changed')
        r.update(status='passed',selected_unique_validation_rows=n,validation_input_tokens=prefix_total,
                 max_validation_prefix=max_prefix,validation_input_layout_sha256=layout.hexdigest(),
                 optimizer_steps=1606,training_audit=audit,source_terminal_probe=proof['synthetic_probe'],
                 source_sha256=corpus.evidence.hashes,validation_model_calls=0)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(root,r)


if __name__=='__main__':
    main()
