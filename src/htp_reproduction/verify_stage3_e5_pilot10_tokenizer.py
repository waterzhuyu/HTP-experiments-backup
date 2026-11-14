"""Own100epoch E5 pilot10 tokenizer CPU terminal; no queue, resume or quality gate."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage3_e5_pilot10_training import code_paths, LAYOUTS, verify_code
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_model_source import load_terminal_e5_pilot10


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city',choices=['chengdu','porto'],required=True)
    parser.add_argument('--layout',choices=LAYOUTS,required=True)
    for flag in ('tokenizer','manifest','cost-run','cost-terminal','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    a=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Explicit empty CUDA visibility required for CPU verification')
    torch.set_num_threads(1)
    rev=revision(); output=owned(a.output)
    if 'pilot10' not in output.name: raise ValueError('Independent pilot10 output ID required')
    with cpu_slot():
        output.mkdir(parents=True,exist_ok=False); start=time.monotonic()
        paths=code_paths(__file__)
        record=dict(experiment_id=output.name,kind='stage3_e5_pilot10_tokenizer_terminal_verification',
            status='running',city=a.city,layout=a.layout,seed=42,device='cpu',cpu_threads=1,gpu_hours=0,
            git_revision=rev,full_dispatch_allowed=False,test_dispatch_allowed=False,
            formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
            started_utc=datetime.now(timezone.utc).isoformat(),
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            source_code_sha256={p:sha256(ROOT/p) for p in paths})
        dump_json(output/'run.json',record)
        try:
            model,source,rule,proof=load_terminal_e5_pilot10(a.tokenizer,city=a.city,layout=a.layout,
                manifest_path=a.manifest,cost_run=a.cost_run,cost_terminal=a.cost_terminal)
            verify_code(record,source['evidence'],paths)
            source['evidence'].recheck()
            record.update(status='passed',provenance=proof,source_sha256=source['evidence'].hashes,
                loaded_parameter_tensors=len(list(model.parameters())),limitations=proof['limitation'])
        except BaseException:
            record.update(status='failed',error=traceback.format_exc());raise
        finally:
            record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
            dump_json(output/'run.json',record)


if __name__=='__main__': main()
