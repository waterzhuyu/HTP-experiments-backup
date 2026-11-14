"""CPU terminal for complete own10% SFT; no real trip inference or TEST."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import Pilot10SftSource, TERMINAL_SOURCES as SOURCES


def verify(args,record):
    source=Pilot10SftSource(args.sft_run,city=args.city,variant=args.variant,task=args.task,
        tokenizer_run=args.tokenizer,population_manifest=args.manifest,encoded=args.encoded,
        corpus=args.corpus,verification=args.verification,matching=args.matching,labels=args.labels)
    r=source.record
    record.update(source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=sha256(source.path/'run.json'),sft_run=str(source.path),expected_inputs=source.expected_inputs,
        city=r['city'],variant=r['variant'],task=r['task'],seed=42,population_policy=POLICY,data_fraction=.1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,model_provenance=r['model_provenance'],
        training_audit=source.audit,model_loading='BF16 base + exact FP32 LoRA/TrainableTokens; no merge',
        synthetic_probe_only=True,formal_hypothesis_result=False,actual_budget_matched=False)
    model=source.load_cpu_model()
    if any(p.requires_grad for p in model.parameters()) or model.training or model.is_gradient_checkpointing:
        raise ValueError('Frozen pilot10 eval model without gradient checkpointing required')
    names=['<road_0>','<a_0>','<b_0>','<c_0>','<d_0>','<t_0>','<seg>','<n_1>','<dur_0>','<match_failed>']
    ids=source.tokenizer.encode('Trajectory:',add_special_tokens=False)+source.tokenizer.convert_tokens_to_ids(names)
    if any(type(x) is not int or not 0<=x<len(source.tokenizer) for x in ids):raise ValueError('Invalid synthetic probe IDs')
    inputs=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        result=model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=True,return_dict=True)
    if result.logits.shape!=(1,len(ids),len(source.tokenizer)) or not bool(torch.isfinite(result.logits).all()):
        raise ValueError('Invalid loaded pilot10 model synthetic logits')
    if result.past_key_values is None or result.past_key_values.get_seq_length()!=len(ids):
        raise ValueError('Loaded pilot10 cache coverage differs')
    record['synthetic_probe']=dict(tokens=len(ids),vocabulary_size=len(source.tokenizer),finite_logits=True,
        cache_sequence_length=result.past_key_values.get_seq_length(),logits_dtype=str(result.logits.dtype),
        no_real_trip_or_target_input=True)
    del result,model
    source.evidence.recheck();record.update(verified_artifact_sha256=source.evidence.hashes,gpu_hours=0,
        limitation='Two-selected-epoch SFT artifact/CPU loading only; no real inference/GPS quality, budget equivalence, original full-data result or GPU/full resume proof.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--variant',choices=['E3-a','E3-b','E3-c'],required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    for name in ['sft-run','tokenizer','manifest','encoded','corpus','verification','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);p.add_argument('--labels',type=Path);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU terminal must expose no GPU')
    if (args.task=='destination')!=(args.matching is not None) or (args.task=='destination')!=(args.labels is not None):
        p.error('Explicit matching/labels required exactly for destination')
    args.output=owned(args.output);git=revision();start=time.monotonic();torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write('{}\n')
    r=dict(kind='stage2_pilot10_sft_terminal_verification',status='running',git_revision=git,
        started_utc=datetime.now(timezone.utc).isoformat(),device='cpu',cpu_threads=1,gpu_hours=0,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
    dump_json(args.output,r)
    try:
        verify(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Pilot10 terminal verifier source changed')
        r['status']='passed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output,r)


if __name__=='__main__':main()
