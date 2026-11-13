"""CPU terminal authentication and precision-preserving inference-load check."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT,dump_json,revision,sha256
from .stage2_sft_source import SftSource
from .stage2_sft_run import SOURCES as TRAIN_SOURCES


SOURCES=TRAIN_SOURCES+['src/htp_reproduction/stage2_sft_source.py','src/htp_reproduction/verify_stage2_sft.py']


def verify(path,record):
    source=SftSource(path);r=source.record
    record.update(source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=sha256(source.path/'run.json'),city=r['city'],variant=r['variant'],task=r['task'],
        training_audit=source.audit,model_loading='BF16 base + exact FP32 LoRA/TrainableTokens; no weight merge',
        synthetic_probe_only=True,formal_hypothesis_result=False,actual_budget_matched=False)
    model=source.load_cpu_model()
    if any(p.requires_grad for p in model.parameters()) or model.training or model.is_gradient_checkpointing:
        raise ValueError('Inference model must be frozen eval without gradient checkpointing')
    names=['<road_0>','<a_0>','<b_0>','<c_0>','<d_0>','<seg>','<dur_0>','<match_failed>']
    ids=source.tokenizer.encode('Trajectory:',add_special_tokens=False)+source.tokenizer.convert_tokens_to_ids(names)
    inputs=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        result=model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=True,return_dict=True)
    if result.logits.shape!=(1,len(ids),len(source.tokenizer)) or not bool(torch.isfinite(result.logits).all()):
        raise ValueError('Loaded full model produced invalid synthetic logits')
    if result.past_key_values is None or result.past_key_values.get_seq_length()!=len(ids):
        raise ValueError('Loaded full model cache coverage differs')
    record['synthetic_probe']=dict(tokens=len(ids),vocabulary_size=len(source.tokenizer),
        finite_logits=True,cache_sequence_length=result.past_key_values.get_seq_length(),
        logits_dtype=str(result.logits.dtype),no_real_trip_or_target_input=True)
    del result,model
    source.evidence.recheck();record.update(verified_artifact_sha256=source.evidence.hashes,
        gpu_hours=0,limitation='Complete SFT artifact and CPU inference-load verification only; no TEST generation, GPS decode, destination metrics or H2 quality result.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--sft-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();git=revision();start=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Terminal SFT verification must expose no GPU')
    if args.output.exists():raise FileExistsError(args.output)
    r=dict(kind='stage2_sft_terminal_verification',status='running',git_revision=git,sft_run=str(args.sft_run.resolve()),
        started_utc=datetime.now(timezone.utc).isoformat(),device='cpu',gpu_hours=0,
        command=['uv','run','--frozen','python','-m','htp_reproduction.verify_stage2_sft',*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
    dump_json(args.output,r)
    try:
        verify(args.sft_run,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('SFT verifier code changed')
        r['status']='passed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output,r)


if __name__=='__main__':main()
