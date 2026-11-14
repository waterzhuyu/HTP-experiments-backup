"""CPU E5 full SFT terminal verification with explicit expected model/rule."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT,dump_json,revision,sha256
from .stage3_e5_sft_source import E5SftSource,TRAIN_SOURCES

SOURCES=sorted(set(TRAIN_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_sft_source','stage3_e5_sft_source','verify_stage3_e5_sft']]))


def verify(args,record):
    source=E5SftSource(args.sft_run,city=args.city,task=args.task,tokenizer_run=args.tokenizer,
        rule_name=args.rule,rules_config=args.rules_config,paired_protocol=args.paired_protocol)
    r=source.record
    record.update(source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=sha256(source.path/'run.json'),city=r['city'],variant='E5',task=r['task'],seed=42,
        rule_name=r['rule_name'],rule=r['rule'],model_provenance=r['model_provenance'],
        training_audit=source.audit,model_loading='BF16 base + exact FP32 LoRA/TrainableTokens; no merge',
        synthetic_probe_only=True,formal_hypothesis_result=False,actual_budget_matched=False,scientific_gate_verified=False)
    model=source.load_cpu_model()
    if any(p.requires_grad for p in model.parameters()) or model.training or model.is_gradient_checkpointing:
        raise ValueError('Frozen E5 eval model without gradient checkpointing required')
    names=['<road_0>','<a_0>','<b_0>','<c_0>','<d_0>','<seg>','<dur_0>','<match_failed>']
    ids=source.tokenizer.encode('Trajectory:',add_special_tokens=False)+source.tokenizer.convert_tokens_to_ids(names)
    if any(type(x) is not int or not 0<=x<len(source.tokenizer) for x in ids):raise ValueError('Invalid synthetic E5 probe IDs')
    inputs=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        result=model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=True,return_dict=True)
    if result.logits.shape!=(1,len(ids),len(source.tokenizer)) or not bool(torch.isfinite(result.logits).all()):
        raise ValueError('Invalid E5 loaded model synthetic logits')
    if result.past_key_values is None or result.past_key_values.get_seq_length()!=len(ids):
        raise ValueError('E5 loaded cache coverage differs')
    record['synthetic_probe']=dict(tokens=len(ids),vocabulary_size=len(source.tokenizer),finite_logits=True,
        cache_sequence_length=result.past_key_values.get_seq_length(),logits_dtype=str(result.logits.dtype),
        no_real_trip_or_target_input=True)
    del result,model
    source.evidence.recheck();record.update(verified_artifact_sha256=source.evidence.hashes,gpu_hours=0,
        limitation='Full SFT artifact/CPU loading only; no real destination/generation/GPS evaluation, fair-budget or E5 quality result; no GPU/full resume proof.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sft-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json');args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('E5 terminal verification must expose no GPU')
    args.output=args.output.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('E5 run evidence remains in remote artifacts')
    git=revision();start=time.monotonic();torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write('{}\n')
    r=dict(kind='stage3_e5_sft_terminal_verification',status='running',git_revision=git,sft_run=str(args.sft_run.resolve()),
        started_utc=datetime.now(timezone.utc).isoformat(),device='cpu',gpu_hours=0,
        expected_tokenizer=str(args.tokenizer.resolve()),expected_paired_protocol=str(args.paired_protocol.resolve()),
        expected_rule=args.rule,rules_config=str(args.rules_config.resolve()),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
    dump_json(args.output,r)
    try:
        verify(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('E5 terminal verifier source changed')
        r['status']='passed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output,r)


if __name__=='__main__':main()
