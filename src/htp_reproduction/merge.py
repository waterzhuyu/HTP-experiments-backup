"""Merge the exact official LoRA/new-row adapter into its verified base model."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel
import yaml

from .common import dump_json, load_upstream, revision, sha256

load_upstream()
from stage2_merge_model import get_special_tokens


def run(args):
    rev=revision();started=time.monotonic();set_seed(42)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(args.sft_run).resolve()
    r=dict(experiment_id=args.experiment_id,kind='official_adapter_merge',status='running',
        git_revision=rev,sft_run=str(source),seed=42,device='cpu',gpu_hours=0,
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        output=str(out),started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out/'run.json',r)
    try:
        sft=json.loads((source/'run.json').read_text())
        if sft['status']!='completed':raise ValueError('SFT has not completed')
        base=Path(sft['base_model']);adapter=Path(sft['adapter']);rq=Path(sft['tokenizer_run'])
        if sha256(adapter/'adapter_model.safetensors')!=sft['adapter_sha256']:
            raise ValueError('Adapter checkpoint changed')
        for name,h in sft['adapter_files_sha256'].items():
            if sha256(adapter/name)!=h:raise ValueError('Adapter artifact changed: '+name)
        for name,h in sft['base_model_files_sha256'].items():
            if sha256(base/name)!=h:raise ValueError('Base-model source changed: '+name)
        r.update(city=sft['city'],sft_revision=sft['git_revision'],sft_smoke_steps=sft['smoke_steps'],
            base_model=str(base),adapter=str(adapter),adapter_sha256=sft['adapter_sha256'],
            tokenizer_run=str(rq),corpus=sft['corpus'],base_model_files_sha256=sft['base_model_files_sha256'])
        cfg=yaml.safe_load((rq/'stage1_config.yaml').read_text())
        model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16)
        tokenizer=AutoTokenizer.from_pretrained(base);tokenizer.pad_token=tokenizer.eos_token
        tokenizer.add_special_tokens({'additional_special_tokens':get_special_tokens(cfg)})
        model.resize_token_embeddings(len(tokenizer))
        saved_tokenizer=AutoTokenizer.from_pretrained(adapter)
        if tokenizer.get_vocab()!=saved_tokenizer.get_vocab():raise ValueError('Adapter token IDs differ')
        model=PeftModel.from_pretrained(model,adapter).eval()
        # A deterministic synthetic sequence tests the actual full model without
        # selecting outputs using TEST data or exposing private trip text.
        probe_ids=[tokenizer.encode('Trajectory:',add_special_tokens=False)+
            tokenizer.convert_tokens_to_ids(['<road_0>','<t_0>','<|t_begin|>','<|p_begin|>',
                                             '<a_0>','<b_0>','<c_0>','<d_0>','<|p_end|>','<|t_end|>'])]
        ids=torch.tensor(probe_ids,dtype=torch.long)
        with torch.no_grad():before=model(input_ids=ids).logits.float()
        model=model.merge_and_unload().eval()
        with torch.no_grad():after=model(input_ids=ids).logits.float()
        if not torch.isfinite(after).all():raise ValueError('Nonfinite merged logits')
        r['merge_probe']=dict(tokens=ids.shape[1],max_absolute_logit_change=float((after-before).abs().max()),
            mean_absolute_logit_change=float((after-before).abs().mean()),
            top1_agreement=float((before.argmax(-1)==after.argmax(-1)).float().mean()),
            interpretation='BF16 merge can change logits by rounding; preserve measured change, not a generation-quality test.')
        if model.config.tie_word_embeddings:
            if model.get_input_embeddings().weight.data_ptr()!=model.get_output_embeddings().weight.data_ptr():
                raise ValueError('Merge broke configured input/output weight tying')
        target=out/'model';model.save_pretrained(target);tokenizer.save_pretrained(target)
        del model,before
        restored=AutoModelForCausalLM.from_pretrained(target,torch_dtype=torch.bfloat16).eval()
        with torch.no_grad():again=restored(input_ids=ids).logits.float()
        torch.testing.assert_close(again,after,rtol=1e-5,atol=1e-5)
        r['merge_probe']['save_reload_max_absolute_change']=float((again-after).abs().max())
        r['merged_model']=str(target)
        r['merged_files_sha256']={p.name:sha256(p) for p in target.iterdir() if p.is_file()}
        r['status']='completed'
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sft-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    run(p.parse_args())
