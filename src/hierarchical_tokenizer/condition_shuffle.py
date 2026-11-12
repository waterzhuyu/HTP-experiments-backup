"""Frozen paired condition intervention, retaining each trip's given route."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import numpy as np
import torch
from transformers import AutoTokenizer
from .common import dump_json,revision,sha256
from .language_codec import atomic_ids,special_tokens
from .language_data import generation_prompt,load_tokenizer_run
from .language_reload import load_saved_adapter
from .language_train import generate,nll,prepare_rows


def shuffle_conditions(rows,seed=42017):
    if len(rows)<2:raise ValueError('At least two trips required')
    if len({r['condition']['city'] for r in rows})!=1:raise ValueError('Shuffle must be within city')
    order=np.random.default_rng(seed).permutation(len(rows));donors=np.empty(len(rows),dtype=int)
    donors[order]=np.roll(order,1)
    altered=copy.deepcopy(rows)
    for i,j in enumerate(donors):
        for key in ['start_time','day_type','trip_type']:
            altered[i]['condition'][key]=rows[j]['condition'][key]
        altered[i]['prompt']=generation_prompt(altered[i]['condition'])
    return altered,donors.tolist()


def generation_error(generation):
    m=generation['distribution_metrics']['htp8']
    return float(np.mean([m[k] for k in ['T_Dist','S_Dist','Radius','PR_Dist']]+
        [1-m[k] for k in ['G_Den','G_Pat','R_Den','R_Pat']]))


def run(cfg):
    rev=revision();started=time.monotonic();out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42)
    source=Path(cfg['source']);base=json.loads((source/'run.json').read_text())
    original=json.loads((source/'metrics.json').read_text())
    if base['status']!='completed' or base.get('task','g')!='g':raise ValueError('Completed G-only run required')
    corpus_dir=Path(base['corpus']);meta=json.loads((corpus_dir/'run.json').read_text())
    if sha256(corpus_dir/'corpus.pkl')!=base['corpus_sha256']:raise ValueError('Corpus changed')
    if sha256('reports/qwen3_1.7b_source.sha256')!=base['base_file_manifest_sha256']:raise ValueError('Base manifest changed')
    with open(corpus_dir/'corpus.pkl','rb') as f:corpus=pickle.load(f)
    vocabulary=json.loads((source/'vocabulary.json').read_text())
    resolved=dict(cfg,git_revision=rev,status='running',seed=42,source_run=base,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),optimizer_steps=0,
        checkpoint_sha256=original['adapter_sha256'],intervention='joint departure/day-type/trip-type bundle derangement; route/city unchanged',
        shuffle_seed=42017,reference='original unaltered validation GPS, same first64 trip order')
    dump_json(out/'run.json',resolved)
    try:
        tokenizer=AutoTokenizer.from_pretrained(source/'tokenizer',local_files_only=True)
        ids=atomic_ids(tokenizer,special_tokens(meta['num_roads'],meta['sizes'],meta['prefixes']))
        if ids!=vocabulary['ids'] or len(tokenizer)!=vocabulary['expanded_vocab']:raise ValueError('Saved tokenizer changed')
        model,base_info=load_saved_adapter(base,vocabulary,source/'adapter',original['adapter_sha256'])
        resolved['rebuilt_base']=base_info;dump_json(out/'run.json',resolved)
        torch.cuda.reset_peak_memory_stats()
        val=prepare_rows(tokenizer,corpus['validation'][:base['val_size']],ids,meta,base['max_context'])
        check_nll=nll(model,val,tokenizer.pad_token_id)
        if not np.isclose(check_nll['answer_token_nll'],original['validation']['answer_token_nll'],rtol=1e-5,atol=1e-6):
            raise ValueError('Reloaded NLL differs from original')
        decoder,cache,_=load_tokenizer_run(meta['tokenizer_run'],torch.device('cuda'))
        if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256']:raise ValueError('GPS decoder changed')
        rows=corpus['validation'][:base['generation_samples']]
        with open(source/'generated.pkl','rb') as f:old=pickle.load(f)
        if [r['index'] for r in rows]!=[r['index'] for r in old]:raise ValueError('Reference trip order differs')
        identity=out/'identity_check';identity.mkdir()
        generate(model,tokenizer,rows[:2],ids,meta,base,identity,decoder,cache)
        with open(identity/'generated.pkl','rb') as f:new=pickle.load(f)
        if [r['generated_text'] for r in new]!=[r['generated_text'] for r in old[:2]]:
            raise ValueError('Reloaded identity generation differs from original first two samples')
        changed,donors=shuffle_conditions(rows)
        dump_json(out/'donor_positions.json',donors)
        generation=generate(model,tokenizer,changed,ids,meta,base,out,decoder,cache)
        with open(out/'generated.pkl','rb') as f:shuffled=pickle.load(f)
        text_change=float(np.mean([a['generated_text']!=b['generated_text'] for a,b in zip(old,shuffled,strict=True)]))
        e0=generation_error(original['generation']);e1=generation_error(generation)
        result=dict(generation=generation,reference_generation=original['generation'],reload_nll=check_nll,
            original_nll=original['validation'],identity_first2_exact_match=True,
            changed_text_fraction=text_change,donor_positions_sha256=sha256(out/'donor_positions.json'),
            conditions_changed_fraction=float(np.mean([a['condition']!=b['condition'] for a,b in zip(rows,changed,strict=True)])),
            trip_type_changed_fraction=float(np.mean([a['condition']['trip_type']!=b['condition']['trip_type'] for a,b in zip(rows,changed,strict=True)])),
            generation_error_original=e0,generation_error_shuffled=e1,generation_error_relative_increase=(e1-e0)/max(e0,1e-6),
            elapsed_seconds=time.monotonic()-started,peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,
            scope='Frozen within-city joint metadata intervention, not route shuffle; marginal metrics do not establish condition satisfaction or linguistic reasoning')
        dump_json(out/'metrics.json',result);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=result['elapsed_seconds']))
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(json.loads(Path(a.config).read_text()))
