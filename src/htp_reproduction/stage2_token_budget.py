"""Full-TRAIN E3 textual cost audit with the actual shared Qwen tokenizer.

E3-a uses its authenticated real corpus. E3-b/c code0 placeholders prove text
length only after every symbol is verified atomic; they are never SFT examples.
No RQ/LLM forward, generation, fitting, VAL/TEST scan, or GPU allocation occurs.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT,dump_json,revision,sha256
from .stage2_native_data import NativeStage2Dataset
from .stage2_segments import road_blocks
from .stage2_codec import blocks_to_segments,serialize_segments
from .stage2_text import (assistant_prefix,build_shared_tokenizer,given_route_prompt,length_bits)


SOURCES=['src/htp_reproduction/'+name+'.py' for name in ['stage2_token_budget','stage2_text',
    'stage2_native_data','stage2_segments','stage2_codec','h1_sources','common']]+['uv.lock']
VARIANTS=('E3-a','E3-b','E3-c')


def placeholder_interleaving(record,occurrence,variant,num_roads):
    blocks=road_blocks(record['path'],occurrence,record['time_seq'],variant=variant)
    count=sum(b.count>0 for b in blocks)
    text=serialize_segments(blocks_to_segments(blocks,np.zeros((count,4),dtype=np.int64),
        variant=variant,num_roads=num_roads),variant=variant,num_roads=num_roads)
    empty=sum(b.count==0 for b in blocks)
    symbols=2+2*len(record['path'])+empty+5*count
    return text,symbols,count,empty


def statistics(values):
    a=np.asarray(values)
    return dict(mean=float(a.mean()),min=int(a.min()),max=int(a.max()),
        quantiles={str(q):float(np.quantile(a,q)) for q in [.5,.9,.95,.99]})


def execute(args,output,r):
    dataset=NativeStage2Dataset(ROOT/f'artifacts/stage2_native/{args.city}_20261114_attempt1',
        'train',view='full_native',ambiguity_policy='earliest')
    source=dataset.source;num_roads=source['cfg']['num_roads']
    tokenizer,vocabulary=build_shared_tokenizer(args.model,num_roads)
    tokenizer.save_pretrained(output/'tokenizer')
    dump_json(output/'shared_vocabulary.json',vocabulary)
    base=Path(args.model).resolve()
    base_hashes={p.name:sha256(p) for p in base.iterdir() if p.suffix in ['.json','.txt','.model']}
    data_path=source['corpus']/'llm_train_traj.parquet'
    source['evidence'].check(data_path,source['cr']['splits']['train']['parquet_sha256'])
    frame=pd.read_parquet(data_path,columns=['traj_id','desc','answer'])
    ids=frame.traj_id.to_numpy();expected=source['ids']['train']
    if not np.array_equal(ids,expected):raise ValueError('Real legacy corpus is not sorted complete frozen TRAIN')
    desc=frame.desc.to_numpy();answers=frame.answer.to_numpy();n=len(dataset)
    if n!=source['counts']['train']:raise ValueError('Incomplete native TRAIN')
    context_capacity=int(json.loads((base/'config.json').read_text())['max_position_embeddings'])
    arrays={name:np.zeros(n,dtype=np.int64) for name in ['traj_ids','native_points','roads','prefix_tokens']}
    for variant in VARIANTS:
        for key in ['target_tokens','context_tokens','rq_tuples','empty_roads']:
            arrays[variant+'_'+key]=np.zeros(n,dtype=np.int64)
    r.update(samples=n,full_train_only=True,base_model=str(base),num_roads=num_roads,
        vocabulary={k:v for k,v in vocabulary.items() if k not in ['added_tokens','added_ids']},
        base_tokenizer_files_sha256=base_hashes,model_context_capacity=context_capacity,
        source_sha256=source['evidence'].hashes,batch_size=1024,
        ambiguity_policy='earliest, same as current full tokenizer training; native alternative retained in original cache',
        conditions='Exact original road/name/start/desired duration/road-length/cadence conditions; common final request and system across all E3',
        placeholders='E3-b/c zero RQ values are ephemeral length placeholders only. Every special symbol atomic; never save text or use as model training data',
        budget_policy='Report actual answer and complete context token costs. No padding, truncation, repeated outputs or equal max_new_tokens claimed as matched actual budget')
    dump_json(output/'run.json',r)
    eos=tokenizer.encode('<|im_end|>',add_special_tokens=False)
    if len(eos)!=1:raise ValueError('Expected atomic shared EOS')
    for start in range(0,n,1024):
        rows=[dataset[i] for i in range(start,min(start+1024,n))]
        trip_ids=np.array([x['record']['traj_id'] for x in rows]);positions=np.searchsorted(ids,trip_ids)
        if np.any(positions>=n) or not np.array_equal(ids[positions],trip_ids):raise ValueError('Missing native/legacy trip identity')
        prompts=[given_route_prompt(desc[i]) for i in positions];prefixes=[assistant_prefix(x) for x in prompts]
        pre=tokenizer(prefixes,padding=False,truncation=False,add_special_tokens=True)['input_ids']
        section=slice(start,start+len(rows));arrays['traj_ids'][section]=trip_ids
        arrays['native_points'][section]=[len(x['record']['gps_seq']) for x in rows]
        arrays['roads'][section]=[len(x['record']['path']) for x in rows]
        arrays['prefix_tokens'][section]=list(map(len,pre))
        for variant in VARIANTS:
            if variant=='E3-a':
                texts=[answers[i] for i in positions];counts=[]
                for row,text in zip(rows,texts,strict=True):
                    point_count=len(row['record']['gps_seq']);count=(point_count+7)//8
                    category=sum(b<<(2-i) for i,b in enumerate(length_bits(point_count)))
                    if text.count('<|p_begin|>')!=count or not text.startswith(f'<t_{category}>, '):
                        raise ValueError('Real legacy code count/parity differs from native GPS support')
                    counts.append(count)
                empty=[0]*len(rows);symbol_counts=None
            else:
                payload=[placeholder_interleaving(x['record'],x['occurrence'],variant,num_roads) for x in rows]
                texts=[x[0] for x in payload];symbol_counts=[x[1] for x in payload]
                counts=[x[2] for x in payload];empty=[x[3] for x in payload]
            targets=tokenizer([x+'<|im_end|>' for x in texts],padding=False,truncation=False,
                add_special_tokens=False)['input_ids']
            whole=tokenizer([p+t+'<|im_end|>' for p,t in zip(prefixes,texts,strict=True)],
                padding=False,truncation=False,add_special_tokens=True)['input_ids']
            if any(w!=p+t for w,p,t in zip(whole,pre,targets,strict=True)):
                raise ValueError('Actual tokenizer merged across constructed assistant boundary')
            if symbol_counts is not None and any(len(t)!=s+1 for t,s in zip(targets,symbol_counts,strict=True)):
                raise ValueError('Interleaved atomic-symbol count proof failed')
            arrays[variant+'_target_tokens'][section]=list(map(len,targets))
            arrays[variant+'_context_tokens'][section]=list(map(len,whole))
            arrays[variant+'_rq_tuples'][section]=counts;arrays[variant+'_empty_roads'][section]=empty
        r['processed_rows']=start+len(rows)
        if start%(1024*16)==0:
            dump_json(output/'run.json',r);print(json.dumps(dict(processed_rows=r['processed_rows'],total=n)),flush=True)
    if not np.array_equal(np.sort(arrays['traj_ids']),expected):raise ValueError('Audit lost/duplicated a frozen TRAIN trip')
    np.savez_compressed(output/'lengths.npz',**arrays)
    r['variants']={}
    for variant in VARIANTS:
        target=arrays[variant+'_target_tokens'];context=arrays[variant+'_context_tokens']
        # Sequence-cost diagnostic, not measured GPU time or a FLOPs-equivalence claim.
        pairs=target*arrays['prefix_tokens']+target*(target+1)//2
        r['variants'][variant]=dict(target_tokens=statistics(target),context_tokens=statistics(context),
            rq_tuples=statistics(arrays[variant+'_rq_tuples']),empty_road_markers=statistics(arrays[variant+'_empty_roads']),
            target_ratio_to_e3a=float(target.sum()/arrays['E3-a_target_tokens'].sum()),
            context_ratio_to_e3a=float(context.sum()/arrays['E3-a_context_tokens'].sum()),
            decode_attention_pairs_mean=float(pairs.mean()),above_base_context_capacity=int(np.sum(context>context_capacity)))
    r.update(common_input_tokens=statistics(arrays['prefix_tokens']),native_points=statistics(arrays['native_points']),
        actual_budget_matched=False,formal_hypothesis_result=False,full_unique_coverage=n,
        output_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='run.json'},
        limitation='All full TRAIN lengths, not LLM training/generation or measured GPU inference cost. E3-b/c final real codes must verify these counts after training; no H2 quality conclusion.')
    source['evidence'].recheck()
    for name,digest in base_hashes.items():
        if sha256(base/name)!=digest:raise ValueError('Base tokenizer changed')


def main():
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    args=p.parse_args();git=revision();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    r=dict(experiment_id=output.name,kind='stage2_full_train_text_budget_audit',status='running',city=args.city,
        git_revision=git,seed=42,device='cpu',gpu_hours=0,started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_token_budget','--city',args.city,'--model',args.model,'--output',str(output)])
    dump_json(output/'run.json',r)
    try:
        execute(args,output,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Audit code changed: '+name)
        r['status']='completed'
    except BaseException as error:
        r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(output/'run.json',r)


if __name__=='__main__':main()
