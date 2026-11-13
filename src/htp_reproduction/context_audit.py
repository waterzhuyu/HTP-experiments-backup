"""Exact TRAIN sequence-length audit; placeholder codes never become training data."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import yaml

from .common import ROOT, UPSTREAM, dump_json, revision, sha256, load_upstream
from .corpus import official_prompts_chunked

load_upstream()
from stage2_main import get_special_tokens


def placeholder_tokens(traj_id,point_count,road_seq):
    """Only code count/parity matter for text length; all codes are atomic tokens."""
    n=int(point_count);bits=[]
    if n<1:raise ValueError('Empty trip')
    for _ in range(3):bits.append(n%2);n=(n+1)//2
    category=sum(b<<(2-i) for i,b in enumerate(bits))
    return dict(traj_id=int(traj_id),len_type_token=f'<t_{category}>',
        latent_token=[['<a_0>','<b_0>','<c_0>','<d_0>'] for _ in range(n)],road_seq=list(map(int,road_seq)))


def training_text(desc,answer):
    # Byte-for-byte equality with vendor prepare_chat_dataset is tested.
    system='You are a professional spatial-temporal expert who needs to generate the possible sampling type and travel pattern for users based on their trip information.'
    return f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{desc}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>'


def run(args):
    rev=revision();started=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    data=(Path(args.data_dir)/args.city).resolve();base=Path(args.model).resolve()
    r=dict(experiment_id=args.experiment_id,kind='official_training_context_audit',status='running',
        git_revision=rev,city=args.city,device='cpu',gpu_hours=0,output=str(out),data=str(data),base_model=str(base),
        started_utc=datetime.now(timezone.utc).isoformat(),timezone=list(time.tzname),tz_env=os.environ.get('TZ'),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM','RAYON_NUM_THREADS']},
        seed_policy='No random sampling or model initialization; full frozen TRAIN, split_seed20261113.',
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        scope='All allowed TRAIN context lengths only. Placeholder code0 values are never encoded, fitted, generated, decoded, or saved as SFT corpus.')
    dump_json(out/'run.json',r)
    try:
        prep=json.loads((data/'run.json').read_text())
        if prep['status']!='completed':raise ValueError('Prepared data not completed')
        indices=np.load(data/'train_index.npy')
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','user_id','time','cpath','geometry'])
        rows=raw.iloc[indices].reset_index(drop=True);del raw
        if rows.traj_id.duplicated().any():raise ValueError('TRAIN trip IDs must be unique')
        rows['point_count']=[len(x) for x in rows.geometry]
        if any(n!=len(t) for n,t in zip(rows.point_count,rows.time,strict=True)):
            raise ValueError('Native GPS/time lengths differ')
        rows=rows.drop(columns='geometry');r['all_train_gps_time_lengths_match']=True
        config=yaml.safe_load((UPSTREAM/f'config/{args.city}/stage1_config.yaml').read_text())
        roads=pd.read_csv(data/'rn/edge_info.csv')
        # Official stage1_main fills this runtime field from the road graph;
        # it is intentionally absent from the source YAML.
        config['num_roads']=int(torch.load(data/'road_emb_128d.pt',map_location='cpu',weights_only=True).shape[0])
        if config['num_roads']!=len(roads):raise ValueError('Road embedding and graph sizes differ')
        tokenizer=AutoTokenizer.from_pretrained(base);tokenizer.pad_token=tokenizer.eos_token
        special=get_special_tokens(config);added=tokenizer.add_special_tokens({'additional_special_tokens':special})
        if added!=len(special):raise ValueError('Special vocabulary does not match fresh official base')
        enc=tokenizer(special,add_special_tokens=False)['input_ids']
        if any(ids!=[tokenizer.convert_tokens_to_ids(word)] for ids,word in zip(enc,special,strict=True)):
            raise ValueError('Placeholder length argument requires all special tokens to be atomic')
        r.update(samples=len(rows),vocabulary_size=len(tokenizer),special_tokens=len(special),
            all_special_tokens_atomic=True,train_index_sha256=sha256(data/'train_index.npy'),
            source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                [UPSTREAM/'stage2_main.py',UPSTREAM/'preprocess_stage3_data4llm.py',ROOT/'src/htp_reproduction/context_audit.py']},
            base_tokenizer_files_sha256={p.name:sha256(p) for p in base.iterdir() if p.suffix in ['.json','.model']})
        lengths=[];targets=[];trip_ids=[];point_counts=[]
        for start in range(0,len(rows),2048):
            chunk=rows.iloc[start:start+2048]
            tokens=[placeholder_tokens(x.traj_id,x.point_count,x.cpath) for x in chunk.itertuples()]
            frame=official_prompts_chunked(tokens,roads,chunk,args.city)
            texts=[training_text(x.desc,x.answer) for x in frame.itertuples()]
            batch=tokenizer(texts,padding=False,truncation=False,add_special_tokens=True)['input_ids']
            lengths.extend(map(len,batch))
            target=tokenizer([x+'<|im_end|>' for x in frame.answer],add_special_tokens=False)['input_ids']
            targets.extend(map(len,target));trip_ids.extend(frame.traj_id.tolist())
            point_counts.extend(len(x) for x in chunk.time)
            if start%(2048*16)==0:
                r['processed_rows']=len(lengths);dump_json(out/'run.json',r)
                print(json.dumps(dict(processed_rows=len(lengths),total_rows=len(rows))),flush=True)
        a=np.asarray(lengths,dtype=np.int32);t=np.asarray(targets,dtype=np.int32)
        if len(a)!=len(indices):raise ValueError('TRAIN context coverage mismatch')
        np.savez_compressed(out/'context_lengths.npz',train_row_positions=indices,traj_ids=np.asarray(trip_ids),
            sequence_lengths=a,target_lengths=t,point_counts=np.asarray(point_counts),
            longest64_train_positions=np.argsort(-a,kind='stable')[:64])
        r.update(status='completed',context_quantiles={str(q):float(np.quantile(a,q)) for q in [0,.5,.9,.95,.99,1]},
            context_mean=float(a.mean()),target_mean=float(t.mean()),max_target=int(t.max()),
            all_train_rows_audited=len(a),length_array_sha256=sha256(out/'context_lengths.npz'),
            fp32_logits_only_gib_at_max_context={str(b):b*int(a.max())*len(tokenizer)*4/2**30 for b in [1,2,4,8,16]},
            memory_note='Single FP32 logits tensor only, not peak training memory. Excludes gradients, activations, model, ZeRO buffers and optimizer. Actual GPU fit must be tested.',
            conclusion='Full TRAIN text-length audit; exact length follows native point count and atomic special tokens, not checkpoint values. No quality or Table1/H1-H4 result.')
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--data-dir',default='artifacts/data_v2')
    p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    run(p.parse_args())
