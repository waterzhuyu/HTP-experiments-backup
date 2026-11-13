"""Compare every real TRAIN SFT context with the earlier length-only audit."""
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
from transformers import AutoTokenizer

from .common import dump_json, revision, sha256
from .context_audit import training_text, get_special_tokens


def run(args):
    rev=revision();started=time.monotonic();output=Path(args.output).resolve()
    if output.exists():raise FileExistsError(output)
    corpus=Path(args.corpus).resolve();audit=Path(args.audit).resolve()
    result=dict(status='running',analysis_revision=rev,device='cpu',gpu_hours=0,
        corpus=str(corpus),audit=str(audit),started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','TOKENIZERS_PARALLELISM']},
        scope='All real TRAIN contexts and answer lengths, aligned by trip ID; no model fitting, generation, or VAL/TEST-based decisions.')
    try:
        c=json.loads((corpus/'run.json').read_text());a=json.loads((audit/'run.json').read_text())
        if c['status']!='completed' or a['status']!='completed':raise ValueError('Inputs must be complete')
        if c['kind']!='official_frozen_corpus' or c['smoke_rows']:
            raise ValueError('Requires full real frozen corpus')
        if a['kind']!='official_training_context_audit' or c['city']!=a['city']:
            raise ValueError('Audit kind or city mismatch')
        frame_path=corpus/'llm_train_traj.parquet';array_path=audit/'context_lengths.npz'
        if sha256(frame_path)!=c['splits']['train']['parquet_sha256']:
            raise ValueError('Corpus TRAIN parquet changed')
        if sha256(array_path)!=a['length_array_sha256']:raise ValueError('Audit arrays changed')
        data=Path(c['config']['data_dir'])/c['city']
        if sha256(data/'train_index.npy')!=a['train_index_sha256']:
            raise ValueError('TRAIN split differs from audit')
        frame=pd.read_parquet(frame_path,columns=['traj_id','desc','answer'])
        arrays=np.load(array_path)
        audit_ids=arrays['traj_ids']
        if frame.traj_id.duplicated().any() or len(np.unique(audit_ids))!=len(audit_ids):
            raise ValueError('Duplicate TRAIN trip IDs')
        if len(frame)!=a['samples'] or set(frame.traj_id)!=set(audit_ids):
            raise ValueError('TRAIN ID coverage differs')
        expected=pd.DataFrame(dict(traj_id=audit_ids,sequence_lengths=arrays['sequence_lengths'],
            target_lengths=arrays['target_lengths'])).set_index('traj_id').loc[frame.traj_id]
        base=Path(a['base_model'])
        for name,digest in a['base_tokenizer_files_sha256'].items():
            if sha256(base/name)!=digest:raise ValueError('Base tokenizer files changed')
        tokenizer=AutoTokenizer.from_pretrained(base);tokenizer.pad_token=tokenizer.eos_token
        special=get_special_tokens(c['config'])
        if tokenizer.add_special_tokens({'additional_special_tokens':special})!=len(special):
            raise ValueError('Special vocabulary changed')
        if len(tokenizer)!=a['vocabulary_size']:raise ValueError('Vocabulary size differs')
        encoded=tokenizer(special,add_special_tokens=False)['input_ids']
        if any(ids!=[tokenizer.convert_tokens_to_ids(word)] for ids,word in zip(encoded,special,strict=True)):
            raise ValueError('Non-atomic special token')
        context_mismatches=0;target_mismatches=0;max_context=0
        for start in range(0,len(frame),2048):
            chunk=frame.iloc[start:start+2048]
            texts=[training_text(row.desc,row.answer) for row in chunk.itertuples()]
            actual=np.asarray(list(map(len,tokenizer(texts,padding=False,truncation=False,add_special_tokens=True)['input_ids'])))
            targets=np.asarray(list(map(len,tokenizer([x+'<|im_end|>' for x in chunk.answer],add_special_tokens=False)['input_ids'])))
            reference=expected.iloc[start:start+len(chunk)]
            context_mismatches+=int(np.count_nonzero(actual!=reference.sequence_lengths.to_numpy()))
            target_mismatches+=int(np.count_nonzero(targets!=reference.target_lengths.to_numpy()))
            max_context=max(max_context,int(actual.max()))
            if start%(2048*32)==0:print(json.dumps(dict(checked=start+len(chunk),total=len(frame))),flush=True)
        result.update(city=c['city'],samples=len(frame),context_mismatches=context_mismatches,
            target_mismatches=target_mismatches,max_context=max_context,vocabulary_size=len(tokenizer),
            corpus_revision=c['git_revision'],audit_revision=a['git_revision'],
            source_sha256={str(p):sha256(p) for p in [frame_path,array_path,corpus/'run.json',audit/'run.json',Path(__file__)]})
        if context_mismatches or target_mismatches:raise ValueError('Real SFT lengths differ from audit')
        result['status']='passed'
        result['conclusion']='Every real TRAIN context and answer length equals the audit after trip-ID alignment. This validates lengths only, not GPU fit or model quality.'
    except BaseException:
        result['status']='failed';result['error']=traceback.format_exc();raise
    finally:
        result['elapsed_seconds']=time.monotonic()-started;dump_json(output,result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True)
    p.add_argument('--audit',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
