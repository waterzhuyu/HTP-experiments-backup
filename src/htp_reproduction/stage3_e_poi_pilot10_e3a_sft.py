"""Train a matched Porto E3-a POI arm and export a physically prompt-only VAL packet."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import PortableTrainDataset, preflight
from .stage2_pilot10_sft_data import training_token_accounting
from .stage2_sft_core import CONFIG
from .stage2_sft_run import index_digest, update_budget
from .stage2_text import shared_special_tokens
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e_poi_pilot10_e3a_pairs as pairs
from .stage3_e_poi_pilot10_eval import public_requests
from .stage3_e_poi_pilot10_pairs import added_symbols, bound_read, utcnow
from .stage3_e_poi_pilot10_sft import source_file
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_style_pilot10_sft import CONTRACT, fit

KIND = 'stage3_porto_e_poi_pilot10_e3a_sft'
VAL_SCHEMA = pa.schema([
    ('traj_id',pa.int64()),('prefix_tokens',pa.int32()),('match_status',pa.string()),
    ('prefix',pa.list_(pa.int32())),('given_route',pa.list_(pa.int32())),
])


def read_corpus(a,e):
    c=bound_read(a.corpus/'run.json',a.corpus_sha256,e)
    expected=dict(city=pairs.CITY,variant=pairs.VARIANT,seed=pairs.SEED,data_fraction=.1,test_dispatch_allowed=False)
    pairs.require(c,dict(expected,kind=pairs.PAIR_KIND,status='completed',population_policy=POLICY))
    receipt=bound_read(a.verification,a.verification_sha256,e)
    pairs.require(receipt,dict(expected,kind=pairs.VERIFY_KIND,status='passed',checked_corpus=str(a.corpus),
                               checked_run_sha256=a.corpus_sha256))
    verify_code(receipt,e,paths=pairs.sources())
    for name,digest in c['output_sha256'].items():
        if name.startswith('tokenizer/') or name=='shared_vocabulary.json':
            f=a.corpus/name
            if receipt['source_sha256'].get(str(f))!=digest:
                raise ValueError('Tokenizer files must belong to the exact verified corpus')
            e.check(f,digest)
    tokenizer=AutoTokenizer.from_pretrained(a.corpus/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocab=e.record(a.corpus/'shared_vocabulary.json')
    symbols=shared_special_tokens(c['num_roads'])+added_symbols()
    if (vocab['added_tokens']!=symbols or vocab['added_ids']!=tokenizer.convert_tokens_to_ids(symbols)
            or len(tokenizer)!=vocab['vocabulary_size'] or len(tokenizer)!=c['vocab_size']
            or tokenizer.eos_token_id!=151645 or tokenizer.pad_token_id!=tokenizer.eos_token_id):
        raise ValueError('Verified E3-a and shared POI vocabulary differ')
    return c,receipt,tokenizer,vocab


def inputs(a,e,r):
    c,receipt,tokenizer,vocab=read_corpus(a,e)
    run=c['results'][a.task]['train']
    summary=run['summary']
    stats=receipt['checked'][a.task+'/train']
    refs=run['arms'][a.arm]['shards']
    ids=[]
    for f in refs:
        path,digest=source_file(f['path'],a.corpus,c['output_sha256'],e)
        if digest!=f['sha256'] or digest!=receipt['source_sha256'][str(path)]:
            raise ValueError('Eligible TRAIN tokens are outside the verified pair')
        ids.append(pq.read_table(path,columns=['traj_id'])['traj_id'].to_numpy())
    ids=np.concatenate(ids).astype(np.int64,copy=False)
    if (len(ids)!=summary['eligible'] or np.any(np.diff(ids)<=0) or stats['rows']!=summary['requested']
            or stats['target_tokens']!=summary['per_arm_total_supervised_tokens']):
        raise ValueError('Eligible TRAIN identities, coverage or verified token totals differ')
    reader=SimpleNamespace(record={'splits':{'train':{'shards':refs}}},evidence=e)
    dataset=PortableTrainDataset(reader,ids)
    arity='given_route' if a.task=='given_route' else 'destination'
    accounting=training_token_accounting(dataset,arity)
    if accounting['per_epoch_supervised_tokens']!=stats['target_tokens']:
        raise ValueError('Actual eligible TRAIN label accounting differs')
    r.update(config=CONFIG.copy(),budget=update_budget(len(dataset)),data_order=dataset.order_evidence,
             eligible_train_ids_sha256=index_digest(ids),training_token_accounting=accounting,
             paired_layout_and_answer_sha256=summary['paired_layout_and_answer_sha256'],
             eligible_train_rows=len(dataset),requested_train_rows=summary['requested'],
             base_model_files_sha256=bind_base(e),vocabulary_size=len(tokenizer))
    preflight(a,r,reader,dataset,tokenizer)
    return (dataset,tokenizer,vocab),(c,receipt)


def blind_val(a,e,r,c,receipt):
    ids_file=owned(c['population'])/'validation_traj_ids.npy'
    e.check(ids_file,c['source_sha256'][str(ids_file)])
    ids=np.load(ids_file,allow_pickle=False)
    requests=public_requests(a,c,receipt,ids,e)
    fields=VAL_SCHEMA.names
    clean=[dict({key:q[key] for key in fields if key!='given_route'},
                given_route=q.get('given_route')) for q in requests]
    layout=hashlib.sha256()
    tokens=hashlib.sha256()
    for q in clean:
        layout.update(np.asarray([q['traj_id'],q['prefix_tokens']],dtype='<i8').tobytes())
        tokens.update(np.asarray(q['prefix'],dtype='<i4').tobytes())
    output=a.output/'public_val.parquet'
    pq.write_table(pa.Table.from_pylist(clean,schema=VAL_SCHEMA),output,compression='zstd')
    r.update(val_requests=len(clean),val_support_count=sum(q['has_label'] for q in requests),
             val_prefix_tokens=sum(q['prefix_tokens'] for q in clean),val_max_prefix=max(q['prefix_tokens'] for q in clean),
             val_layout_sha256=layout.hexdigest(),val_prompt_tokens_sha256=tokens.hexdigest(),
             blind_val_sha256=sha256(output),blind_val_file=str(output),labels_in_blind_packet=False)


def require_engineering(a,e,r):
    folder=owned(a.engineering_run)
    path=folder/'run.json'
    tested=e.record(path)
    pairs.require(tested,dict(kind=KIND,status='completed',mode='engineering',gpu=a.gpu,output=str(folder),host=r['host']))
    if (tested['checkpoint_replay']['passed'] is not True or
            any(tested[k]!=r[k] for k in CONTRACT)):
        raise ValueError('A same-card, same-host matching engineering replay is required')
    verify_code(tested,e,paths=code_paths(__file__))
    r['engineering_run_sha256']=e.hashes[str(path)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode',choices=('preflight','engineering','full'),required=True)
    cli.add_argument('--task',choices=pairs.TASKS,required=True)
    cli.add_argument('--arm',choices=pairs.ARMS,required=True)
    cli.add_argument('--gpu',type=int)
    for name in ('corpus','verification','output','engineering-run'):
        cli.add_argument('--'+name,type=Path,required=name!='engineering-run')
    for name in ('corpus','verification'):
        cli.add_argument('--'+name+'-sha256',required=True)
    a=cli.parse_args()
    cpu=a.mode=='preflight'
    if (cpu!=(a.gpu is None) or (not cpu and a.gpu<0)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=('' if cpu else str(a.gpu))
            or (a.mode=='full')!=(a.engineering_run is not None)):
        cli.error('Explicit CUDA visibility and matching full-run engineering receipt required')
    a.corpus,a.verification,a.output=map(owned,(a.corpus,a.verification,a.output))
    torch.set_num_threads(1 if cpu else 2)
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    e=Evidence()
    r=dict(kind=KIND,status='running',mode=a.mode,task=a.task,arm=a.arm,city=pairs.CITY,variant=pairs.VARIANT,
           seed=pairs.SEED,data_fraction=.1,population_policy=POLICY,test_dispatch_allowed=False,gpu=a.gpu,
           host=os.uname().nodename,sdpa_backend='math',git_revision=revision(),source_code_sha256=hashes,
           corpus=str(a.corpus),corpus_sha256=a.corpus_sha256,verification=str(a.verification),
           verification_sha256=a.verification_sha256,output=str(a.output),started_utc=utcnow(),
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    try:
        data,(corpus,receipt)=inputs(a,e,r)
        if cpu:
            blind_val(a,e,r,corpus,receipt)
        else:
            if a.mode=='full':
                require_engineering(a,e,r)
            with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH):
                fit(a,r,data)
        e.recheck()
        if any(sha256(ROOT/name)!=value for name,value in hashes.items()):
            raise ValueError('Pinned E3-a POI SFT source changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock=r.pop('_gpu_clock',None)
        r.update(finished_utc=utcnow(),gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
