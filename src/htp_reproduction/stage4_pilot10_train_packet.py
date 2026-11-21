"""Package exact scheduled H4 TRAIN token rows for a standalone GPU-side reader."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_preflight import load_stage4_producer, read_pool
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS, SCHEDULE_DTYPE
from .stage4_pilot10_od_corpus import VARIANTS, artifact_for


def audited_plan(path, digest, evidence):
    path=owned(path)
    evidence.check(path/'run.json',digest)
    r=json.loads((path/'run.json').read_text())
    if (r.get('kind')!='stage4_pilot10_joint_schedule_preflight' or r.get('status')!='completed'
            or r.get('seed')!=42 or r.get('test_dispatch_allowed') is not False
            or r.get('variant') not in VARIANTS or tuple(r['task_order'])!=ALL_TASKS
            or set(r['arms'])!=set(ARMS) or r['sft_updates']!=0
            or set(r['output_sha256'])!={a+'.npy' for a in ARMS}):
        raise ValueError('Own verified seven-task schedule preflight required')
    module=ROOT/'src/htp_reproduction/stage4_pilot10_joint_preflight.py'
    verify_code(r,evidence,paths=code_paths(module))
    schedules={}
    for arm in ARMS:
        m=r['arms'][arm]
        f=path/(arm+'.npy')
        evidence.check(f,r['output_sha256'][f.name])
        arr=np.load(f,allow_pickle=False)
        if (arr.dtype!=SCHEDULE_DTYPE or arr.shape!=(m['epochs'],m['examples_per_epoch'])
                or np.any(arr['task_index']>=len(ALL_TASKS)) or np.any(arr['traj_id']<0)):
            raise ValueError('Invalid planned task indices')
        schedules[arm]=arr
    return r,schedules


def train_inventory(plan, evidence):
    city,variant=plan['city'],plan['variant']
    ref=plan['source_sha256']
    arm=variant.lower().replace('-','')
    u=artifact_for('checks',f'stage4_{city}_{arm}_pilot10_u_corpora_seed42_20261122_attempt1_verified.json')
    od=artifact_for('checks',f'stage4_{city}_{arm}_pilot10_od_corpus_seed42_20261122_attempt1_verified.json')
    ur,up=load_stage4_producer(u,ref[str(u)],'stage4_pilot10_understanding_corpora_verification',city,variant,evidence)
    odr,op=load_stage4_producer(od,ref[str(od)],'stage4_pilot10_od_corpus_verification',city,variant,evidence)
    stem=f'stage2_{city}_{arm}_pilot10_given_route_corpus'
    gp_path=artifact_for('checks',stem+'_terminal_seed42_attempt1.json')
    evidence.check(gp_path,ref[str(gp_path)])
    gp=evidence.record(gp_path)
    fields=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',city=city,variant=variant,
               seed=42,task='given_route',test_dispatch_allowed=False)
    if any(gp.get(k)!=v for k,v in fields.items()):
        raise ValueError('Own verified given-route source required')
    base=owned(gp['corpus'])
    evidence.check(base/'run.json',gp['source_run_sha256'])
    gr=json.loads((base/'run.json').read_text())
    if (not (gr['counts']==ur['counts']==odr['counts'])
            or not (gr['population_manifest']==ur['population_manifest']==odr['population_manifest'])
            or gr['counts']['train']!=plan['train_selected_trips']):
        raise ValueError('Task pool population changed')
    feeds={'given_route':(gr['splits']['train'],gp['verified_artifact_sha256'],'samples'),
           'origin_destination':(odr['splits']['train'],op['source_sha256'],'samples')}
    for task,scope in ur['splits']['train'].items():
        feeds[task]=(scope,up['source_sha256'],'eligible')
    manifest=owned(gr['population_manifest'])
    canonical=manifest/'train_traj_ids.npy'
    evidence.check(canonical,ref[str(canonical)])
    return feeds,base,gr,gp,np.load(canonical,allow_pickle=False)


def write_packet_task(out, task, wanted, shards, available, proof, canonical, capacity, size, eos, ev):
    ids,cost=read_pool(shards,available,proof,ev)
    idx=np.searchsorted(ids,wanted)
    if (len(wanted)==0 or np.any(idx>=len(ids)) or not np.array_equal(ids[idx],wanted)
            or not np.isin(wanted,canonical).all()):
        raise ValueError('A scheduled ID is not its eligible task row')
    expected=cost[idx]
    if np.any(expected[:,0]<1) or np.any(expected[:,1]<=expected[:,0]) or np.any(expected[:,1]>capacity):
        raise ValueError('Unsupported target or context length')
    dest=out/task
    dest.mkdir()
    offsets=np.r_[0,np.cumsum(expected[:,1],dtype='<i8')]
    prefixes=expected[:,1]-expected[:,0]
    for name,value in [('ids',wanted),('offsets',offsets),('prefix_tokens',prefixes)]:
        with (dest/(name+'.npy')).open('xb') as f:
            np.save(f,value.astype('<i8'),allow_pickle=False)
    tokens=np.lib.format.open_memmap(dest/'input_ids.npy',mode='w+',dtype='<i4',shape=(int(offsets[-1]),))
    seen=np.zeros(len(wanted),dtype=bool)
    for shard in shards:
        p=owned(shard['path'])
        ev.check(p,shard['sha256'])
        table=pq.read_table(p,columns=['traj_id','prefix_tokens','target_tokens','input_ids'])
        file_ids=table['traj_id'].to_numpy()
        choose=np.flatnonzero(np.isin(file_ids,wanted))
        chosen=table.take(choose).to_pylist()
        indices=np.searchsorted(wanted,file_ids[choose])
        for row,i in zip(chosen,indices,strict=True):
            data=np.asarray(row['input_ids'])
            if (seen[i] or data.ndim!=1 or data.dtype.kind not in 'iu' or np.any(data<0) or np.any(data>=size)
                    or len(data)!=expected[i,1] or row['prefix_tokens']!=prefixes[i]
                    or row['target_tokens']!=expected[i,0] or int(data[-1])!=eos):
                raise ValueError('Replay token boundary or source identity changed')
            tokens[offsets[i]:offsets[i+1]]=data
            seen[i]=True
    if not np.all(seen):
        raise ValueError('Missing scheduled source tokens')
    tokens.flush()
    return dict(available=available,packaged=len(wanted),context_tokens=int(offsets[-1]),
                target_tokens=int(expected[:,0].sum()))


def execute(a,out,r):
    evidence=Evidence()
    plan,schedules=audited_plan(a.plan,a.plan_sha256,evidence)
    inventory,base,gr,gp,canonical=train_inventory(plan,evidence)
    tbase=base/'tokenizer'
    config={n:h for n,h in gr['output_sha256'].items() if n.startswith('tokenizer/')}
    if (not config or set(config)!={str(p.relative_to(base)) for p in tbase.iterdir() if p.is_file()}):
        raise ValueError('Verified training tokenizer file inventory differs')
    for name,h in {**config,'shared_vocabulary.json':gr['output_sha256']['shared_vocabulary.json']}.items():
        src=base/name
        if gp['verified_artifact_sha256'].get(str(src.resolve()))!=h:
            raise ValueError('Tokenizer artifact missing from original terminal')
        evidence.check(src,h)
        dest=out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        if sha256(dest)!=h:
            raise ValueError('Copied tokenizer differs')
    vocab=json.loads((out/'shared_vocabulary.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(out/'tokenizer',local_files_only=True,trust_remote_code=False)
    if (len(tokenizer)!=vocab['vocabulary_size'] or tokenizer.convert_tokens_to_ids(vocab['added_tokens'])!=vocab['added_ids']
            or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None):
        raise ValueError('Fixed Qwen tokenizer IDs or padding differ')
    r.update(city=plan['city'],variant=plan['variant'],task_order=list(ALL_TASKS),arms=plan['arms'],
             source_plan=str(owned(a.plan)),source_plan_sha256=a.plan_sha256,num_roads=gr['num_roads'],
             context_capacity=gr['context_capacity'],vocabulary_size=len(tokenizer),eos_token_id=tokenizer.eos_token_id,
             pad_token_id=tokenizer.pad_token_id,training_packets={})
    for index,task in enumerate(ALL_TASKS):
        wanted=np.unique(np.concatenate([arr['traj_id'][arr['task_index']==index] for arr in schedules.values()]))
        scope,proof,key=inventory[task]
        if scope['status']!='completed':
            raise ValueError('Incomplete declared task pool')
        achieved=write_packet_task(out,task,wanted,scope['shards'],scope[key],proof,canonical,gr['context_capacity'],
                                   len(tokenizer),tokenizer.eos_token_id,evidence)
        r['training_packets'][task]=achieved
        dump_json(out/'run.json',r)
        print(json.dumps(dict(task=task,**achieved)),flush=True)
    loc=out/'schedule'
    loc.mkdir()
    for arm,arr in schedules.items():
        with (loc/(arm+'.npy')).open('xb') as f:
            np.save(f,arr,allow_pickle=False)
    evidence.recheck()
    r.update(source_sha256=evidence.hashes,output_sha256={str(p.relative_to(out)):sha256(p)
               for p in out.rglob('*') if p.is_file() and p!=out/'run.json'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Training token packaging is CPU only')
    git,out=revision(),owned(a.output)
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    r=dict(kind='stage4_pilot10_train_packet',status='running',seed=42,gpu_hours=0,test_dispatch_allowed=False,
           only_train=True,git_revision=git,source_code_sha256=hashes,
           started_utc=datetime.now(timezone.utc).isoformat(),
           layout='MMAP per task with canonical IDs, flat int32 token IDs, offsets, assistant boundary; no text or VAL rows.',
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        execute(a,out,r)
        if any(sha256(ROOT/f)!=h for f,h in hashes.items()):
            raise ValueError('Packaging source modified')
        r['status']='completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(out/'run.json',r)


if __name__=='__main__':
    main()
