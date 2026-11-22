"""Produce materialized preflight schedules from seven verified Stage4 task pools."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS, common_full_coverage_capacity, materialize
from .stage4_pilot10_od_corpus import VARIANTS, artifact_for


def load_stage4_producer(receipt, digest, kind, city, variant, ev):
    receipt=owned(receipt)
    ev.check(receipt,digest)
    t=ev.record(receipt)
    fields=dict(kind=kind,status='passed',city=city,variant=variant,seed=42)
    if any(t.get(k)!=v for k,v in fields.items()):
        raise ValueError('Task pool terminal receipt mismatch')
    folder=owned(t['source_run'])
    ev.check(folder/'run.json',t['source_run_sha256'])
    r=json.loads((folder/'run.json').read_text())
    if r['status']!='completed' or r.get('test_dispatch_allowed') is not False:
        raise ValueError('Only completed fixed pilot corpora are valid')
    return r,t


def read_pool(items, count, proof, ev):
    ids,cost=[],[]
    for shard in items:
        path=owned(shard['path'])
        h=shard['sha256']
        if proof.get(str(path))!=h:
            raise ValueError('Task-pool shard not included in its exact verification')
        ev.check(path,h)
        p=pq.read_table(path,columns=['traj_id','prefix_tokens','target_tokens']).to_pandas()
        if len(p)!=shard['rows']:
            raise ValueError('Observed SFT shard row count changed')
        ids.append(p['traj_id'].to_numpy())
        cost.append(np.stack((p['target_tokens'],p['target_tokens']+p['prefix_tokens']),axis=1))
    ids,cost=np.concatenate(ids),np.concatenate(cost)
    if len(ids)!=count:
        raise ValueError('Stage4 labeled row count differs')
    order=np.argsort(ids,kind='stable')
    return ids[order],cost[order]


def sources(a,ev):
    city,variant=a.city,a.variant
    u,up=load_stage4_producer(a.u_verification,a.u_verification_sha256,
        'stage4_pilot10_understanding_corpora_verification',city,variant,ev)
    od,op=load_stage4_producer(a.od_verification,a.od_verification_sha256,
        'stage4_pilot10_od_corpus_verification',city,variant,ev)
    stem=f"stage2_{city}_{variant.lower().replace('-', '')}_pilot10_given_route_corpus"
    check=artifact_for('checks',stem+'_terminal_seed42_attempt1.json')
    gp=ev.record(check)
    expected=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',city=city,variant=variant,
                  seed=42,task='given_route',test_dispatch_allowed=False)
    if any(gp.get(k)!=v for k,v in expected.items()):
        raise ValueError('Own given-route terminal required')
    g_path=owned(gp['corpus'])
    ev.check(g_path/'run.json',gp['source_run_sha256'])
    g=json.loads((g_path/'run.json').read_text())
    if not (g['counts']==od['counts']==u['counts'] and g['population_manifest']==od['population_manifest']==u['population_manifest']):
        raise ValueError('Task pools use different fixed selected populations')
    train=u['counts']['train']
    pools={}
    g_sources=(('given_route',g,gp['verified_artifact_sha256']),('origin_destination',od,op['source_sha256']))
    for key,record,proof in g_sources:
        scope=record['splits']['train']
        if scope['status']!='completed' or scope['samples']!=train:
            raise ValueError('Incomplete G-only population')
        pools[key]=read_pool(scope['shards'],train,proof,ev)
    for task,scope in u['splits']['train'].items():
        if scope['status']!='completed' or scope['requested']!=train or scope['eligible']!=up['splits']['train'][task]['eligible']:
            raise ValueError('Incomplete U-only population or changed label support')
        pools[task]=read_pool(scope['shards'],scope['eligible'],up['source_sha256'],ev)
    if set(pools)!=set(ALL_TASKS):
        raise ValueError('Exactly seven current H4 tasks required')
    manifest=owned(u['population_manifest'])
    ids_path=manifest/'train_traj_ids.npy'
    ev.check(ids_path,up['source_sha256'][str(ids_path.resolve())])
    ids=np.load(ids_path,allow_pickle=False)
    if len(ids)!=train or any(not np.isin(ids_task,ids).all() for ids_task,_ in pools.values()):
        raise ValueError('Pilot TRAIN task pool mixed in a foreign trip')
    return pools,train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',required=True,choices=('chengdu','porto'))
    p.add_argument('--variant',required=True,choices=VARIANTS)
    for key in ('u-verification','od-verification','output'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('u-verification-sha256','od-verification-sha256'):
        p.add_argument('--'+key,required=True)
    for key in ('examples-per-epoch','effective-batch','epochs'):
        p.add_argument('--'+key,type=int,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Schedule preflight runs on CPU')
    git,out=revision(),owned(a.output)
    ev=Evidence()
    pools,train=sources(a,ev)
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    out.mkdir(parents=True,exist_ok=False)
    arms,files={},{}
    for arm in ARMS:
        schedule,stats=materialize(pools,arm,a.examples_per_epoch,a.epochs,a.effective_batch)
        path=out/(arm+'.npy')
        with path.open('xb') as f:
            np.save(f,schedule,allow_pickle=False)
        arms[arm],files[path.name]=stats,sha256(path)
    ev.recheck()
    if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
        raise ValueError('Code changed while preparing the matched schedule')
    r=dict(kind='stage4_pilot10_joint_schedule_preflight',status='completed',city=a.city,variant=a.variant,
        git_revision=git,seed=42,task_order=list(ALL_TASKS),train_selected_trips=train,gpu_hours=0,
        full_unique_coverage_capacity_per_run=common_full_coverage_capacity(pools),arms=arms,
        coverage_rule='Deterministic nested per-task seed42 streams. No repeats before exhausting an eligible pool.',
        comparison_scope='Examples and optimizer-step plans match; actual target/context token costs are independently counted for each arm.',
        sft_updates=0,test_dispatch_allowed=False,content_hypothesis_result=False,source_sha256=ev.hashes,
        output_sha256=files,source_code_sha256=hashes,finished_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    print(json.dumps(dict(city=a.city,sha256=sha256(out/'run.json'),steps=next(iter(arms.values()))['planned_optimizer_steps'],
        target_tokens={k:v['target_tokens'] for k,v in arms.items()})),flush=True)


if __name__=='__main__':
    main()
