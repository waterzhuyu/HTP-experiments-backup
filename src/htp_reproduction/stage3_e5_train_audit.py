"""Complete TRAIN E5 rule-boundary/cost preparation; no model fitting or quality."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_native_data import NativeStage2Dataset
from .stage2_segments import road_blocks
from .stage2_text import build_shared_tokenizer
from .stage3_e5 import E5Rule, observed_motion, refine_road_blocks


SOURCES = ['src/htp_reproduction/'+x+'.py' for x in ['stage3_e5_train_audit','stage3_e5',
    'stage2_native_data','stage2_segments','stage2_codec','stage2_text','h1_sources',
    'h1_probes','common']] + ['uv.lock','configs/stage3_e5_rules.json']
COUNTS = {'chengdu':516534,'porto':513770}


def stats(x):
    x=np.asarray(x)
    return dict(sum=float(x.sum()),mean=float(x.mean()),min=float(x.min()),max=float(x.max()),
                quantiles={str(q):float(np.quantile(x,q)) for q in [.5,.9,.95,.99]})


def execute(args, record):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('This CPU audit requires CUDA_VISIBLE_DEVICES empty')
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/'configs/stage3_e5_rules.json').read_text())
    rules={name:E5Rule(**x) for name,x in cfg['rules'].items()}
    dataset=NativeStage2Dataset(ROOT/f'artifacts/stage2_native/{args.city}_20261114_attempt1',
        'train',view='full_native',ambiguity_policy='earliest')
    source=dataset.source
    if len(dataset)!=COUNTS[args.city]:raise ValueError('Complete frozen TRAIN required')
    tokenizer,vocab=build_shared_tokenizer(args.model,source['cfg']['num_roads'])
    # Every symbol in this grammar is an atomic added token. Verify adjacency
    # over the whole shared alphabet, not only one assumed code-zero spelling.
    symbols=vocab['added_tokens']
    expected=[tokenizer.convert_tokens_to_ids(s) for s in symbols]
    if tokenizer.encode(''.join(symbols),add_special_tokens=False)!=expected:
        raise ValueError('Concatenated shared symbols are not independently atomic')
    if len(tokenizer.encode('<|im_end|>',add_special_tokens=False))!=1:
        raise ValueError('EOS is not atomic')
    base=Path(args.model)
    base_sha={str(p.resolve()):sha256(p) for p in base.iterdir() if p.suffix in {'.json','.txt','.model'}}
    cache=ROOT/f'artifacts/stage2_native/{args.city}_20261114_attempt1'
    cache_record=json.loads((cache/'run.json').read_text())
    extra_sha={str(cache/'run.json'):sha256(cache/'run.json')}
    extra_sha.update({str(cache/k):v for k,v in cache_record['output_sha256'].items()})
    variants=['road_only','fixed8_road',*rules]
    n=len(dataset); size=len(variants)
    arrays={'traj_ids':np.zeros(n,dtype=np.int64),'observed_points':np.zeros(n,dtype=np.int32),
            'distance_m':np.zeros(n),'zero_dt':np.zeros(n,dtype=np.int32),
            'rq_tuples':np.zeros((n,size),dtype=np.int32),'target_tokens':np.zeros((n,size),dtype=np.int32),
            'candidate_events':np.zeros((n,len(rules)),dtype=np.int32),
            'accepted_events':np.zeros((n,len(rules)),dtype=np.int32)}
    record.update(full_train_population=n,variants=variants,rule_config=cfg,
        full_train_only=True,source_sha256=source['evidence'].hashes,
        cache_sha256=extra_sha,tokenizer_sha256=base_sha,
        alphabet_adjacency_verified=len(symbols),
        token_formula='3 + 2*road_occurrences + empty_roads + 5*nonempty_blocks; includes traj/end/EOS, every atomic RQ code and duration',
        point_count_policy='All observations retained; no minimum-size trip filter; zero-dt speed unknown and retained',
        geometry='Original observed native lon/lat, haversine radius6371008.8m; actual timestamp seconds',
        time_policy='Point i owns incoming interval, point0 owns zero; cuts use only observations<=i',
        model_execution='none; no RQ/LLM forward, loss, optimizer, reconstruction or learned-boundary fitting',
        actual_budget_matched=False,formal_hypothesis_result=False,source_split_use='Only full TRAIN samples scanned; VAL/TEST hashes authenticated as source provenance, no metrics/tuning there')
    dump_json(args.output/'run.json',record)
    for index in range(n):
        row=dataset[index];r=row['record'];t=r['time_seq'];occ=row['occurrence']
        base_blocks=road_blocks(r['path'],occ,t,variant='E3-c')
        motion=observed_motion(r['gps_seq'],t)
        native_count=sum(b.count>0 for b in base_blocks)
        fixed8_count=sum((b.count+7)//8 for b in base_blocks)
        counts=[native_count,fixed8_count]
        for j,rule in enumerate(rules.values()):
            blocks,events=refine_road_blocks(base_blocks,t,motion['incoming_speed_mps'],rule=rule)
            count=sum(b.count>0 for b in blocks)
            accepted=sum(e['accepted'] for e in events)
            if count!=native_count+accepted:raise ValueError('Boundary count mismatch')
            if sum(b.count for b in blocks)!=len(t):raise ValueError('Point coverage lost')
            arrays['candidate_events'][index,j]=len(events)
            arrays['accepted_events'][index,j]=accepted
            counts.append(count)
        arrays['traj_ids'][index]=r['traj_id']
        arrays['observed_points'][index]=len(t)
        arrays['distance_m'][index]=motion['interval_m'].sum()
        arrays['zero_dt'][index]=motion['zero_time_intervals']
        arrays['rq_tuples'][index]=counts
        arrays['target_tokens'][index]=3+2*len(r['path'])+sum(b.count==0 for b in base_blocks)+5*np.asarray(counts)
        if (index+1)%4096==0 or index+1==n:
            record['processed_rows']=index+1
            dump_json(args.output/'run.json',record)
            print(json.dumps(dict(processed_rows=index+1,full_train=n)),flush=True)
    if not np.array_equal(np.sort(arrays['traj_ids']),source['ids']['train']):
        raise ValueError('Lost/duplicate full TRAIN identity')
    np.savez_compressed(args.output/'train_layout_costs.npz',**arrays)
    total_km=float(arrays['distance_m'].sum()/1000)
    if total_km<=0:raise ValueError('Nonpositive total TRAIN distance')
    record['summary']={}
    for j,name in enumerate(variants):
        record['summary'][name]=dict(rq_tuples=stats(arrays['rq_tuples'][:,j]),
            target_tokens=stats(arrays['target_tokens'][:,j]),
            corpus_tokens_per_km=float(arrays['target_tokens'][:,j].sum()/total_km),
            target_ratio_to_road_only=float(arrays['target_tokens'][:,j].sum()/arrays['target_tokens'][:,0].sum()),
            trips_equal_road_only=int(np.count_nonzero(arrays['target_tokens'][:,j]==arrays['target_tokens'][:,0])),
            added_blocks=int((arrays['rq_tuples'][:,j]-arrays['rq_tuples'][:,0]).sum()))
    record.update(full_unique_coverage=n,zero_dt_intervals=int(arrays['zero_dt'].sum()),
        zero_distance_trips=int(np.count_nonzero(arrays['distance_m']==0)),
        total_observed_points=int(arrays['observed_points'].sum()),total_distance_km=total_km,
        output_sha256={'train_layout_costs.npz':sha256(args.output/'train_layout_costs.npz')},
        limitation='Cost/boundary preparation only. Strict refinement increases code count; no fabricated equal-budget improvement, distortion, codebook utilization, E5 gate, learned-boundary release or phase2 winner selection.')
    source['evidence'].recheck()
    for file,digest in {**base_sha,**extra_sha}.items():
        if sha256(file)!=digest:raise ValueError('Audit source changed: '+file)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--city',choices=list(COUNTS),required=True)
    p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();git=revision();args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    record=dict(experiment_id=args.output.name,kind='stage3_e5_full_train_rule_cost_preparation',
        status='running',city=args.city,seed=42,device='cpu',gpu_hours=0,git_revision=git,
        started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={x:sha256(ROOT/x) for x in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage3_e5_train_audit',
                 '--city',args.city,'--model',args.model,'--output',str(args.output)])
    dump_json(args.output/'run.json',record)
    try:
        execute(args,record)
        for file,digest in record['source_code_sha256'].items():
            if sha256(ROOT/file)!=digest:raise ValueError('Audit code changed: '+file)
        record['status']='completed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':main()
