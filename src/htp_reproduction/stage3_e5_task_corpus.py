"""Full E5 given-route/destination task data from own authenticated codes.

Only tokenizer text processing is executed; no fitting, LLM or GPS decoding.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import SPLITS
from .stage2_destination_labels import load_destination_targets
from .stage2_task_corpus import (SOURCES as TASK_SOURCES, original_route, tokenize_rows,
    write_shard, summarize_lengths)
from .stage2_text import build_shared_tokenizer, given_route_prompt, destination_answer
from .stage3_e5 import E5Rule, parse_e5
from .stage3_e5_encode_run import SOURCES as ENCODE_SOURCES
from .stage3_e5_encoded_source import E5EncodedSource
from .stage3_e5_encoding import validate_encoded_row
from .stage3_e5_model_source import load_terminal_e5

SOURCES=sorted(set(TASK_SOURCES+ENCODE_SOURCES+[
    'src/htp_reproduction/stage3_e5_task_corpus.py',
    'src/htp_reproduction/stage3_e5_encoded_source.py']))
TASKS=('given_route','destination')


def given_route_rows(ids,descriptions,encoded,*,num_roads):
    if not encoded or len(ids)!=len(descriptions) or len(ids)!=len(encoded):
        raise ValueError('Complete aligned given-route actual-code rows required')
    rows=[]
    for trip,description,row in zip(ids,descriptions,encoded,strict=True):
        validate_encoded_row(row,view='full_native',num_roads=num_roads)
        if (isinstance(trip,(bool,np.bool_)) or not isinstance(trip,(int,np.integer))
                or row['traj_id']!=trip or row['route']!=original_route(description,num_roads)):
            raise ValueError('E5 trip/route differs from given public condition')
        rows.append(dict(traj_id=int(trip),prompt=given_route_prompt(description),
            answer=row['input_text'],match_status='full_native'))
    return rows


def destination_prompt(row,*,num_roads):
    validate_encoded_row(row,view='prefix80',num_roads=num_roads)
    # Exactly the Stage2 language; only the E5 representation differs.
    return ('Predict the destination road from the observed trajectory prefix.\nObserved trajectory: '
        +row['input_text']+'\nOutput one road token.')


def destination_rows(encoded,targets,*,num_roads):
    if not encoded:raise ValueError('Nonempty observed prefix rows required')
    # Complete every prompt BEFORE accessing any independently supplied target.
    prompts=[destination_prompt(row,num_roads=num_roads) for row in encoded]
    ids=np.asarray([row['traj_id'] for row in encoded],dtype=np.int64)
    target_ids=np.asarray(targets.traj_ids);roads=np.asarray(targets.road_ids)
    if (target_ids.ndim!=1 or not len(target_ids) or target_ids.dtype.kind not in 'iu'
            or np.any(target_ids<0) or np.any(target_ids[1:]<=target_ids[:-1])
            or roads.shape!=target_ids.shape or roads.dtype.kind not in 'iu'
            or np.any(roads<0) or np.any(roads>=num_roads)):
        raise ValueError('Sorted independent ID/road label vectors required')
    positions=np.searchsorted(target_ids,ids)
    if np.any(positions>=len(target_ids)) or not np.array_equal(target_ids[positions],ids):
        raise ValueError('Missing independent destination target')
    return [dict(traj_id=int(trip),prompt=prompt,answer=destination_answer(int(roads[pos]),num_roads),
        match_status=row['match_status']) for trip,prompt,pos,row in zip(ids,prompts,positions,encoded,strict=True)]


def answer_tokens(answer,*,task,num_roads):
    if task=='destination':
        # Also reject additional EOS/text or an out-of-vocabulary label.
        import re
        m=re.fullmatch(r'<road_(0|[1-9][0-9]*)>',answer)
        if m is None or int(m[1])>=num_roads:raise ValueError('One original destination road token required')
        return 2  # one road plus EOS
    if task!='given_route':raise ValueError('Explicit supported task required')
    segments=parse_e5(answer,num_roads=num_roads)
    return 3+2*len(segments)+sum(not s.units for s in segments)+5*sum(len(s.units) for s in segments)


def load_export(args):
    if args.task not in TASKS:raise ValueError('Explicit supported E5 task required')
    config_sha=sha256(args.rules_config);config=json.loads(args.rules_config.read_text())
    rule=None if args.rule=='road_only' else E5Rule(**config['rules'][args.rule])
    corpus=ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42'
    model,source,rule,provenance=load_terminal_e5(corpus,args.tokenizer,
        expected_rule=rule,paired_protocol_path=args.paired_protocol)
    del model  # Authentication only; no RQ/LLM forward in this preparation.
    if source['city']!=args.city:raise ValueError('Task and authenticated E5 city differ')
    source['evidence'].check(args.rules_config,config_sha)
    export=E5EncodedSource(args.encoded,source,
        view='prefix80' if args.task=='destination' else 'full_native',
        expected_rule=rule,expected_model_provenance=provenance)
    if export.record.get('rule_name')!=args.rule:raise ValueError('Explicit E5 export working point differs')
    return source,export,rule,provenance


def pin_hashes(evidence,hashes,*,root=None):
    for name,digest in hashes.items():
        p=(Path(name) if root is None else Path(root)/name).resolve()
        if str(p) in evidence.hashes and evidence.hashes[str(p)]!=digest:
            raise ValueError('Conflicting source fingerprints: '+str(p))
        evidence.check(p,digest)


def load_targets(path,split,source):
    path=Path(path).resolve();e=source['evidence'];before=e.record(path/'run.json')
    targets,_,record=load_destination_targets(path,split,corpus_path=source['corpus'])
    if record!=before:raise ValueError('Destination manifest changed during load')
    if (record['num_roads']!=source['cfg']['num_roads']
            or not np.array_equal(targets.traj_ids,source['ids'][split])):
        raise ValueError('Independent destination vocabulary/full split differs')
    pin_hashes(e,record['source_sha256'])
    pin_hashes(e,record['source_code_sha256'],root=ROOT)
    pin_hashes(e,record['output_sha256'],root=path)
    return targets


def task_chunks(export,source,split,*,task,labels_path):
    if task not in TASKS:raise ValueError('Explicit supported task required')
    expected=source['ids'][split];num_roads=source['cfg']['num_roads']
    if task=='given_route':
        p=source['corpus']/f'llm_{split}_traj.parquet'
        source['evidence'].check(p,source['cr']['splits'][split]['parquet_sha256'])
        # Old RQ answers are deliberately not read or accepted by the join.
        frame=pd.read_parquet(p,columns=['traj_id','desc'])
        if not np.array_equal(frame.traj_id.to_numpy(),expected):
            raise ValueError('Original complete public conditions changed')
    else:targets=load_targets(labels_path,split,source)
    for chunk in export.chunks(split):
        if task=='given_route':
            ids=np.asarray([r['traj_id'] for r in chunk],dtype=np.int64)
            index=np.searchsorted(expected,ids)
            if np.any(index>=len(expected)) or not np.array_equal(expected[index],ids):
                raise ValueError('Missing public condition for native trip')
            part=frame.iloc[index]
            rows=given_route_rows(part.traj_id.tolist(),part.desc.tolist(),chunk,num_roads=num_roads)
        else:rows=destination_rows(chunk,targets,num_roads=num_roads)
        for start in range(0,len(rows),1024):yield rows[start:start+1024]


def write_split(iterator,*,source,split,task,tokenizer,capacity,folder,progress):
    folder=Path(folder);folder.mkdir(exist_ok=False)
    expected=set(source['ids'][split].tolist());seen=set();shards=[]
    if len(expected)!=source['counts'][split]:raise ValueError('Frozen split ID count differs')
    lengths=dict(prefix=[],target=[],context=[]);statuses={}
    state=dict(status='running',expected=len(expected),samples=0,shards=shards);progress(state)
    for i,rows in enumerate(iterator):
        ids=[r['traj_id'] for r in rows]
        if (len(rows)!=min(1024,len(expected)-len(seen)) or not rows
                or len(set(ids))!=len(ids) or seen.intersection(ids) or not set(ids)<=expected):
            raise ValueError('Repeated, out-of-split or incomplete task shard')
        tokenized=tokenize_rows(tokenizer,rows,max_context=capacity)
        for row in tokenized:
            if row['target_tokens']!=answer_tokens(row['answer'],task=task,num_roads=source['cfg']['num_roads']):
                raise ValueError('Actual E5 target tokens differ from exact atomic grammar')
            lengths['prefix'].append(row['prefix_tokens']);lengths['target'].append(row['target_tokens'])
            lengths['context'].append(len(row['input_ids']))
            status=row['match_status'];statuses[status]=statuses.get(status,0)+1
        shards.append(write_shard(folder/f'chunk_{i:06d}.parquet',tokenized))
        seen.update(ids);state['samples']=len(seen)
        if i%16==0:progress(state)
    if seen!=expected:raise ValueError('Incomplete full unique E5 task split')
    state.update(status='completed',full_unique_coverage=True,status_counts=statuses,
        token_lengths={k:summarize_lengths(v) for k,v in lengths.items()})
    progress(state)
    return state


def execute(args,output,record):
    source,export,rule,provenance=load_export(args);e=source['evidence']
    tokenizer,vocabulary=build_shared_tokenizer(args.model,source['cfg']['num_roads'])
    # Freeze and verify the entire alphabet adjacency, not only repeated pairs.
    if tokenizer.encode(''.join(vocabulary['added_tokens']),add_special_tokens=False)!=vocabulary['added_ids']:
        raise ValueError('Shared vocabulary adjacency differs')
    base=Path(args.model).resolve()
    for p in base.iterdir():
        if p.suffix in {'.json','.txt','.model'}:e.check(p)
    capacity=json.loads((base/'config.json').read_text())['max_position_embeddings']
    if type(capacity) is not int or capacity<1:raise ValueError('Positive original model context required')
    tokenizer.save_pretrained(output/'tokenizer');dump_json(output/'shared_vocabulary.json',vocabulary)
    labels=(args.labels or ROOT/f'artifacts/stage2_destination/stage2_{args.city}_full_destination_labels_seed42_attempt1') if args.task=='destination' else None
    record.update(counts=source['counts'],num_roads=source['cfg']['num_roads'],
        source_sha256=e.hashes,source_corpus=str(source['corpus']),encoded_artifact=str(args.encoded.resolve()),
        tokenizer_run=str(args.tokenizer.resolve()),paired_protocol=str(args.paired_protocol.resolve()),
        rules_config=str(args.rules_config.resolve()),rule=None if rule is None else asdict(rule),
        model_provenance=provenance,tokenizer_base=str(base),labels_artifact=str(labels.resolve()) if labels else None,
        context_capacity=capacity,vocabulary={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}},
        batch_size=1024,view=export.view,precision='Text/tokenizer CPU only; terminal RQ authentication CPU FP32',
        training='None; no optimizer, parameter update or LLM weights',
        loss_boundary='Mask complete assistant prefix; supervise only actual answer plus EOS; no truncation; later right padding masked',
        target_access='Independent destination road ID only' if args.task=='destination' else 'Own complete E5 native actual codes; public original conditions unchanged',
        encoder='Not executed; consumes complete authenticated own E5 export',
        decoder='Not executed; no GPS reconstruction or generated support',splits={})
    dump_json(output/'run.json',record)
    for split in SPLITS:
        def progress(state):
            record['splits'][split]=state;dump_json(output/'run.json',record)
            print(json.dumps(dict(split=split,status=state['status'],rows=state['samples'],total=state['expected'])),flush=True)
        state=write_split(task_chunks(export,source,split,task=args.task,labels_path=labels),
            source=source,split=split,task=args.task,tokenizer=tokenizer,capacity=capacity,
            folder=output/split,progress=progress)
        expected_status=({'full_native':source['counts'][split]} if args.task=='given_route'
            else export.record['splits'][split]['summary']['status_counts'])
        if state['status_counts']!=expected_status:raise ValueError('Task preparation changed matching failure population')
    e.recheck()
    record.update(full_unique_coverage=sum(source['counts'].values()),formal_hypothesis_result=False,
        actual_budget_matched=False,scientific_gate_verified=False,
        output_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p!=output/'run.json'},
        limitation='Full real-code task corpus only; no new fitting, LLM generation, GPS decode or E5 quality/budget decision.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=['chengdu','porto'],required=True);p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--encoded',type=Path,required=True);p.add_argument('--labels',type=Path)
    p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU task preparation requires explicit empty CUDA_VISIBLE_DEVICES')
    if args.task=='given_route' and args.labels is not None:p.error('Destination labels are not inputs to given-route data')
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'artifacts'):p.error('Large task artifacts remain in authoritative remote artifacts')
    git=revision();output.mkdir(parents=True,exist_ok=False);start=time.monotonic();torch.set_num_threads(1)
    record=dict(experiment_id=output.name,kind='stage3_e5_full_task_corpus',status='running',
        city=args.city,task=args.task,variant='E5',rule_name=args.rule,seed=42,device='cpu',gpu_hours=0,
        git_revision=git,started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(output/'run.json',record)
    try:
        execute(args,output,record)
        for name,digest in record['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Task preparation code changed: '+name)
        record['status']='completed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        record.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(output/'run.json',record)


if __name__=='__main__':main()
