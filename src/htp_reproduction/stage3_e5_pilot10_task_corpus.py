"""Own E5 selected10% task corpus; passed model and encoding certificates required."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, SPLITS
from dataclasses import asdict
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_training import LAYOUTS, code_paths, no_live_output
from .stage3_e5_pilot10_encoding import load_model
from .stage3_e5_pilot10_encoded_source import E5Pilot10EncodedSource
from .stage3_e5_pilot10_encoding import validate_row
from .stage2_task_corpus import original_route, tokenize_rows, write_shard, summarize_lengths
from .stage2_text import build_shared_tokenizer, given_route_prompt
from .stage3_e5_task_corpus import destination_prompt, answer_tokens
from .stage2_destination_labels import SOURCES as LABEL_SOURCES

TASKS=('given_route','destination')
SOURCES=code_paths(__file__)


def pin(e,hashes,root=None):
    for name,digest in hashes.items():
        path=(Path(name) if root is None else Path(root)/name).resolve()
        if str(path) in e.hashes and e.hashes[str(path)]!=digest:raise ValueError('Conflicting source SHA')
        e.check(path,digest)


def verify_code(record,e,sources=SOURCES):
    if set(record.get('source_code_sha256',{}))!=set(sources):raise ValueError('Exact task code inventory required')
    git=record.get('git_revision','')
    if not isinstance(git,str) or len(git)!=40 or any(c not in '0123456789abcdef' for c in git):
        raise ValueError('Producer Git required')
    pin(e,record['source_code_sha256'],ROOT)
    for name,digest in record['source_code_sha256'].items():
        content=subprocess.check_output(['git','show',git+':'+name],cwd=ROOT)
        if hashlib.sha256(content).hexdigest()!=digest:raise ValueError('Source differs from producer Git')


def view_for(task):
    if task not in TASKS:raise ValueError('Explicit supported task required')
    return 'full_native' if task=='given_route' else 'prefix80'


def given_route_rows(ids,descriptions,encoded,*,layout,num_roads):
    rows=[]
    for trip,desc,row in zip(ids,descriptions,encoded,strict=True):
        validate_row(row,view='full_native',layout=layout,num_roads=num_roads)
        if (trip!=row['traj_id'] or row['status']!='encoded'
                or original_route(desc,num_roads)!=row['route']):
            raise ValueError('Public condition and own native code identity/route differ')
        rows.append(dict(traj_id=int(trip),prompt=given_route_prompt(desc),answer=row['input_text'],match_status='full_native'))
    return rows


def destination_rows(encoded,targets,*,layout,num_roads):
    # Construct every prompt before touching independent labels.
    prompts=[]
    for row in encoded:
        validate_row(row,view='prefix80',layout=layout,num_roads=num_roads)
        prompts.append(destination_prompt(row,num_roads=num_roads))
    targets=targets() if callable(targets) else targets
    ids=np.asarray(targets.traj_ids);roads=np.asarray(targets.road_ids)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or np.any(ids<0)
            or np.any(ids[1:]<=ids[:-1]) or roads.shape!=ids.shape or roads.dtype.kind not in 'iu'
            or np.any(roads<0) or np.any(roads>=num_roads)):
        raise ValueError('Independent unique canonical destination labels required')
    index=np.searchsorted(ids,[r['traj_id'] for r in encoded])
    if np.any(index>=len(ids)) or ids[index].tolist()!=[r['traj_id'] for r in encoded]:
        raise ValueError('Missing destination ID')
    return [dict(traj_id=r['traj_id'],prompt=p,answer=f'<road_{int(roads[j])}>',match_status=r['match_status'])
        for r,p,j in zip(encoded,prompts,index,strict=True)]


def public_conditions(source,split):
    if split not in SPLITS:raise ValueError('TEST conditions forbidden')
    e=source['evidence'];base=source['parent_corpus'];record=e.record(base/'run.json')
    if record.get('city')!=source['city'] or record.get('status')!='completed':raise ValueError('Parent conditions differ')
    path=base/f'llm_{split}_traj.parquet';e.check(path,record['splits'][split]['parquet_sha256'])
    wanted=set(source['ids'][split].tolist());found={};seen=set()
    # No old answer/codes or TEST columns/files are loaded.
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['traj_id','desc']):
        for i,trip in enumerate(batch.column('traj_id').to_pylist()):
            if type(trip) is not int or trip<0 or trip in seen:raise ValueError('Invalid public condition IDs')
            seen.add(trip)
            if trip in wanted:found[trip]=batch.column('desc')[i].as_py()
    if len(seen)!=source['parent_counts'][split] or set(found)!=wanted:raise ValueError('Missing selected conditions')
    return found


def load_targets(path,split,source):
    if split not in SPLITS:raise ValueError('TEST labels forbidden')
    path=owned(path);e=source['evidence'];r=e.record(path/'run.json')
    required=dict(kind='stage2_full_destination_labels',status='completed',seed=42,
        city=source['city'],counts=source['parent_counts'],num_roads=source['cfg']['num_roads'])
    if any(r.get(k)!=v for k,v in required.items()):raise ValueError('Authenticated parent labels required')
    parent=source['parent_corpus']/'run.json'
    if r.get('source_sha256',{}).get(str(parent))!=sha256(parent):raise ValueError('Label parent source differs')
    pin(e,r['source_sha256']);verify_code(r,e,LABEL_SOURCES)
    name=split+'_labels.npz';digest=r['output_sha256'][name]
    if r['splits'][split]['labels_sha256']!=digest:raise ValueError('Label split SHA differs')
    e.check(path/name,digest)
    with np.load(path/name,allow_pickle=False) as z:
        # Endpoint coordinates, full-TRAIN class support and TEST arrays are NOT loaded.
        ids=z['traj_ids'];roads=z['road_ids']
    n=source['parent_counts'][split];size=source['cfg']['num_roads']
    if (ids.shape!=(n,) or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids[1:]<=ids[:-1])
            or roads.shape!=(n,) or roads.dtype.kind not in 'iu' or np.any(roads<0) or np.any(roads>=size)
            or r['splits'][split]['samples']!=n):raise ValueError('Parent destination identity/class differs')
    wanted=source['ids'][split];index=np.searchsorted(ids,wanted)
    if np.any(index>=n) or not np.array_equal(ids[index],wanted):raise ValueError('Missing selected labels')
    return SimpleNamespace(traj_ids=ids[index],road_ids=roads[index])


def encoding_certificate(a,source,export,proof,model_terminal):
    path=owned(a.encoded_terminal);no_live_output(path)
    e=source['evidence'];before=e.hashes.copy();r=e.record(path/'run.json')
    expected=dict(kind='stage3_e5_pilot10_encoding_terminal_verification',status='passed',
        experiment_id=path.name,city=a.city,layout=a.layout,view=view_for(a.task),seed=42,
        device='cpu',cpu_threads=1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        counts=source['counts'],model_provenance=proof,model_terminal=model_terminal,
        encoded=str(export.path),encoded_manifest_sha256=sha256(export.path/'run.json'))
    if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in expected.items()):
        raise ValueError('Own passed E5 encoding terminal required')
    for name,digest in before.items():
        if r.get('source_sha256',{}).get(name)!=digest:
            raise ValueError('Encoding terminal source inventory differs from current model/encoding')
    verify_code(r,e,code_paths(ROOT/'src/htp_reproduction/stage3_e5_pilot10_encoded_source.py'))
    pin(e,r['source_sha256']);e.recheck()
    return dict(path=str(path),sha256=e.hashes[str(path/'run.json')],git_revision=r['git_revision'])


def load_export(a):
    model,source,rule,proof,model_terminal=load_model(a)
    export=E5Pilot10EncodedSource(a.encoded,source,view=view_for(a.task),layout=a.layout,
        expected_model_provenance=proof,expected_model_terminal=model_terminal,matching=a.matching)
    certificate=encoding_certificate(a,source,export,proof,model_terminal)
    del model
    return source,export,proof,dict(model_terminal=model_terminal,encoding_terminal=certificate,
        rule=None if rule is None else asdict(rule))


def task_chunks(export,source,split,*,task,layout,labels_path):
    if split not in SPLITS:raise ValueError('TEST task data forbidden')
    if task=='given_route':conditions=public_conditions(source,split)
    elif task!='destination':raise ValueError('Unknown task')
    targets=None
    def targets_once():
        nonlocal targets
        if targets is None:targets=load_targets(labels_path,split,source)
        return targets
    for chunk in export.chunks(split):
        if task=='given_route':
            ids=[r['traj_id'] for r in chunk]
            rows=given_route_rows(ids,[conditions[i] for i in ids],chunk,layout=layout,num_roads=source['cfg']['num_roads'])
        else:
            # Prefix input construction/verification precedes target loading.
            rows=destination_rows(chunk,targets_once,layout=layout,num_roads=source['cfg']['num_roads'])
        for i in range(0,len(rows),1024):yield rows[i:i+1024]


def write_split(iterator,*,source,split,task,tokenizer,capacity,folder,progress):
    if split not in SPLITS:raise ValueError('TEST task writer forbidden')
    folder=Path(folder);folder.mkdir(exist_ok=False)
    expected=source['ids'][split].tolist();cursor=0;lengths={k:[] for k in ['prefix','target','context']};statuses={}
    if len(expected)!=source['counts'][split] or len(set(expected))!=len(expected):raise ValueError('Canonical population differs')
    state=dict(status='running',expected=len(expected),samples=0,shards=[]);progress(state)
    for i,rows in enumerate(iterator):
        if not rows or len(rows)!=min(1024,len(expected)-cursor) or [r['traj_id'] for r in rows]!=expected[cursor:cursor+1024]:
            raise ValueError('Task canonical identity/order/tail differs')
        tokenized=tokenize_rows(tokenizer,rows,max_context=capacity)
        for row in tokenized:
            if row['target_tokens']!=answer_tokens(row['answer'],task=task,num_roads=source['cfg']['num_roads']):
                raise ValueError('E5 target syntax/token count differs')
            lengths['prefix'].append(row['prefix_tokens']);lengths['target'].append(row['target_tokens'])
            lengths['context'].append(len(row['input_ids']));s=row['match_status'];statuses[s]=statuses.get(s,0)+1
        state['shards'].append(write_shard(folder/f'chunk_{i:06d}.parquet',tokenized))
        cursor+=len(rows);state['samples']=cursor;progress(state)
    if cursor!=len(expected):raise ValueError('Incomplete selected task population')
    state.update(status='completed',selected_unique_coverage=True,status_counts=statuses,
        token_lengths={k:summarize_lengths(v) for k,v in lengths.items()});progress(state)
    return state


def execute(a,output,record):
    source,export,proof,certificates=load_export(a);e=source['evidence']
    tokenizer,vocabulary=build_shared_tokenizer(a.model,source['cfg']['num_roads'])
    if tokenizer.encode(''.join(vocabulary['added_tokens']),add_special_tokens=False)!=vocabulary['added_ids']:
        raise ValueError('Shared alphabet adjacency differs')
    base=Path(a.model).resolve()
    for p in base.iterdir():
        if p.suffix in {'.json','.txt','.model'}:e.check(p)
    capacity=json.loads((base/'config.json').read_text())['max_position_embeddings']
    if type(capacity) is not int or capacity<1:raise ValueError('Positive context capacity required')
    tokenizer.save_pretrained(output/'tokenizer');dump_json(output/'shared_vocabulary.json',vocabulary)
    record.update(**certificates,counts=source['counts'],num_roads=source['cfg']['num_roads'],source_sha256=e.hashes,
        source_corpus=str(source['parent_corpus']),encoded_artifact=str(export.path),tokenizer_run=str(owned(a.tokenizer)),
        population_manifest=str(source['population_manifest']),model_provenance=proof,tokenizer_base=str(base),
        matching_path=None if a.matching is None else str(owned(a.matching)),
        labels_artifact=None if a.labels is None else str(owned(a.labels)),context_capacity=capacity,
        vocabulary={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}},
        batch_size=1024,view=view_for(a.task),precision='CPU text; own terminal RQ authentication FP32',
        training='None; no LLM weights, fitting, optimizer or updates',encoder='Not executed; authenticated own pilot codes',
        decoder='Not executed',loss_boundary='Complete assistant prefix masked; answer plus EOS supervised; no truncation',
        conditions='Given-route official per-trip start, duration, road-length/name and city cadence unchanged; no fitted global statistic. Destination only independently matched prefix.',
        actual_budget_matched=False,splits={})
    dump_json(output/'run.json',record)
    for split in SPLITS:
        def progress(state):
            record['splits'][split]=state;dump_json(output/'run.json',record)
        state=write_split(task_chunks(export,source,split,task=a.task,layout=a.layout,labels_path=a.labels),
            source=source,split=split,task=a.task,tokenizer=tokenizer,capacity=capacity,folder=output/split,progress=progress)
        expected=({'full_native':source['counts'][split]} if a.task=='given_route' else export.record['splits'][split]['summary']['status_counts'])
        if state['status_counts']!=expected:raise ValueError('Task changed failure denominator')
    e.recheck()
    record.update(selected_unique_coverage=sum(source['counts'].values()),
        output_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p!=output/'run.json'},
        limitation='Selected10% task construction only. No encoder replay, SFT, LLM generation, GPS quality, matched actual budget, or scientific result. Legacy matching/conditions/labels are SHA-reused, not recomputed.')


def arguments(terminal=False):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--layout',choices=LAYOUTS,required=True)
    p.add_argument('--task',choices=TASKS,required=True)
    for name in ['tokenizer','manifest','cost-run','cost-terminal','model-terminal','encoded','encoded-terminal','output']+(['corpus'] if terminal else []):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);p.add_argument('--labels',type=Path)
    p.add_argument('--model',type=Path,default=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B'))
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Explicit empty CUDA_VISIBLE_DEVICES required')
    if (a.task=='destination')!=(a.matching is not None) or (a.task=='destination')!=(a.labels is not None):
        p.error('Explicit matching and labels required exactly for destination')
    return a


def initial_record(a,output,git):
    return dict(experiment_id=output.name,kind='stage3_e5_pilot10_task_corpus',status='running',
        city=a.city,layout=a.layout,task=a.task,seed=42,population_policy=POLICY,data_fraction=.1,
        git_revision=git,device='cpu',cpu_threads=1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage3_e5_pilot10_task_corpus',*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})


def main():
    a=arguments();torch.set_num_threads(1)
    with cpu_slot():run_locked(a)


def run_locked(a):
    git=revision();started=time.monotonic();output=owned(a.output)
    if 'pilot10' not in output.name:raise ValueError('Independent pilot10 output ID required')
    output.mkdir(parents=True,exist_ok=False);record=initial_record(a,output,git);dump_json(output/'run.json',record)
    try:
        execute(a,output,record);verify_code(record,source_evidence(record));record['status']='completed'
    except BaseException:record.update(status='failed',error=traceback.format_exc());raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(output/'run.json',record)


def source_evidence(record):
    from .h1_sources import Evidence
    e=Evidence();e.hashes=dict(record['source_sha256']);e.recheck();return e


if __name__=='__main__':main()
