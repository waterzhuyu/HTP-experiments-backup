"""Build the fixed five H4 understanding corpora without inventing unsupported answers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_encoding import validate_row
from .stage2_pilot10_model_source import owned
from .stage2_task_corpus import summarize_lengths, tokenize_rows, write_shard
from .stage2_text import assistant_prefix, observed_prefix_text, road_sequence
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_od_contract import CITY_VIEW
from .stage4_pilot10_od_corpus import VARIANTS, audited_native, audited_qwen_tokenizer
from .stage4_pilot10_u_source import (NATIVE_TASKS,U_TASKS,audited_prefix,destination_reference,
                                      encoded_chunks,load_type_labels,next_road_and_rhythm)

UNSUPPORTED_SCHEMA = pa.schema([
    ('traj_id',pa.int64()),('prompt',pa.string()),('match_status',pa.string()),
    ('reason',pa.string()),('input_ids',pa.list_(pa.int32())),('prefix_tokens',pa.int32()),
])


def as_prompt(city, task, text, classes):
    if task == 'next_road':
        return 'Predict the next road after the observed trajectory prefix.\nObserved trajectory: '+text+'\nOutput one road token.'
    if task == 'travel_type':
        name = 'passenger-occupancy flag' if city=='chengdu' else 'taxi call type'
        question = f'Classify the original {CITY_VIEW[city][0]} {name}.'
        answer = ', '.join(map(str,classes))
        instruction = f'Output exactly one numeric class ID: {answer}.'
    elif task == 'congestion':
        question = 'Detect whether the observed trajectory shows prolonged traffic congestion.'
        instruction = 'Output 1 for detected or 0 for not detected.'
    elif task == 'abnormal_stop':
        question = 'Detect an abnormally long stop away from intersections in the observed trajectory.'
        instruction = 'Output 1 for detected or 0 for not detected.'
    else:
        raise ValueError('Expected an H4 understanding task')
    return question+'\nObserved trajectory: '+text+'\n'+instruction


def observed_batch(rows, variant, num_roads, view):
    data=[]
    for r in rows:
        validate_row(r,view=view,variant=variant,num_roads=num_roads)
        if view=='prefix80':
            text=observed_prefix_text(r,variant=variant,num_roads=num_roads)
            status=r['match_status']
        else:
            text=r['input_text'] if variant!='E3-a' else road_sequence(r['route'],num_roads)+'\n'+r['input_text']
            status='full_native'
        data.append((r['traj_id'],text,status,r['selected_input_sha256']))
    return data


def prompts_and_targets(city,task,batch,target,*,num_roads,classes):
    prompts=[dict(traj_id=i,prompt=as_prompt(city,task,text,classes),match_status=status) for i,text,status,_ in batch]
    prepared,unavailable=[],[]
    if len(prompts)!=len(target):
        raise ValueError('Task target and requested IDs differ')
    for row,y in zip(prompts,target,strict=True):
        y=int(y)
        if y==-1 and task in ('next_road','congestion','abnormal_stop'):
            reason='no_observed_successor_road' if task=='next_road' else 'unobservable_rule_support'
            unavailable.append(dict(row,reason=reason))
        elif task=='next_road':
            prepared.append(dict(row,answer=road_sequence((y,),num_roads)))
        elif y in (classes if task=='travel_type' else (0,1)):
            prepared.append(dict(row,answer=str(y)))
        else:
            raise ValueError('Undeclared task label')
    return prepared,unavailable


def write_unsupported(path, rows, tokenizer, capacity):
    tokens=tokenizer([assistant_prefix(q['prompt']) for q in rows],padding=False,truncation=False,
                     add_special_tokens=True)['input_ids']
    if any(not v or len(v)>=capacity for v in tokens):
        raise ValueError('Observed prompt exceeds context capacity')
    values=[dict(row,input_ids=tokens[k],prefix_tokens=len(tokens[k])) for k,row in enumerate(rows)]
    tmp=path.with_suffix('.parquet.tmp')
    pq.write_table(pa.Table.from_pylist(values,schema=UNSUPPORTED_SCHEMA),tmp,compression='zstd')
    tmp.replace(path)
    return dict(path=str(path),rows=len(rows),sha256=sha256(path))


def write_task_group(a,out,run,ev,ids,sources,codec,classes,*,view,role):
    folder,metadata=codec
    tasks=('next_road',) if view=='prefix80' else NATIVE_TASKS
    counters={k:dict(status='running',requested=0,eligible=0,unsupported=0,shards=[],unsupported_shards=[]) for k in tasks}
    sizes={k:{'prefix':[],'target':[],'context':[]} for k in tasks}
    tokenizer,capacity,size=a.tokenizer,a.capacity,run['num_roads']
    roles=run['splits'][role]
    for k in tasks:
        (out/k/role).mkdir(parents=True,exist_ok=False)
        roles[k]=counters[k]
    dump_json(out/'run.json',run)
    pos=0
    for i,rows in enumerate(encoded_chunks(folder,metadata,role,ev)):
        if [r['traj_id'] for r in rows]!=ids[pos:pos+len(rows)].tolist():
            raise ValueError('Understanding observation cohort is not the exact canonical order')
        batch=observed_batch(rows,a.variant,size,view)
        end=pos+len(batch)
        if view=='prefix80' and [row[3].encode('ascii') for row in batch]!=sources['next_road'][role]['selected_input_sha256'][pos:end].tolist():
            raise ValueError('Next-road target and independently encoded prefix fingerprint differ')
        for k in tasks:
            values=sources['values'][role][k][pos:end]
            eligible,unsupported=prompts_and_targets(a.city,k,batch,values,num_roads=size,classes=classes)
            scope=counters[k]
            dest=out/k/role
            if eligible:
                encoded=tokenize_rows(tokenizer,eligible,max_context=capacity)
                if k=='next_road' and any(z['target_tokens']!=2 for z in encoded):
                    raise ValueError('Next-road targets must encode exactly road token plus EOS')
                scope['shards'].append(write_shard(dest/f'chunk_{i:06d}.parquet',encoded))
                for row in encoded:
                    sizes[k]['prefix'].append(row['prefix_tokens'])
                    sizes[k]['target'].append(row['target_tokens'])
                    sizes[k]['context'].append(len(row['input_ids']))
            if unsupported:
                receipt=write_unsupported(dest/f'chunk_{i:06d}_unsupported.parquet',unsupported,tokenizer,capacity)
                scope['unsupported_shards'].append(receipt)
            scope['requested']+=len(batch)
            scope['eligible']+=len(eligible)
            scope['unsupported']+=len(unsupported)
        pos=end
        dump_json(out/'run.json',run)
    for k in tasks:
        q=counters[k]
        if pos!=len(ids) or q['requested']!=len(ids) or q['eligible']+q['unsupported']!=q['requested'] or not q['eligible']:
            raise ValueError('Every requested ID must have a supervised or an unsupported record')
        q.update(status='completed',token_lengths={n:summarize_lengths(v) for n,v in sizes[k].items()})
    dump_json(out/'run.json',run)


def execute(a,out,run):
    ev=Evidence()
    classes,type_labels=load_type_labels(a.type_labels,a.type_labels_sha256,a.manifest,a.city,ev)
    ids={s:type_labels[s][0] for s in SPLITS}
    totals={s:len(v) for s,v in ids.items()}
    other=next_road_and_rhythm(a.city,ids,a.manifest,ev)
    size=other['num_roads']
    destination=destination_reference(a.city,a.variant,ids,ev)
    native,a_native,_=audited_native(a.city,a.variant,totals,size,ev)
    prefix,a_prefix,_=audited_prefix(a.city,a.variant,totals,size,ev)
    tokenizer,capacity,tokenizer_path,vocab=audited_qwen_tokenizer(a.city,a.variant,totals,ev)
    a.tokenizer,a.capacity=tokenizer,capacity
    values={}
    for s in SPLITS:
        rhythm=other['rhythm'][s];next_road=other['next_road'][s]
        if rhythm['label_columns'].tolist()!=['congestion','abnormal_stop']:
            raise ValueError('Unexpected rhythm ontology')
        values[s]=dict(travel_type=type_labels[s][1],congestion=rhythm['labels'][:,0],
                       abnormal_stop=rhythm['labels'][:,1],next_road=next_road['road_ids'])
    other['values']=values
    run.update(phase='write_corpora',num_roads=size,counts=totals,class_ids=classes,tokenizer=tokenizer_path,
               vocabulary_size=vocab['vocabulary_size'],context_capacity=capacity,destination_reference=destination,
               splits={s:dict(destination=destination['splits'][s]) for s in SPLITS})
    dump_json(out/'run.json',run)
    for role in SPLITS:
        for view,codec in [('prefix80',(prefix,a_prefix)),('full_native',(native,a_native))]:
            write_task_group(a,out,run,ev,ids[role],other,codec,classes,view=view,role=role)
        if set(run['splits'][role])!=set(U_TASKS):
            raise ValueError('All five understanding tasks must be assembled')
    ev.recheck()
    run.update(source_sha256=ev.hashes,output_sha256={str(p.relative_to(out)):sha256(p) for p in out.glob('*/*/*.parquet')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=CITY_VIEW,required=True)
    p.add_argument('--variant',choices=VARIANTS,required=True)
    for name in ('manifest','type-labels','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--type-labels-sha256',required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CPU tokenizer must use empty CUDA visibility')
    git,out=revision(),owned(a.output)
    paths=sorted(set(code_paths(__file__))|{'third_party/htp/stage3_traj_generation.py'})
    hashes={name:sha256(ROOT/name) for name in paths}
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    r=dict(kind='stage4_pilot10_understanding_corpora',status='running',phase='authenticate',city=a.city,variant=a.variant,
           population_policy=POLICY,population_manifest=str(owned(a.manifest)),type_labels=str(owned(a.type_labels)),
           type_labels_sha256=a.type_labels_sha256,seed=42,data_fraction=.1,test_dispatch_allowed=False,
           source_code_sha256=hashes,git_revision=git,started_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=0,
           task_role='Original travel category used only by this E3 model family classification task',
           label_policy='Unsupported rows are prompt-only in a separate inventory and receive no fake target.',
           loss_boundary='Assistant answer + EOS only. Prompt-only rows never enter SFT.',
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        execute(a,out,r)
        if any(sha256(ROOT/name)!=v for name,v in hashes.items()):
            raise ValueError('Understanding corpus source changed')
        r.update(status='completed',phase='completed')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(out/'run.json',r)


if __name__=='__main__':
    main()
