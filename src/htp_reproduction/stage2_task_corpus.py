"""Build full, separate given-route generation or prefix destination SFT data.

No model training, placeholder answers, sampling, row dropping or truncation.
Original E3-a real native answers are reused with the shared new task interface.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import ROOT,dump_json,revision,sha256
from .h1_sources import SPLITS,verified_rq_source
from .stage2_destination_labels import load_destination_targets
from .stage2_encoded_source import EncodedSource,native_text
from .stage2_text import (assistant_prefix,build_shared_tokenizer,given_route_prompt,
    destination_prompt,destination_answer,road_sequence)


SOURCES=['src/htp_reproduction/'+n+'.py' for n in ['stage2_task_corpus','stage2_encoded_source','stage2_text',
    'stage2_codec','stage2_segments','stage2_destination_labels','stage2_destination','h1_sources',
    'h1_probes','stage2_matching','common']]+['uv.lock']
SCHEMA=pa.schema([('traj_id',pa.int64()),('prompt',pa.string()),('answer',pa.string()),
    ('input_ids',pa.list_(pa.int32())),('prefix_tokens',pa.int32()),('target_tokens',pa.int32()),
    ('match_status',pa.string())])


def original_route(description,num_roads):
    prefix="Here is a summary of the user's travel information: The road sequence is "
    if not description.startswith(prefix):raise ValueError('Authenticated official route description required')
    text=description[len(prefix):].split(', mainly passing through ',1)
    if len(text)!=2:raise ValueError('Missing official route boundary')
    tokens=re.findall(r'<road_(0|[1-9][0-9]*)>',text[0]);roads=[int(t) for t in tokens]
    if road_sequence(roads,num_roads)!=text[0]:raise ValueError('Invalid official road sequence')
    return roads


def given_route_rows(ids,descriptions,answers,*,variant,num_roads,encoded=None):
    if len(ids)!=len(descriptions) or len(ids)!=len(answers):raise ValueError('Misaligned official task rows')
    if (variant=='E3-a')!=(encoded is None):raise ValueError('Only E3-a reuses the original real answers')
    if encoded is not None and len(encoded)!=len(ids):raise ValueError('Incomplete actual-code task join')
    rows=[]
    for i,(trip,description,answer) in enumerate(zip(ids,descriptions,answers,strict=True)):
        prompt=given_route_prompt(description)
        if encoded is not None:
            row=encoded[i]
            if row['traj_id']!=int(trip) or row['route']!=original_route(description,num_roads):
                raise ValueError('Encoded trip/route differs from the given public condition')
            answer=native_text(row,variant=variant,num_roads=num_roads)
        rows.append(dict(traj_id=int(trip),prompt=prompt,answer=answer,match_status='full_native'))
    return rows


def destination_rows(encoded,targets,*,variant,num_roads):
    # Construct every prompt BEFORE joining labels, and use no official desc.
    prompts=[destination_prompt(row,variant=variant,num_roads=num_roads) for row in encoded]
    ids=np.asarray([row['traj_id'] for row in encoded],dtype=np.int64)
    positions=np.searchsorted(targets.traj_ids,ids)
    if np.any(positions>=len(targets.traj_ids)) or not np.array_equal(targets.traj_ids[positions],ids):
        raise ValueError('Missing independent destination target')
    return [dict(traj_id=int(trip),prompt=prompt,answer=destination_answer(int(targets.road_ids[pos]),num_roads),
        match_status=row['match_status']) for trip,prompt,pos,row in zip(ids,prompts,positions,encoded,strict=True)]


def tokenize_rows(tokenizer,rows,*,max_context):
    if not rows or type(max_context) is not int or max_context<1:raise ValueError('Nonempty rows and positive context capacity required')
    if any(not isinstance(row['answer'],str) or not row['answer'] for row in rows):
        raise ValueError('Nonempty actual task answer required')
    prefixes=[assistant_prefix(row['prompt']) for row in rows]
    answers=[row['answer']+'<|im_end|>' for row in rows]
    pre=tokenizer(prefixes,padding=False,truncation=False,add_special_tokens=True)['input_ids']
    target=tokenizer(answers,padding=False,truncation=False,add_special_tokens=False)['input_ids']
    complete=tokenizer([a+b for a,b in zip(prefixes,answers,strict=True)],padding=False,truncation=False,
        add_special_tokens=True)['input_ids']
    result=[]
    for row,p,t,w in zip(rows,pre,target,complete,strict=True):
        if not t or w!=p+t:raise ValueError('Actual tokenizer merged across explicit answer boundary')
        if len(w)>max_context:raise ValueError('Full example exceeds context; no truncation or dropping')
        result.append(dict(**row,input_ids=w,prefix_tokens=len(p),target_tokens=len(t)))
    return result


def sft_example(row):
    ids=list(row['input_ids']);p=row['prefix_tokens'];n=row['target_tokens']
    if (type(p) is not int or type(n) is not int or p<1 or n<1 or p+n!=len(ids)
            or any(type(v) is not int or v<0 for v in ids)):
        raise ValueError('Invalid stored explicit-boundary SFT example')
    return dict(input_ids=ids,attention_mask=[1]*len(ids),labels=[-100]*p+ids[p:])


def write_shard(path,rows):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    temp=path.with_suffix('.parquet.tmp')
    if temp.exists():raise FileExistsError(temp)
    table=pa.Table.from_pylist(rows,schema=SCHEMA);pq.write_table(table,temp,compression='zstd')
    temp.replace(path)
    return dict(path=str(path),rows=len(rows),sha256=sha256(path))


def summarize_lengths(values):
    a=np.asarray(values,dtype=np.int64)
    return dict(mean=float(a.mean()),min=int(a.min()),max=int(a.max()),
        quantiles={str(q):float(np.quantile(a,q)) for q in [.5,.9,.95,.99]})


def execute(args,output,r):
    source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42')
    if source['city']!=args.city:raise ValueError('Original corpus city differs from requested task city')
    evidence=source['evidence'];num_roads=source['cfg']['num_roads'];original_hashes=evidence.hashes.copy()
    export=None
    if args.task=='destination' or args.variant!='E3-a':
        if args.encoded is None:raise ValueError('Completed real encoded artifact required')
        export=EncodedSource(args.encoded,source,variant=args.variant,view='prefix80' if args.task=='destination' else 'full_native')
        # Every baseline provenance entry must be present in the derived export.
        if any(export.record['source_sha256'].get(k)!=v for k,v in original_hashes.items()):
            raise ValueError('Encoded artifact is not derived from this full frozen corpus')
    tokenizer,vocabulary=build_shared_tokenizer(args.model,num_roads);base=Path(args.model).resolve()
    for p in base.iterdir():
        if p.suffix in ['.json','.txt','.model']:evidence.check(p)
    capacity=int(json.loads((base/'config.json').read_text())['max_position_embeddings'])
    tokenizer.save_pretrained(output/'tokenizer');dump_json(output/'shared_vocabulary.json',vocabulary)
    r.update(counts=source['counts'],num_roads=num_roads,source_sha256=evidence.hashes,
        source_corpus=str(source['corpus']),encoded_artifact=str(args.encoded) if export else None,
        tokenizer_base=str(base),context_capacity=capacity,vocabulary={k:v for k,v in vocabulary.items() if k not in ['added_tokens','added_ids']},
        batch_size=1024,training='None; tokenizer-only CPU preparation, no optimizer or LLM weights',
        view='prefix80' if args.task=='destination' else 'full_native',
        loss_boundary='Mask complete assistant prefix; supervise only actual answer+EOS. Right padding added later by TaskCollator.',
        target_access='Independent road ID only; no endpoint coordinates in prompt/token examples' if args.task=='destination' else 'Actual original or new full-native RQ token answer',
        decoder='Not executed',splits={})
    dump_json(output/'run.json',r)
    for split in SPLITS:
        folder=output/split;folder.mkdir(exist_ok=False);expected=source['ids'][split];seen=set();shards=[]
        lengths=dict(prefix=[],target=[],context=[]);statuses={};total=0;shard_index=0
        if args.task=='given_route':
            path=source['corpus']/f'llm_{split}_traj.parquet';evidence.check(path,source['cr']['splits'][split]['parquet_sha256'])
            frame=pd.read_parquet(path,columns=['traj_id','desc','answer'])
            if not np.array_equal(frame.traj_id.to_numpy(),expected):raise ValueError('Official corpus full sorted split differs')
            iterator=export.chunks(split) if export else (None for _ in range(0,len(frame),1024))
        else:
            label_path=args.labels or ROOT/f'artifacts/stage2_destination/stage2_{args.city}_full_destination_labels_seed42_attempt1'
            targets,_,labels=load_destination_targets(label_path,split,corpus_path=source['corpus'])
            evidence.check(label_path/'run.json')
            for name,digest in labels['output_sha256'].items():evidence.check(label_path/name,digest)
            iterator=export.chunks(split)
        r['splits'][split]=dict(status='running',expected=len(expected),samples=0,shards=shards)
        for chunk in iterator:
            if args.task=='given_route':
                if chunk is None:
                    indices=np.arange(total,min(total+1024,len(frame)));actual=None
                else:
                    ids=np.array([row['traj_id'] for row in chunk]);indices=np.searchsorted(expected,ids);actual=chunk
                    if np.any(indices>=len(expected)) or not np.array_equal(expected[indices],ids):raise ValueError('Missing native task trip')
                part=frame.iloc[indices]
                rows=given_route_rows(part.traj_id.tolist(),part.desc.tolist(),part.answer.tolist(),variant=args.variant,
                    num_roads=num_roads,encoded=actual)
            else:rows=destination_rows(chunk,targets,variant=args.variant,num_roads=num_roads)
            for start in range(0,len(rows),1024):
                batch=rows[start:start+1024];ids=[row['traj_id'] for row in batch]
                if len(set(ids))!=len(ids) or seen.intersection(ids):raise ValueError('Repeated task trip; no implicit resampling')
                tokenized=tokenize_rows(tokenizer,batch,max_context=capacity)
                for row in tokenized:
                    lengths['prefix'].append(row['prefix_tokens']);lengths['target'].append(row['target_tokens'])
                    lengths['context'].append(len(row['input_ids']));label=row['match_status'];statuses[label]=statuses.get(label,0)+1
                shards.append(write_shard(folder/f'chunk_{shard_index:06d}.parquet',tokenized));shard_index+=1
                total+=len(batch);seen.update(ids);r['splits'][split]['samples']=total
                if shard_index%16==1:
                    dump_json(output/'run.json',r);print(json.dumps(dict(split=split,rows=total,total=len(expected))),flush=True)
        if seen!=set(expected.tolist()) or total!=len(expected):raise ValueError('Full unique task split coverage failed')
        r['splits'][split].update(status='completed',full_unique_coverage=True,status_counts=statuses,
            token_lengths={k:summarize_lengths(v) for k,v in lengths.items()})
        dump_json(output/'run.json',r)
        if args.task=='given_route':del frame
        else:del targets
    evidence.recheck()
    r.update(full_unique_coverage=sum(source['counts'].values()),formal_hypothesis_result=False,actual_budget_matched=False,
        output_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='run.json'},
        limitation='Complete real task corpus only, no new SFT/generation/GPS decode. Token costs are not matched actual inference budgets or H2 results.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--variant',choices=['E3-a','E3-b','E3-c'],required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--encoded',type=Path);p.add_argument('--labels',type=Path)
    p.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();git=revision();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    r=dict(experiment_id=output.name,kind='stage2_full_task_corpus',status='running',city=args.city,
        variant=args.variant,task=args.task,seed=42,device='cpu',gpu_hours=0,git_revision=git,
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_task_corpus',*__import__('sys').argv[1:]])
    dump_json(output/'run.json',r)
    try:
        execute(args,output,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Task corpus source code changed: '+name)
        r['status']='completed'
    except BaseException as error:
        r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(output/'run.json',r)


if __name__=='__main__':main()
