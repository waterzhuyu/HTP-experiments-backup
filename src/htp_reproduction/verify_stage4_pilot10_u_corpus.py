"""Replay H4 understanding text and label support across every requested example."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_task_corpus import summarize_lengths, tokenize_rows
from .stage2_text import assistant_prefix
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_od_corpus import audited_native, audited_qwen_tokenizer
from .stage4_pilot10_u_corpus import observed_batch, prompts_and_targets
from .stage4_pilot10_u_source import (NATIVE_TASKS,U_TASKS,audited_prefix,destination_reference,
                                      encoded_chunks,load_type_labels,next_road_and_rhythm)


def read_output(out,run,scope,task,role,i,eligible,ev):
    part='' if eligible else '_unsupported'
    path=out/task/role/f'chunk_{i:06d}{part}.parquet'
    name=str(path.relative_to(out))
    scope_key='shards' if eligible else 'unsupported_shards'
    entry=scope.get(scope_key,{}).get(str(path))
    if entry is None or run['output_sha256'].get(name)!=entry['sha256']:
        raise ValueError('Understanding output shard absent or unregistered')
    ev.check(path,entry['sha256'])
    rows=pq.read_table(path).to_pylist()
    if len(rows)!=entry['rows']:
        raise ValueError('Understanding output shard length changed')
    return rows


def verify_role(out,run,role,ids,labels,classes,codec,view,tokenizer,capacity,ev):
    tasks=('next_road',) if view=='prefix80' else NATIVE_TASKS
    role_summary={t:{'requested':0,'eligible':0,'unsupported':0} for t in tasks}
    meta={t:{k:{s['path']:s for s in run['splits'][role][t][k]}
               for k in ('shards','unsupported_shards')} for t in tasks}
    lengths={t:{'prefix':[],'target':[],'context':[]} for t in tasks}
    seen_files=set()
    pos=0
    for i,rows in enumerate(encoded_chunks(*codec,role,ev)):
        stop=pos+len(rows)
        obs=observed_batch(rows,run['variant'],run['num_roads'],view)
        if [o[0] for o in obs]!=ids[pos:stop].tolist():
            raise ValueError('Verification did not reproduce canonical observed IDs')
        if view=='prefix80' and [o[3].encode('ascii') for o in obs]!=labels['prefix_sha'][pos:stop].tolist():
            raise ValueError('Independent input and next-road label prefixes differ')
        for t in tasks:
            supported,unsupported=prompts_and_targets(run['city'],t,obs,labels[t][pos:stop],
                                                     num_roads=run['num_roads'],classes=classes)
            q=role_summary[t]
            q['requested']+=len(obs)
            q['eligible']+=len(supported)
            q['unsupported']+=len(unsupported)
            base=out/t/role
            if supported:
                found=read_output(out,run,meta[t],t,role,i,True,ev)
                expected=tokenize_rows(tokenizer,supported,max_context=capacity)
                if found!=expected or any(v['input_ids'][-1]!=tokenizer.eos_token_id for v in found):
                    raise ValueError('Replayed eligible prompt/target/EOS differs')
                for row in found:
                    lengths[t]['prefix'].append(row['prefix_tokens'])
                    lengths[t]['target'].append(row['target_tokens'])
                    lengths[t]['context'].append(len(row['input_ids']))
                seen_files.add(base/f'chunk_{i:06d}.parquet')
            if unsupported:
                found=read_output(out,run,meta[t],t,role,i,False,ev)
                enc=tokenizer([assistant_prefix(q['prompt']) for q in unsupported],padding=False,truncation=False,
                              add_special_tokens=True)['input_ids']
                expected=[dict(q,input_ids=x,prefix_tokens=len(x)) for q,x in zip(unsupported,enc,strict=True)]
                if found!=expected:
                    raise ValueError('Prompt-only record or target support differs')
                seen_files.add(base/f'chunk_{i:06d}_unsupported.parquet')
        pos=stop
    for t,m in role_summary.items():
        scope=run['splits'][role][t]
        m['token_lengths']={k:summarize_lengths(v) for k,v in lengths[t].items()}
        m['total_supervised_tokens']=sum(lengths[t]['target'])
        if (m['requested']!=len(ids) or scope['status']!='completed'
                or any(scope[k]!=v for k,v in m.items() if k!='total_supervised_tokens')):
            raise ValueError('Coverage/assistant token totals differ')
    return role_summary,seen_files


def verify(a,ev):
    out=owned(a.corpus)
    r=ev.record(out/'run.json')
    if (ev.hashes[str(out/'run.json')]!=a.corpus_sha256 or r.get('kind')!='stage4_pilot10_understanding_corpora'
            or r.get('status')!='completed' or r.get('phase')!='completed' or r.get('seed')!=42
            or r.get('population_policy')!=POLICY or r.get('test_dispatch_allowed') is not False
            or set(r['splits'])!=set(SPLITS)):
        raise ValueError('Own completed U-only selected corpus required')
    path=ROOT/'src/htp_reproduction/stage4_pilot10_u_corpus.py'
    verify_code(r,ev,paths=sorted(set(code_paths(path))|{'third_party/htp/stage3_traj_generation.py'}))
    city,arm,manifest=r['city'],r['variant'],r['population_manifest']
    classes,type_rows=load_type_labels(r['type_labels'],r['type_labels_sha256'],manifest,city,ev)
    ids={s:type_rows[s][0] for s in SPLITS}
    counts={s:len(ids[s]) for s in SPLITS}
    sources=next_road_and_rhythm(city,ids,manifest,ev)
    size=sources['num_roads']
    dest=destination_reference(city,arm,ids,ev)
    if dest!=r['destination_reference'] or classes!=r['class_ids'] or counts!=r['counts'] or size!=r['num_roads']:
        raise ValueError('Original ontology, source, destination alias or population changed')
    native,n_meta,_=audited_native(city,arm,counts,size,ev)
    prefix,p_meta,_=audited_prefix(city,arm,counts,size,ev)
    tok,cap,path,vocab=audited_qwen_tokenizer(city,arm,counts,ev)
    if (path,cap,vocab['vocabulary_size'])!=(r['tokenizer'],r['context_capacity'],r['vocabulary_size']):
        raise ValueError('Shared Qwen vocabulary differed')
    found=set()
    summary={}
    for s in SPLITS:
        rhythm=sources['rhythm'][s]['labels']
        next_road=sources['next_road'][s]
        labels=dict(travel_type=type_rows[s][1],congestion=rhythm[:,0],abnormal_stop=rhythm[:,1],
                    next_road=next_road['road_ids'],prefix_sha=next_road['selected_input_sha256'])
        summary[s]=dict(destination=dest['splits'][s])
        for view,codec in [('prefix80',(prefix,p_meta)),('full_native',(native,n_meta))]:
            outcomes,paths=verify_role(out,r,s,ids[s],labels,classes,codec,view,tok,cap,ev)
            summary[s].update(outcomes)
            found.update(paths)
        if set(summary[s])!=set(U_TASKS) or set(r['splits'][s])!=set(U_TASKS):
            raise ValueError('Missing one of the five original U tasks')
    inventory={str(p.relative_to(out)) for p in found}
    if inventory!=set(r['output_sha256']) or {p for p in out.rglob('*.parquet')}!=found:
        raise ValueError('Unverified or missing U artifacts')
    ev.recheck()
    return r,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--corpus-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    dest,git=owned(a.output),revision()
    if dest.exists():
        raise FileExistsError(dest)
    ev=Evidence()
    r,stats=verify(a,ev)
    report=dict(kind='stage4_pilot10_understanding_corpora_verification',status='passed',city=r['city'],variant=r['variant'],
        source_run=str(owned(a.corpus)),source_run_sha256=a.corpus_sha256,splits=stats,source_sha256=ev.hashes,
        scope='Five fixed selected tasks, full deterministic text/label/assistant-mask replay. No training or model inference.',
        verified_utc=datetime.now(timezone.utc).isoformat(),git_revision=git,seed=42,gpu_hours=0,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(dest,report)
    print(json.dumps(dict(city=r['city'],variant=r['variant'],sha256=sha256(dest),
        splits={s:{t:{k:rec[k] for k in ('requested','eligible','unsupported')} for t,rec in d.items()} for s,d in stats.items()})),flush=True)


if __name__=='__main__':
    main()
