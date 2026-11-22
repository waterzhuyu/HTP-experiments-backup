"""Prepare and replay matched Porto historic POI corpora on the E3-a reference."""

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_generation_decode import LEGACY_ANSWER
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_task_corpus import original_route, summarize_lengths, tokenize_rows, write_shard
from .stage2_text import FAILURE_INPUT, assistant_prefix, road_sequence
from . import stage3_e_poi_pilot10_pairs as common
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_u_corpus import write_unsupported
from .verify_stage3_e_poi_pilot10_pairs import read_shard, verify_layout

PAIR_KIND = 'stage3_porto_e_poi_pilot10_e3a_paired_corpus'
VERIFY_KIND = 'stage3_porto_e_poi_pilot10_e3a_paired_verification'
VARIANT = 'E3-a'
TASKS,ARMS = common.TASKS,common.ARMS
CITY = 'porto'
SEED = 42


def require(record,expected):
    for key,value in expected.items():
        if record.get(key)!=value:
            raise ValueError(f'Unexpected Porto E3-a POI field {key}')


def observed(task,prompt,count):
    if task=='given_route':
        return original_route(prompt,count)
    if task!='next_road' or not prompt.startswith(common.NEXT_PREFIX) or not prompt.endswith(common.NEXT_SUFFIX):
        raise ValueError('Expected the authenticated observed E3-a next-road view')
    text = prompt[len(common.NEXT_PREFIX):-len(common.NEXT_SUFFIX)]
    if text==FAILURE_INPUT:
        return []
    roads,sep,motion = text.partition('\n')
    ids = [int(i) for i in re.findall(r'<road_(\d+)>',roads)]
    if not ids or not sep or roads!=road_sequence(ids,count) or LEGACY_ANSWER.fullmatch(motion) is None:
        raise ValueError('Invalid E3-a observed road order or original motion suffix')
    return ids


def bind(paths,e):
    review = common.bound_read(owned(paths['h2_review']),paths['h2_review_sha256'],e)
    require(review,dict(kind='stage2_pilot10_h2_destination_gate_review',status='completed',downstream_reference=VARIANT))
    fixed=dict(city=CITY,variant=VARIANT,seed=SEED,test_dispatch_allowed=False,data_fraction=.1)
    given_proof = common.bound_read(owned(paths['given_terminal']),paths['given_terminal_sha256'],e)
    require(given_proof,dict(fixed,kind='stage2_pilot10_task_terminal_verification',status='passed',
                            task='given_route',population_policy=POLICY))
    given_dir = owned(given_proof['corpus'])
    given = common.bound_read(given_dir/'run.json',given_proof['source_run_sha256'],e)
    require(given,dict(fixed,kind='stage2_pilot10_task_corpus',status='completed',task='given_route',
                       view='full_native',population_policy=POLICY,counts=dict(train=51377,validation=2422)))
    understanding, up = load_stage4_producer(owned(paths['understanding_terminal']),paths['understanding_terminal_sha256'],
                         'stage4_pilot10_understanding_corpora_verification',CITY,VARIANT,e)
    require(understanding,dict(fixed,kind='stage4_pilot10_understanding_corpora',status='completed',
        population_policy=POLICY,population_manifest=given['population_manifest'],counts=given['counts'],
        num_roads=given['num_roads'],context_capacity=given['context_capacity'],tokenizer=str(given_dir/'tokenizer'),
        vocabulary_size=given['vocabulary']['vocabulary_size']))
    for name,digest in given['output_sha256'].items():
        if name.startswith('tokenizer/') or name=='shared_vocabulary.json':
            path = str(given_dir/name)
            if given_proof['verified_artifact_sha256'].get(path)!=digest or understanding['source_sha256'].get(path)!=digest:
                raise ValueError('The two original tasks do not share authentic tokenizer bytes')
    return {
        'given_route':(given_dir,given,given_proof['verified_artifact_sha256']),
        'next_road':(owned(up['source_run']),understanding,up['source_sha256']),
    }


def original_shards(root,source,proof,refs,e):
    for ref in refs:
        path = owned(ref['path'])
        if not path.is_relative_to(root) or proof.get(str(path))!=ref['sha256']:
            raise ValueError('Original task shard is outside its exact verification')
        yield path.name, read_shard(ref,root,source['output_sha256'],e)


def task_scope(source,task,split):
    record=source['splits'][split]
    return record if task=='given_route' else record[task]


def write_split(out, task, split, src, ids, tokenizer, lut, bins, e):
    root,source,proof=src
    scope = task_scope(source,task,split)
    paths = {arm:out/task/arm/split for arm in ARMS}
    states = {arm:dict(shards=[],unsupported_shards=[]) for arm in ARMS}
    for folder in paths.values():
        folder.mkdir(parents=True)
    seen=[]
    counts=Counter()
    lens={part:[] for part in ('prefix','target','context')}
    ledger=hashlib.sha256()
    for support in ('shards','unsupported_shards'):
        labeled = support=='shards'
        key = 'answer' if labeled else 'reason'
        for filename,old in original_shards(root,source,proof,scope.get(support,()),e):
            roads = [observed(task,row['prompt'],len(bins)) for row in old]
            augmented = {arm:[dict(traj_id=r['traj_id'],match_status=r['match_status'],
              prompt=common.augmented(r['prompt'],road,bins,arm),**{key:r[key]})
              for r,road in zip(old,roads,strict=True)] for arm in ARMS}
            for row,route in zip(old,roads,strict=True):
                seen.append(row['traj_id'])
                counts['observed_road_occurrences']+=len(route)
                counts['poiless_prefix_rows']+=int(not route)
                counts['positive_historical_poi_rows']+=int(bool(route) and np.any(bins[route,0]>0))
            if labeled:
                rendered={arm:tokenize_rows(tokenizer,rows,max_context=source['context_capacity'])
                          for arm,rows in augmented.items()}
                prefixes={arm:[r['input_ids'][:r['prefix_tokens']] for r in rendered[arm]] for arm in ARMS}
            else:
                prefixes={arm:tokenizer([assistant_prefix(r['prompt']) for r in augmented[arm]],
                          add_special_tokens=True,truncation=False)['input_ids'] for arm in ARMS}
            for i,(row,m,p,route) in enumerate(zip(old,prefixes['masked'],prefixes['poi'],roads,strict=True)):
                if common.paired_prefix(m,p,lut)!=len(route)*len(common.FIELDS):
                    raise ValueError('Observed road order or count of paired POI slots differs')
                target=[]
                if labeled:
                    target=row['input_ids'][row['prefix_tokens']:]
                    if (len(target)!=row['target_tokens'] or (task=='next_road' and len(target)!=2)
                            or any(rendered[arm][i]['input_ids'][len(m):]!=target for arm in ARMS)):
                        raise ValueError('Original answer, EOS, or effective target count changed')
                    for name,width in zip(lens,(len(m),len(target),len(m)+len(target)),strict=True):
                        lens[name].append(width)
                ledger.update(np.asarray([row['traj_id'],len(m),len(target)],dtype='<u8').tobytes())
                ledger.update(np.asarray(target,dtype='<u4').tobytes())
            for arm in ARMS:
                path=paths[arm]/filename
                entry=(write_shard(path,rendered[arm]) if labeled else
                       write_unsupported(path,augmented[arm],tokenizer,source['context_capacity']))
                states[arm][support].append(entry)
            counts['eligible' if labeled else 'unsupported']+=len(old)
    if sorted(seen)!=ids.tolist() or counts['eligible']!=(scope['samples'] if task=='given_route' else scope['eligible']):
        raise ValueError('Porto frozen population or target support changed')
    for key in ('eligible','unsupported','poiless_prefix_rows','observed_road_occurrences','positive_historical_poi_rows'):
        counts.setdefault(key,0)
    return dict(arms=states,summary=dict(counts,requested=len(ids),per_arm_total_supervised_tokens=sum(lens['target']),
                paired_layout_and_answer_sha256=ledger.hexdigest(),
                token_lengths={k:summarize_lengths(v) for k,v in lens.items()}))


def sources():
    return sorted(set(code_paths(__file__))|{str(common.CONFIG.relative_to(ROOT))})


def build(a,r,e):
    source = bind(r['pins'],e)
    folder,given,_ = source['given_route']
    config = common.freeze_registry(e)
    bins,provenance = common.load_count_bins(owned(r['pins']['poi_audit']),r['pins']['poi_audit_sha256'],given,e)
    tokenizer,lut = common.get_tokenizer(folder,given,e,a.output)
    pop = owned(given['population_manifest'])
    r.update(protocol=dict(config,variant=VARIANT),poi_provenance=provenance,population=str(pop),
             vocab_size=len(tokenizer),num_roads=len(bins),results={})
    for task in TASKS:
        scope=r['results'][task]={}
        for split in SPLITS:
            ids_path=pop/f'{split}_traj_ids.npy'
            e.check(ids_path,given['source_sha256'][str(ids_path)])
            ids=np.load(ids_path,allow_pickle=False)
            scope[split]=write_split(a.output,task,split,source[task],ids,tokenizer,lut,bins,e)
            dump_json(a.output/'run.json',r)
    r['output_sha256']={str(p.relative_to(a.output)):sha256(p)
                        for p in a.output.rglob('*') if p.is_file() and p.name!='run.json'}


def verify(a,r,e):
    source_record=common.bound_read(a.corpus/'run.json',a.corpus_sha256,e)
    require(source_record,dict(kind=PAIR_KIND,status='completed',city=CITY,variant=VARIANT,seed=SEED,
                               test_dispatch_allowed=False,data_fraction=.1))
    verify_code(source_record,e,sources=sources())
    inputs=bind(source_record['pins'],e)
    poi=owned(source_record['pins']['poi_audit'])
    hist=common.bound_read(poi/'run.json',source_record['pins']['poi_audit_sha256'],e)
    array=poi/'road_poi_counts.npz'
    e.check(array,hist['output_sha256'][array.name])
    with np.load(array,allow_pickle=False) as data:
        counts=np.column_stack([data['total'],*[data['counts_by_key'][:,hist['category_order'].index(f)]
                                            for f in common.FIELDS[1:]]])
    actual={str(path.relative_to(a.corpus)) for path in a.corpus.rglob('*') if path.is_file() and path.name!='run.json'}
    index=source_record['output_sha256']
    if actual!=set(index):
        raise ValueError('Extra or missing paired artifacts')
    for name,digest in index.items():
        path=owned(a.corpus/name)
        if not path.is_relative_to(a.corpus):
            raise ValueError('Pair artifact escaped the adopted corpus')
        e.check(path,digest)
    tok=AutoTokenizer.from_pretrained(a.corpus/'tokenizer',local_files_only=True,trust_remote_code=False)
    stats={}
    for task in TASKS:
        root,source,proof=inputs[task]
        for split in SPLITS:
            original=task_scope(source,task,split)
            pair=source_record['results'][task][split]
            c=Counter()
            for support in ('shards','unsupported_shards'):
                refs=original_shards(root,source,proof,original.get(support,()),e)
                for (_,before),masked,active in zip(refs,pair['arms']['masked'][support],
                                                    pair['arms']['poi'][support],strict=True):
                    m=read_shard(masked,a.corpus,index,e)
                    p=read_shard(active,a.corpus,index,e)
                    verify_layout(before,m,p,c,task,support=='shards',tok,counts)
            s=pair['summary']
            require(s,dict(requested=c['rows'],per_arm_total_supervised_tokens=c['target_tokens'],
                **{n:c[n] for n in ('observed_road_occurrences','poiless_prefix_rows','positive_historical_poi_rows')}))
            stats[task+'/'+split]=dict(c)
    r['checked']=stats


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--operation',choices=('build','verify'),required=True)
    pins=('h2-review','given-terminal','understanding-terminal','poi-audit')
    for name in (*pins,'corpus'):
        cli.add_argument('--'+name,type=Path)
        cli.add_argument('--'+name+'-sha256')
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    fields=tuple(n.replace('-','_') for n in pins)
    build_mode=a.operation=='build'
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!=''
            or any((getattr(a,n) is not None)!=build_mode or bool(getattr(a,n+'_sha256'))!=build_mode for n in fields)
            or (a.corpus is not None)==build_mode or bool(a.corpus_sha256)==build_mode):
        cli.error('Use explicit CPU visibility and disjoint build or verify sources')
    a.output=owned(a.output)
    if a.corpus is not None:
        a.corpus=owned(a.corpus)
    hashes={name:sha256(ROOT/name) for name in sources()}
    e=Evidence()
    r=dict(kind=PAIR_KIND if build_mode else VERIFY_KIND,status='running',city=CITY,variant=VARIANT,seed=SEED,
           population_policy=POLICY,data_fraction=.1,test_dispatch_allowed=False,gpu_hours=0,
           git_revision=revision(),source_code_sha256=hashes,
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],started_utc=common.utcnow())
    if build_mode:
        a.output.mkdir(parents=True,exist_ok=False)
        report=a.output/'run.json'
        r['pins']={k:v for n in fields for k,v in (
            (n,str(owned(getattr(a,n)))),(n+'_sha256',getattr(a,n+'_sha256')))}
    else:
        report=a.output
        with report.open('x') as f:
            f.write('{}\n')
        r.update(checked_corpus=str(a.corpus),checked_run_sha256=a.corpus_sha256)
    dump_json(report,r)
    try:
        (build if build_mode else verify)(a,r,e)
        e.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('POI implementation changed during this operation')
        r.update(status='completed' if build_mode else 'passed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=common.utcnow()
        dump_json(report,r)


if __name__=='__main__':
    main()
