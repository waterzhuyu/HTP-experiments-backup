"""Full frozen E5 native/prefix export; authenticated terminal models only."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .h1_sources import SPLITS
from .stage2_encode_run import (SOURCES as BASE_SOURCES, native_chunks, new_summary,
    add_summary, codebook_statistics, write_encoded_chunk)
from .stage2_gpu_check import idle
from .stage2_native_data import NativeStage2Dataset
from .stage2_prefix import verified_prefix_batches
from .stage3_e5 import E5Rule
from .stage3_e5_encoding import export_e5_chunk
from .stage3_e5_model_source import load_terminal_e5
from .stage3_e5_training import _code_paths

SOURCES=sorted(set(BASE_SOURCES+[
    'src/htp_reproduction/'+n+'.py' for n in [
        'stage3_e5_encode_run','stage3_e5_encoding','stage3_e5_model_source',
        'stage3_e5','stage3_e5_io','stage3_e5_training','stage2_generation_decode',
        'stage2_decode','stage2_train','stage2_vector_check']]+
    [str(p.relative_to(ROOT)) for p in _code_paths()]))


def pin_matching(path,source):
    """Pin all matching inputs/outputs, including previously consumed shards."""
    path=Path(path).resolve();e=source['evidence']
    r=e.record(path/'run.json')
    if (r.get('kind')!='stage2_matching_full-prefix' or r.get('status')!='completed'
            or r.get('view')!='prefix80' or r.get('seed')!=42 or r.get('batch_size')!=2048
            or r.get('city')!=source['city'] or r.get('counts')!=source['counts']):
        raise ValueError('Completed matching-city full prefix80 source required')
    for name,digest in r['source_sha256'].items():
        previous=e.hashes.get(str(Path(name).resolve()))
        if previous is not None and previous!=digest:
            raise ValueError('Matching source differs from authenticated model/data chain')
        e.check(name,digest)
    for name,digest in r['source_code_sha256'].items():e.check(ROOT/name,digest)
    network=Path(r['network_path']).resolve()
    e.check(network/'run.json',r['network_manifest_sha256'])
    net=e.record(network/'run.json')
    if net.get('kind')!='stage2_static_matching_network' or net.get('status')!='completed':
        raise ValueError('Completed static matching network required')
    for name,digest in net['source_sha256'].items():e.check(name,digest)
    for name,digest in net['output_sha256'].items():e.check(network/name,digest)
    for split in SPLITS:
        m=r['splits'][split];n=source['counts'][split]
        if (m.get('status')!='completed' or m.get('unique_full_coverage') is not True
                or m.get('samples')!=n or len(m['chunks'])!=math.ceil(n/2048)):
            raise ValueError('Full matching split coverage required')
        for i,chunk in enumerate(m['chunks']):
            directory=path/split/f'chunk_{i:06d}'
            if Path(chunk['path']).resolve()!=directory:
                raise ValueError('Unexpected matching shard path')
            e.check(directory/'run.json',chunk['manifest_sha256'])
            c=e.record(directory/'run.json')
            if c.get('status')!='completed' or c.get('rows')!=min(2048,n-i*2048) or c.get('omp') is not False:
                raise ValueError('Matching chunk completion/coverage differs')
            e.check(directory/'input.csv',c['input_sha256'])
            for name,digest in c['output_sha256'].items():
                child=(directory/name).resolve()
                if child.parent!=directory:raise ValueError('Unexpected matching output path')
                e.check(child,digest)
            if 'matches.jsonl' not in c['output_sha256']:
                raise ValueError('Matching output identity file missing')
    return r


def export_split(model,iterator,*,source,split,view,rule,folder,progress,expected_statuses=None):
    """Exhaust a complete source; failures remain rows in the same denominator."""
    expected=set(source['ids'][split].tolist())
    if len(expected)!=source['counts'][split]:raise ValueError('Frozen split ID population differs')
    folder=Path(folder);folder.mkdir(exist_ok=False)
    seen=set();summary=new_summary();chunks=[]
    state=dict(status='running',expected=len(expected),summary=summary,chunks=chunks)
    progress(state)
    for i,payload in enumerate(iterator):
        ids=([int(r['record']['traj_id']) for r in payload] if view=='full_native'
             else [v.traj_id for v in payload[0]])
        if (len(ids)!=min(2048,len(expected)-len(seen)) or not ids
                or len(set(ids))!=len(ids) or seen.intersection(ids) or not set(ids)<=expected):
            raise ValueError('Repeated, incomplete or out-of-split frozen export shard')
        rows=export_e5_chunk(model,payload,view=view,rule=rule,cfg=source['cfg'])
        chunks.append(write_encoded_chunk(folder/f'chunk_{i:06d}.jsonl',rows,ids))
        seen.update(ids);add_summary(summary,rows);progress(state)
    if seen!=expected or summary['samples']!=len(expected):
        raise ValueError('Incomplete unique frozen split export')
    if view=='prefix80' and summary['status_counts']!=expected_statuses:
        raise ValueError('Export changed matching failure population')
    summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
    if any(b['tuples']!=summary['rq_tuples'] for b in summary['codebook_statistics']):
        raise ValueError('Code histogram denominators differ')
    state.update(status='completed',full_unique_coverage=True)
    progress(state)
    return state


def execute(a,output,record):
    corpus=ROOT/f'artifacts/corpus/htp_{a.city}_full_corpus_seed42'
    config_sha=sha256(a.rules_config);config=json.loads(a.rules_config.read_text())
    rule=None if a.rule=='road_only' else E5Rule(**config['rules'][a.rule])
    model,source,rule,provenance=load_terminal_e5(corpus,a.tokenizer,
        expected_rule=rule,paired_protocol_path=a.paired_protocol)
    if source['city']!=a.city:raise ValueError('Tokenizer city differs')
    e=source['evidence'];e.check(a.rules_config,config_sha)
    native=ROOT/f'artifacts/stage2_native/{a.city}_20261114_attempt1'
    match=pin_matching(a.matching,source) if a.view=='prefix80' else None
    record.update(counts=source['counts'],num_roads=source['cfg']['num_roads'],
        resolved_model_config=source['cfg'],rule=None if rule is None else asdict(rule),
        model_provenance=provenance,source_sha256=e.hashes,splits={},
        precision='Frozen FP32, autocast disabled; codebook_hit restored after each batch',
        encoder_batch_policy='Original order,max16trips,full-trip attention pairs<=2000000,packed block positions<=32768; oversize fails,never drops',
        encoder_inputs='Selected MBR GPS,valid lengths,selected occurrence rule block IDs only',
        prefix_policy='floor(4N/5) raw GPS independently matched; open last block re-encoded; shared match_failed marker retains failures',
        decoder='Not executed; original decoder labels inaccessible to encoder',
        training='None; authenticated own complete100epoch model entirely frozen; no Qwen model loaded',
        no_future_inputs=a.view=='prefix80',actual_budget_matched=False,
        formal_hypothesis_result=False,scientific_gate_verified=False)
    if a.gpu is not None:
        record['launch_idle_recheck']=idle(a.gpu);record['cuda_started_monotonic']=time.monotonic()
        model=model.to('cuda:0')
    dump_json(output/'run.json',record)
    for split in SPLITS:
        if a.view=='full_native':
            dataset=NativeStage2Dataset(native,split,view='full_native',ambiguity_policy='earliest')
            for name,digest in dataset.source['evidence'].hashes.items():e.check(name,digest)
            iterator=native_chunks(dataset)
        else:iterator=verified_prefix_batches(corpus,a.matching,split)
        def progress(state):
            record['splits'][split]=state
            dump_json(output/'run.json',record)
            print(json.dumps(dict(split=split,status=state['status'],
                rows=state['summary']['samples'],expected=state['expected'])),flush=True)
        export_split(model,iterator,source=source,split=split,view=a.view,rule=rule,
            folder=output/split,progress=progress,
            expected_statuses=None if match is None else match['splits'][split]['statuses'])
        if a.view=='full_native':del dataset
    e.recheck()
    for split in SPLITS:
        for chunk in record['splits'][split]['chunks']:
            if sha256(chunk['path'])!=chunk['sha256']:raise ValueError('Encoded output changed during run')
    record.update(full_unique_coverage=sum(source['counts'].values()),verified_source_files=len(e.hashes),
        limitation='Complete actual codes and coverage only; no independent encoder replay, model fitting, SFT, generation/GPS quality, same-budget claim or E5 decision.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',required=True,choices=['chengdu','porto'])
    p.add_argument('--view',required=True,choices=['full_native','prefix80'])
    p.add_argument('--tokenizer',required=True,type=Path)
    p.add_argument('--paired-protocol',required=True,type=Path)
    p.add_argument('--rule',required=True,choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'])
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--matching',type=Path);p.add_argument('--gpu',type=int)
    p.add_argument('--cpu-threads',type=int,default=1);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if (a.view=='prefix80')!=(a.matching is not None):p.error('Only prefix80 requires its complete matching directory')
    if not 1<=a.cpu_threads<=8:p.error('CPU threads must be1..8')
    if a.gpu is None and os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU export requires explicit empty CUDA_VISIBLE_DEVICES')
    if a.gpu is not None and (a.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu)):
        p.error('Explicit single physical GPU visibility required')
    git=revision();output=a.output.resolve()
    if not output.is_relative_to(ROOT/'artifacts'):p.error('Large encoded artifacts must stay in remote workspace artifacts')
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    torch.set_num_threads(a.cpu_threads)
    record=dict(experiment_id=output.name,kind='stage3_e5_full_encoded_corpus',status='running',
        city=a.city,view=a.view,rule_name=a.rule,seed=42,git_revision=git,
        device='cpu' if a.gpu is None else f'cuda:physical{a.gpu}',cpu_threads=a.cpu_threads,
        started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(output/'run.json',record)
    try:
        with claim_gpus([a.gpu]) if a.gpu is not None else nullcontext():
            if a.gpu is not None:record['initial_idle']=idle(a.gpu)
            execute(a,output,record)
        for name,digest in record['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Encoding code changed: '+name)
        record['status']='completed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        record.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
            gpu_hours=(time.monotonic()-record.pop('cuda_started_monotonic'))/3600 if 'cuda_started_monotonic' in record else 0.)
        dump_json(output/'run.json',record)


if __name__=='__main__':main()
