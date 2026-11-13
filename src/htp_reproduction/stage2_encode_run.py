"""Full split real-code export for E3 tasks; no row-limit/pilot/early-model mode."""
import argparse
from contextlib import nullcontext
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .common import ROOT,dump_json,revision,sha256
from .gpu_guard import claim_gpus
from .h1_sources import SPLITS
from .stage2_codec import SIZES
from .stage2_gpu_check import idle
from .stage2_model_source import load_terminal_tokenizer
from .stage2_native_data import NativeStage2Dataset
from .stage2_native_encode import encode_native_batch
from .stage2_prefix import checked_pair,encode_prefix_batch,verified_prefix_batches
from .stage2_segments import road_blocks
from .stage2_text import observed_prefix_text


SOURCES=['src/htp_reproduction/'+n+'.py' for n in ['stage2_encode_run','stage2_model_source',
    'stage2_native_encode','stage2_native_data','stage2_prefix','stage2_encoder','stage2_rqvae',
    'stage2_codec','stage2_segments','stage2_text','stage2_matching','h1_sources','h1_view_sources',
    'h1_views','h1_features','common','gpu_guard','stage2_gpu_check']]+['uv.lock']


def inference_groups(stats):
    """Preserve input order, with <=16 trips and explicit FP32 encoder capacities.

    stats=(selected points, nonempty blocks, maximum points/block). Attention
    uses full selected trip length even for small blocks; no block-local proxy.
    """
    def fits(items):
        n=len(items);width=max(x[0] for x in items)
        return (n<=16 and n*width*width<=2000000
            and sum(x[1] for x in items)*max(x[2] for x in items)<=32768)
    groups=[];group=[]
    for i,stat in enumerate(stats):
        if len(stat)!=3 or min(stat)<0 or not fits([stat]):
            raise ValueError('Single trip exceeds encoder capacity; no sample dropping')
        if group and not fits([stats[j] for j in [*group,i]]):groups.append(group);group=[]
        group.append(i)
    if group:groups.append(group)
    return groups


def new_summary():
    return dict(samples=0,encoded=0,missing_match_input=0,selected_points=0,rq_tuples=0,
        status_counts={},codebook_hits=[[0]*n for n in SIZES])


def add_summary(summary,rows):
    for row in rows:
        status=row['status']
        if status not in {'encoded','missing_match_input'}:raise ValueError('Invalid exported row status')
        summary['samples']+=1;summary[status]+=1;summary['selected_points']+=row['selected_points']
        label=row.get('match_status',status);summary['status_counts'][label]=summary['status_counts'].get(label,0)+1
        if status=='encoded':
            codes=np.asarray(row['codes'])
            if codes.ndim!=2 or codes.shape[1]!=4 or not len(codes) or codes.dtype.kind not in 'iu':
                raise ValueError('Actual four-layer RQ codes required')
            summary['rq_tuples']+=len(codes)
            for j,n in enumerate(SIZES):
                if np.any(codes[:,j]<0) or np.any(codes[:,j]>=n):raise ValueError('Code outside original RQ vocabulary')
                hist=np.bincount(codes[:,j],minlength=n)
                summary['codebook_hits'][j]=(np.asarray(summary['codebook_hits'][j])+hist).tolist()


def codebook_statistics(hits):
    result=[]
    for row in hits:
        h=np.asarray(row,dtype=np.int64);total=int(h.sum())
        if h.ndim!=1 or np.any(h<0):raise ValueError('Nonnegative code occurrence counts required')
        p=h[h>0]/total if total else np.array([])
        result.append(dict(tuples=total,used_codes=int(np.sum(h>0)),vocabulary_size=len(h),
            perplexity=float(np.exp(-np.sum(p*np.log(p)))) if total else None,
            maximum_code_share=float(p.max()) if total else None))
    return result


def native_chunks(dataset):
    for start in range(0,len(dataset),2048):yield [dataset[i] for i in range(start,min(start+2048,len(dataset)))]


def export_chunk(model,payload,*,view,variant,cfg):
    stats=[]
    if view=='full_native':
        rows=payload
        for row in rows:
            r=row['record'];blocks=road_blocks(r['path'],row['occurrence'],r['time_seq'],variant=variant)
            counts=[b.count for b in blocks if b.count]
            stats.append((len(r['gps_seq']),len(counts),max(counts)))
    else:
        views,matches=payload
        for v,m in zip(views,matches,strict=True):
            _,route,occurrence=checked_pair(v,m,cfg['num_roads'])
            if route is None:stats.append((0,0,0))
            elif variant=='E3-a':stats.append((len(v.lonlat),1,len(v.lonlat)))
            else:
                blocks=road_blocks(route,occurrence,v.timestamps_s,variant=variant)
                counts=[b.count for b in blocks if b.count];stats.append((len(v.lonlat),len(counts),max(counts)))
    out=[]
    for group in inference_groups(stats):
        if view=='full_native':
            encoded=encode_native_batch(model,[rows[i] for i in group],variant=variant,mbr=cfg['mbr'],num_roads=cfg['num_roads'])
        else:
            encoded=encode_prefix_batch(model,[views[i] for i in group],[matches[i] for i in group],
                variant=variant,mbr=cfg['mbr'],num_roads=cfg['num_roads'])
            for row in encoded:row['input_text']=observed_prefix_text(row,variant=variant,num_roads=cfg['num_roads'])
        out.extend(encoded)
    return out


def write_encoded_chunk(path,rows,expected_ids):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if [r['traj_id'] for r in rows]!=list(expected_ids):raise ValueError('Encoder changed trip order or identity')
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('x') as handle:
        for row in rows:handle.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    temporary.replace(path)
    return dict(path=str(path),rows=len(rows),sha256=sha256(path))


def execute(args,output,record):
    corpus=ROOT/f'artifacts/corpus/htp_{args.city}_full_corpus_seed42'
    if args.view=='prefix80':
        if args.matching is None:raise ValueError('Completed prefix80 matching path required')
        match=json.loads((args.matching/'run.json').read_text())
        if match.get('status')!='completed':raise ValueError('Wait for complete matching; do not crop native codes')
    model,source,model_provenance=load_terminal_tokenizer(corpus,variant=args.variant,tokenizer_path=args.tokenizer)
    evidence=source['evidence'];cfg=source['cfg']
    if source['city']!=args.city:raise ValueError('Tokenizer city differs')
    if args.view=='full_native':
        native=ROOT/f'artifacts/stage2_native/{args.city}_20261114_attempt1'
        cache=evidence.record(native/'run.json')
        for name,digest in cache['output_sha256'].items():evidence.check(native/name,digest)
    else:evidence.check(args.matching/'run.json')
    record.update(counts=source['counts'],num_roads=cfg['num_roads'],resolved_model_config=cfg,model_provenance=model_provenance,
        source_sha256=evidence.hashes,splits={},precision='Frozen FP32, autocast disabled',
        encoder_batch_policy='Original order, max16 trips, full-trip attention pairs<=2000000, packed block positions<=32768',
        encoder_inputs='Selected normalized GPS, valid lengths, occurrence-derived block IDs only; no decoder/labels',
        decoder='Not executed',training='None; model entirely frozen; original Qwen tokenizer/LLM not loaded',
        no_future_inputs=args.view=='prefix80',reuse_note='E3-a full native corpus must be reused, not rerun')
    if args.gpu is not None:
        record['launch_idle_recheck']=idle(args.gpu);record['cuda_started_monotonic']=time.monotonic()
        model=model.to('cuda:0')
    dump_json(output/'run.json',record)
    for split in SPLITS:
        folder=output/split;folder.mkdir(exist_ok=False);expected=source['ids'][split];seen=set();summary=new_summary();chunks=[]
        if args.view=='full_native':
            dataset=NativeStage2Dataset(native,split,view='full_native',ambiguity_policy='earliest')
            for name,digest in dataset.source['evidence'].hashes.items():evidence.check(name,digest)
            iterator=native_chunks(dataset)
        else:iterator=verified_prefix_batches(corpus,args.matching,split)
        record['splits'][split]=dict(status='running',expected=len(expected),summary=summary,chunks=chunks)
        for index,payload in enumerate(iterator):
            ids=([int(r['record']['traj_id']) for r in payload] if args.view=='full_native'
                else [v.traj_id for v in payload[0]])
            if len(set(ids))!=len(ids) or seen.intersection(ids):raise ValueError('Repeated frozen trip')
            rows=export_chunk(model,payload,view=args.view,variant=args.variant,cfg=cfg)
            chunk=write_encoded_chunk(folder/f'chunk_{index:06d}.jsonl',rows,ids)
            chunks.append(chunk);seen.update(ids);add_summary(summary,rows)
            dump_json(output/'run.json',record)
            print(json.dumps(dict(split=split,encoded_rows=summary['samples'],expected=len(expected))),flush=True)
        if seen!=set(expected.tolist()) or summary['samples']!=len(expected):raise ValueError('Incomplete unique frozen split export')
        if args.view=='prefix80' and summary['status_counts']!=match['splits'][split]['statuses']:
            raise ValueError('Export dropped or changed prefix matching failures')
        summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
        if any(b['tuples']!=summary['rq_tuples'] for b in summary['codebook_statistics']):
            raise ValueError('Per-layer code histogram denominator differs')
        record['splits'][split].update(status='completed',full_unique_coverage=True)
        dump_json(output/'run.json',record)
        if args.view=='full_native':del dataset
    evidence.recheck()
    for split in SPLITS:
        for chunk in record['splits'][split]['chunks']:
            if sha256(chunk['path'])!=chunk['sha256']:raise ValueError('Encoded output changed')
    record.update(full_unique_coverage=sum(source['counts'].values()),formal_hypothesis_result=False,
        limitation='Real frozen-model codes and complete population only. No new SFT, generation, GPS decode or H2 decision.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--variant',choices=['E3-a','E3-b','E3-c'],required=True)
    p.add_argument('--view',choices=['full_native','prefix80'],required=True)
    p.add_argument('--tokenizer',type=Path);p.add_argument('--matching',type=Path)
    p.add_argument('--gpu',type=int);p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.view=='full_native' and args.variant=='E3-a':p.error('Reuse existing complete E3-a native corpus')
    if args.cpu_threads<1 or args.cpu_threads>8:p.error('CPU threads must be 1..8')
    if args.gpu is not None and os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        p.error('Explicit single physical GPU visibility required')
    git=revision();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    torch.set_num_threads(args.cpu_threads)
    record=dict(experiment_id=output.name,kind='stage2_full_encoded_corpus',status='running',
        city=args.city,variant=args.variant,view=args.view,seed=42,git_revision=git,
        device='cpu' if args.gpu is None else f'cuda:physical{args.gpu}',cpu_threads=args.cpu_threads,
        started_utc=datetime.now(timezone.utc).isoformat(),source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_encode_run',*__import__('sys').argv[1:]])
    dump_json(output/'run.json',record)
    try:
        with claim_gpus([args.gpu]) if args.gpu is not None else nullcontext():
            if args.gpu is not None:record['initial_idle']=idle(args.gpu)
            execute(args,output,record)
        for name,digest in record['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Encoding code changed: '+name)
        record['status']='completed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        record.update(elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat(),
            gpu_hours=(time.monotonic()-record.pop('cuda_started_monotonic'))/3600 if 'cuda_started_monotonic' in record else 0.)
        dump_json(output/'run.json',record)


if __name__=='__main__':main()
