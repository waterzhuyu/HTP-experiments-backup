"""Pack the complete common E4 generation and next-road TRAIN stream."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import CONFIG
from . import stage3_e4_pilot10_student_inputs as aligned
from .stage3_e4_start_pilot10_data import SEED, TZ
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_preflight import read_pool
from .stage4_pilot10_train_packet import write_packet_task
from .stage4_pilot10_train_stream import PackedTask

KIND = 'stage3_e4_pilot10_train_packet'
G, U = aligned.TASKS


def generation_source(r, e):
    source, = [Path(name) for name in r['source_sha256'] if name.endswith('/run.json')
               and Path(name).parent.name.startswith('stage2_')
               and 'given_route_corpus' in Path(name).parent.name]
    given = aligned.checked(source,r['source_sha256'][str(source)],e)
    aligned.require(given,dict(kind='stage2_pilot10_task_corpus',status='completed',city=r['city'],
                               variant='E3-c',task=G,population_manifest=r['population_manifest'],
                               seed=SEED,test_dispatch_allowed=False))
    return source.parent,given


def pack(a, r, e):
    source = aligned.checked(a.aligned/'run.json',a.aligned_sha256,e)
    aligned.require(source,dict(kind=aligned.KIND,status='completed',city=a.city,variant='E3-c',seed=SEED,
                                policy=POLICY,data_fraction=.1,test_dispatch_allowed=False))
    verify_code(source,e,sources=code_paths(aligned.__file__))
    align_path = a.aligned/'alignment.npz'
    e.check(align_path,source['output_sha256'][align_path.name])
    with np.load(align_path,allow_pickle=False) as arrays:
        canonical = arrays['traj_ids']
        road_counts = np.diff(arrays['offsets'])
        prefixes = arrays['prefix_lengths']
        completion = arrays['target_lengths']
    manifest = owned(Path(source['population_manifest']))/'train_traj_ids.npy'
    e.check(manifest,source['source_sha256'].get(str(manifest)))
    if not np.array_equal(canonical,np.load(manifest,allow_pickle=False)):
        raise ValueError('Complete frozen E4 TRAIN generation identities required')
    folder,given = generation_source(source,e)
    prefix = 'tokenizer/'
    assets = {k:v for k,v in given['output_sha256'].items() if k.startswith(prefix)}
    assets['shared_vocabulary.json'] = given['output_sha256']['shared_vocabulary.json']
    vocabulary = aligned.checked(folder/'shared_vocabulary.json',assets['shared_vocabulary.json'],e)
    for name,digest in assets.items():
        path = folder/name
        e.check(path,digest)
        dest = a.output/name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,dest)
        if sha256(dest)!=digest:
            raise ValueError('E4 tokenizer copy differs')
    capacity = given['context_capacity']
    vocab = vocabulary['vocabulary_size']
    eos = 151645
    g = given['splits']['train']
    u = source['next_road']['train']
    next_ids,_ = read_pool(u['shards'],u['eligible'],source['source_sha256'],e)
    metadata = {}
    for task,block,wanted,total in ((G,g,canonical,g['samples']),(U,u,next_ids,u['eligible'])):
        metadata[task] = write_packet_task(a.output,task,wanted,block['shards'],total,source['source_sha256'],
                                         canonical,capacity,vocab,eos,e)
    packets = {task:PackedTask(a.output/task,m,vocab,capacity,eos) for task,m in metadata.items()}
    gen, views = packets[G],packets[U]
    if (not np.array_equal(gen.ids,canonical) or not np.array_equal(gen.prefix_tokens,prefixes)
            or not np.array_equal(gen.target_tokens,completion) or not np.all(views.target_tokens==2)):
        raise ValueError('Shared SFT boundaries differ from verified E4 inputs')
    counts = [len(x.ids) for x in (gen,views)]
    target = np.r_[gen.target_tokens,views.target_tokens]
    contexts = np.r_[gen.context_tokens,views.context_tokens]
    roads = np.r_[road_counts,np.zeros(counts[1],dtype=np.int64)]
    size = CONFIG['effective_batch']
    epochs = CONFIG['epochs']
    plan = np.stack([torch.randperm(sum(counts),generator=torch.Generator().manual_seed(SEED+h)).numpy()
                     for h in range(epochs)])
    planned_steps = epochs*math.ceil(sum(counts)/size)
    steps = []
    for epoch,schedule in enumerate(plan):
        for lo in range(0,len(schedule),size):
            i = schedule[lo:lo+size]
            steps.append((epoch+1,len(i),int(target[i].sum()),int(contexts[i].sum()),
                          int((i<counts[0]).sum()),int(roads[i].sum())))
    with (a.output/'schedule.npy').open('xb') as f:
        np.save(f,plan,allow_pickle=False)
    with (a.output/'steps.npy').open('xb') as f:
        np.save(f,np.asarray(steps,dtype='<i8'),allow_pickle=False)
    e.recheck()
    r.update(population_manifest=source['population_manifest'],assets=assets,training_packets=metadata,num_roads=given['num_roads'],
             vocabulary_size=vocab,context_capacity=capacity,eos_token_id=eos,pad_token_id=eos,
             only_train=True,shared_tasks=list(aligned.TASKS),schedule_shape=list(plan.shape),
             planned_updates=planned_steps,epoch_generation_rows=counts[0],epoch_next_road_rows=counts[1],
             epoch_target_tokens=int(target.sum()),epoch_context_tokens=int(contexts.sum()),
             epoch_aligned_road_occurrences=int(roads.sum()),arms=list(aligned.ARMS),
             source_sha256=e.hashes.copy(),output_sha256={
                 str(p.relative_to(a.output)):sha256(p) for p in a.output.rglob('*')
                 if p.is_file() and p.name!='run.json'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=TZ,required=True)
    p.add_argument('--aligned',type=Path,required=True)
    p.add_argument('--aligned-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('E4 packing is CPU only')
    a.aligned,a.output=owned(a.aligned),owned(a.output)
    git=revision()
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    begun=time.monotonic()
    r=dict(kind=KIND,status='running',city=a.city,variant='E3-c',seed=SEED,policy=POLICY,data_fraction=.1,
           git_revision=git,source_code_sha256=hashes,aligned=str(a.aligned),aligned_sha256=a.aligned_sha256,
           device='cpu',gpu_hours=0,test_dispatch_allowed=False,opened_weak_values=False,
           schedule='Two seed42/43 full permutations over all G rows plus all labeled next-road TRAIN rows; tail retained',
           step_columns=['epoch','samples','answer_tokens','context_tokens','given_route_rows','road_occurrences'],
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
           started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json',r)
    try:
        pack(a,r,Evidence())
        if any(sha256(ROOT/k)!=h for k,h in hashes.items()):
            raise ValueError('E4 training packet code changed')
        r['status']='completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-begun)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
