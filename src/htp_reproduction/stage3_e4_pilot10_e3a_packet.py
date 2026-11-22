"""Prepare the three E4 arms on the certified E3-a stage-two reference."""

import argparse
from datetime import datetime, timezone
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
from .stage2_text import shared_special_tokens
from .stage3_e4_pilot10_student_inputs import ARMS, LOSS_WEIGHTS, checked, require, weak_train
from .stage3_e4_start_pilot10_data import KIND as TEACHER_INPUTS_KIND, SEED, TEACHERS, TZ
from . import stage3_e4_start_pilot10_data as start
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_preflight import load_stage4_producer, read_pool
from .stage4_pilot10_train_packet import write_packet_task
from .stage4_pilot10_train_stream import PackedTask

KIND = 'stage3_e4_pilot10_e3a_train_packet'
VARIANT = 'E3-a'
GENERATE = 'given_route'
UNDERSTAND = ('next_road', 'congestion', 'abnormal_stop')
TASKS = (GENERATE, *UNDERSTAND)
EVAL_EXCLUDED = ('travel_type',)


def read_sources(a, e):
    review = checked(a.h2_review, a.h2_review_sha256, e)
    require(review, dict(kind='stage2_pilot10_h2_destination_gate_review', status='completed',
                         downstream_reference=VARIANT))
    fixed = dict(city=a.city, seed=SEED, data_fraction=.1, test_dispatch_allowed=False)
    t = checked(a.occurrences/'run.json', a.occurrences_sha256, e)
    require(t, dict(fixed, kind=TEACHER_INPUTS_KIND, status='completed', phase='completed', policy=POLICY))
    verify_code(t, e, sources=sorted(set(code_paths(start.__file__)) | {str(TEACHERS.relative_to(ROOT))}))
    g = checked(a.given_proof, a.given_proof_sha256, e)
    require(g, dict(fixed, kind='stage2_pilot10_task_terminal_verification', status='passed',
                    task=GENERATE, variant=VARIANT, population_policy=POLICY))
    folder = owned(g['corpus'])
    given = checked(folder/'run.json', g['source_run_sha256'], e)
    require(given, dict(fixed, kind='stage2_pilot10_task_corpus', status='completed', task=GENERATE,
                        variant=VARIANT, view='full_native', population_manifest=t['population_manifest'],
                        population_policy=POLICY))
    u, up = load_stage4_producer(a.understanding_proof, a.understanding_proof_sha256,
        'stage4_pilot10_understanding_corpora_verification', a.city, VARIANT, e)
    require(u, dict(fixed, kind='stage4_pilot10_understanding_corpora', status='completed', variant=VARIANT,
                    population_manifest=t['population_manifest'], population_policy=POLICY,
                    counts=given['counts'], num_roads=given['num_roads']))
    return t, folder, given, g, u, up


def teacher_layout(a, t, given, e):
    ids_path = owned(Path(t['population_manifest']))/'train_traj_ids.npy'
    e.check(ids_path, t['source_sha256'][str(ids_path)])
    canonical = np.load(ids_path, allow_pickle=False)
    source = a.occurrences/'train_occurrences.npz'
    e.check(source, t['output_sha256'][source.name])
    with np.load(source, allow_pickle=False) as z:
        ids, offsets, roads = (z[k] for k in ('traj_ids', 'offsets', 'road_ids'))
    if (ids.ndim != 1 or len(ids) != given['counts']['train'] or not np.array_equal(ids, canonical)
            or np.any(np.diff(ids) <= 0) or offsets.shape != (len(ids)+1,) or offsets[0] != 0
            or offsets[-1] != len(roads) or np.any(np.diff(offsets) <= 0)
            or roads.ndim != 1 or np.any((roads < 0) | (roads >= given['num_roads']))):
        raise ValueError('Teacher TRAIN positions differ from the canonical E3-a population')
    return ids, offsets, roads


def copy_tokenizer(out, folder, given, proof, e):
    assets = {k:v for k,v in given['output_sha256'].items() if k.startswith('tokenizer/')}
    if set(assets) != {str(p.relative_to(folder)) for p in (folder/'tokenizer').iterdir() if p.is_file()}:
        raise ValueError('Frozen tokenizer inventory differs')
    assets['shared_vocabulary.json'] = given['output_sha256']['shared_vocabulary.json']
    for name, digest in assets.items():
        src = folder/name
        if proof['verified_artifact_sha256'].get(str(src)) != digest:
            raise ValueError('Tokenizer artifact missing from the certified E3-a source')
        e.check(src, digest)
        dest = out/name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
        if sha256(dest) != digest:
            raise ValueError('Copied tokenizer differs')
    vocab = e.record(folder/'shared_vocabulary.json')
    tokens = shared_special_tokens(given['num_roads'])
    if vocab['added_tokens'] != tokens:
        raise ValueError('Expected the shared E3 tokenizer inventory')
    begin = tokens.index('<road_0>')
    symbols = np.asarray(vocab['added_ids'][begin:begin+given['num_roads']], dtype=np.int64)
    if len(symbols) != given['num_roads'] or np.any(np.diff(symbols) != 1):
        raise ValueError('Expected contiguous road atom IDs')
    return vocab['vocabulary_size'], symbols


def align_roads(out, gen, ids, offsets, roads, symbols):
    if not np.array_equal(gen.ids, ids):
        raise ValueError('Generation TRAIN differs from the authenticated teacher population')
    slots = np.empty(len(roads), dtype=np.int32)
    for i, prefix in enumerate(gen.prefix_tokens):
        payload = gen.tokens(i)
        road = (payload >= symbols[0]) & (payload <= symbols[-1])
        pos = np.flatnonzero(road[:prefix])
        span = slice(*offsets[i:i+2])
        if not np.array_equal(payload[pos], symbols[roads[span]]) or road[prefix:].any():
            raise ValueError(f'E3-a route atom order differs for TRAIN trip {ids[i]}')
        slots[span] = pos
    with (out/'alignment.npz').open('xb') as f:
        np.savez(f, traj_ids=ids, offsets=offsets, road_ids=roads, prefix_road_positions=slots,
                 prefix_lengths=gen.prefix_tokens, target_lengths=gen.target_tokens)


def write_schedule(out, packed, road_counts):
    targets = np.concatenate([p.target_tokens for p in packed])
    contexts = np.concatenate([p.context_tokens for p in packed])
    n = len(targets)
    g = np.arange(n) < len(road_counts)
    roads = np.zeros(n, dtype=np.int64)
    roads[g] = road_counts
    schedule = []
    ledger = []
    size = CONFIG['effective_batch']
    for epoch in range(CONFIG['epochs']):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(SEED+epoch)).numpy()
        schedule.append(order)
        for lo in range(0, n, size):
            rows = order[lo:lo+size]
            ledger.append((epoch+1,len(rows),int(targets[rows].sum()),int(contexts[rows].sum()),
                           int(g[rows].sum()),int(roads[rows].sum())))
    for name, value in (('schedule',schedule), ('steps',ledger)):
        with (out/(name+'.npy')).open('xb') as f:
            np.save(f, np.asarray(value, dtype='<i8'), allow_pickle=False)
    return len(ledger), [len(schedule),n], int(targets.sum()), int(contexts.sum())


def execute(a, r, e):
    t, folder, given, gp, u, up = read_sources(a, e)
    ids, offsets, roads = teacher_layout(a, t, given, e)
    vocab, symbols = copy_tokenizer(a.output, folder, given, gp, e)
    if (u['vocabulary_size'] != vocab or u['context_capacity'] != given['context_capacity']
            or owned(u['tokenizer']) != folder/'tokenizer'
            or any(u['source_sha256'].get(str(folder/name)) != digest
                   for name, digest in given['output_sha256'].items()
                   if name.startswith('tokenizer/') or name == 'shared_vocabulary.json')):
        raise ValueError('Generation and understanding sources have different tokenizer contracts')
    capacity, eos = given['context_capacity'], 151645
    g = given['splits']['train']
    gs = gp['verified_artifact_sha256']
    us = up['source_sha256']
    meta = {GENERATE: write_packet_task(a.output, GENERATE, ids, g['shards'], g['samples'], gs,
                                        ids, capacity, vocab, eos, e)}
    for task in UNDERSTAND:
        scope = u['splits']['train'][task]
        eligible, cost = read_pool(scope['shards'], scope['eligible'], us, e)
        if (scope['requested'] != len(ids) or len(eligible)+scope['unsupported'] != len(ids)
                or np.any(np.diff(eligible) <= 0) or np.any(cost[:,0] != 2)):
            raise ValueError(f'Invalid independently verified E3-a {task} TRAIN support')
        meta[task] = write_packet_task(a.output, task, eligible, scope['shards'], scope['eligible'], us,
                                      ids, capacity, vocab, eos, e)
    packed = [PackedTask(a.output/task, meta[task], vocab, capacity, eos) for task in TASKS]
    align_roads(a.output, packed[0], ids, offsets, roads, symbols)
    n, shape, tokens, context = write_schedule(a.output, packed, np.diff(offsets))
    labels, classes, counts, field = weak_train(a, e, dict(city=a.city, seed=SEED, data_fraction=.1,
        test_dispatch_allowed=False), t['population_manifest'], ids)
    with (a.output/'weak_train.npz').open('xb') as f:
        np.savez(f, traj_ids=ids, label_indices=labels, class_ids=classes)
    if any(p.endswith('/validation_labels.npz') or '/travel_type/' in p for p in e.hashes):
        raise ValueError('Held-out travel-type data cannot enter E4')
    e.recheck()
    r.update(population_manifest=t['population_manifest'], teacher_inputs_sha256=a.occurrences_sha256,
             given_run=str(folder), given_proof_sha256=a.given_proof_sha256,
             understanding_proof_sha256=a.understanding_proof_sha256, training_packets=meta,
             num_roads=given['num_roads'], vocabulary_size=vocab, context_capacity=capacity,
             eos_token_id=eos, pad_token_id=eos, planned_updates=n, schedule_shape=shape,
             epoch_target_tokens=tokens, epoch_context_tokens=context, epoch_aligned_road_occurrences=len(roads),
             validation_requested={GENERATE: given['counts']['validation'], **{
                 task: u['splits']['validation'][task]['requested'] for task in UNDERSTAND}},
             validation_supported={GENERATE: given['counts']['validation'], **{
                 task: u['splits']['validation'][task]['eligible'] for task in UNDERSTAND}},
             weak=dict(field=field, class_ids=classes.tolist(), train_counts=counts.tolist(),
                       split='train', training_arm='distill_weak', labels_are_prompt_input=False),
             source_sha256=e.hashes, output_sha256={str(p.relative_to(a.output)):sha256(p)
                 for p in a.output.rglob('*') if p.is_file() and p!=a.output/'run.json'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=TZ, required=True)
    fields = ('h2-review','occurrences','given-proof','understanding-proof','weak')
    for name in fields:
        p.add_argument('--'+name, type=Path, required=True)
        p.add_argument('--'+name+'-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('E4 packet preparation requires empty CUDA visibility')
    for name in (*fields,'output'):
        key = name.replace('-','_')
        setattr(a, key, owned(getattr(a, key)))
    git = revision()
    hashes = {name:sha256(ROOT/name) for name in code_paths(__file__)}
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    r = dict(kind=KIND,status='running',city=a.city,variant=VARIANT,seed=SEED,policy=POLICY,data_fraction=.1,
             git_revision=git,source_code_sha256=hashes,device='cpu',gpu_hours=0,
             test_dispatch_allowed=False,only_train=True,arms=list(ARMS),shared_tasks=list(TASKS),
             loss_weights=LOSS_WEIGHTS,excluded_evaluation_tasks=list(EVAL_EXCLUDED),
             h2_review_sha256=a.h2_review_sha256,
             step_columns=['epoch','samples','answer_tokens','context_tokens','given_route_rows','road_occurrences'],
             schedule='Two seed42/43 full permutations over all eligible task rows, including tail updates',
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json', r)
    try:
        execute(a, r, Evidence())
        if any(sha256(ROOT/name) != h for name,h in hashes.items()):
            raise ValueError('E4 packet producer code changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 elapsed_seconds=time.monotonic()-started)
        dump_json(a.output/'run.json', r)


if __name__ == '__main__':
    main()
