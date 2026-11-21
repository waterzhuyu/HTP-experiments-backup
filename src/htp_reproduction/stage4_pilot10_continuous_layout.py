"""Validate continuous-replacement slots on the exact H4 TRAIN and VAL prompts."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_codec import SIZES
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import REFERENCE, REFERENCE_SHA
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_od_corpus import audited_native
from .stage4_pilot10_token_initialization import token_ids
from .stage4_pilot10_train_stream import ALL_TASKS, JointTrainPacket
from .stage4_pilot10_u_source import U_TASKS, NATIVE_TASKS, audited_prefix, encoded_chunks
from .stage4_pilot10_val_inputs import ValidationPacket

KIND = 'stage4_pilot10_continuous_input_plan'
VIEWS = {task: 'full_native' if task in NATIVE_TASKS else 'prefix80' for task in U_TASKS}
SEED = 42
WIDTH = 64
OUTPUT_ATOMS = 4


def slot_positions(prefix, code_rows, token_starts):
    """Find contiguous ordered RQ atoms and confirm the row of every occurrence."""
    start = token_starts[0]
    stop = token_starts[-1] + SIZES[-1]
    flat = np.flatnonzero((prefix >= start) & (prefix < stop))
    if len(flat) != OUTPUT_ATOMS * len(code_rows):
        raise ValueError('Continuous supports must exactly match the original prompt RQ atoms')
    positions = flat.reshape(-1, OUTPUT_ATOMS)
    if len(positions) and (not np.all(np.diff(positions, axis=1) == 1)
                           or not np.array_equal(prefix[positions] - token_starts, code_rows)):
        raise ValueError('A four-layer RQ tuple is out of order or belongs to a different observed trajectory')
    return positions


def certified_codes(source, ids, split, evidence):
    directory, meta, _ = source
    offsets = np.zeros(len(ids) + 1, dtype='<i8')
    codes = np.empty((meta['splits'][split]['summary']['rq_tuples'], OUTPUT_ATOMS), dtype=np.uint8)
    cursor = offset = 0
    for rows in encoded_chunks(directory, meta, split, evidence):
        n = len(rows)
        if [r['traj_id'] for r in rows] != ids[cursor:cursor + n].tolist():
            raise ValueError('Certified encoding trip order differs from the frozen population')
        for row in rows:
            values = row['codes'] or []
            if values:
                codes[offset:offset + len(values)] = values
            offset += len(values)
            cursor += 1
            offsets[cursor] = offset
    if (cursor, offset) != (len(ids), len(codes)):
        raise ValueError('Certified code support population differs')
    return offsets, codes


def projection(hidden):
    random = np.random.default_rng(SEED)
    tables = []
    for _ in range(OUTPUT_ATOMS):
        q, r = np.linalg.qr(random.standard_normal((hidden, WIDTH)), mode='reduced')
        q *= np.where(np.diag(r) < 0., -1., 1.)
        tables.append(q.T.astype('<f4'))
    return np.stack(tables)


def freeze_split(a, r, train, val, view_sources, evidence, manifest, token_starts, split):
    source_ids = manifest / f'{split}_traj_ids.npy'
    ids = np.load(source_ids, allow_pickle=False)
    view_tables = {v: certified_codes(source, ids, split, evidence) for v, source in view_sources.items()}
    if split == 'validation' and not np.array_equal(ids, val.ids):
        raise ValueError('Own complete frozen VAL population required')
    result = r['splits'][split] = {}
    for task in U_TASKS:
        if split == 'train':
            task_id = ALL_TASKS.index(task)
            packed = train.tasks[task_id]
            task_ids = packed.ids
            prompts = (packed.tokens(i)[:int(packed.prefix_tokens[i])] for i in range(len(task_ids)))
        else:
            task_ids = val.ids
            prompts = (np.asarray(row['input_ids'], dtype=np.int32) for batch in val.batches(task, 256) for row in batch)
        row_indices = np.searchsorted(ids, task_ids)
        if np.any(row_indices >= len(ids)) or not np.array_equal(ids[row_indices], task_ids):
            raise ValueError('Language request lacks the certified trajectory observation')
        offsets, codes = view_tables[VIEWS[task]]
        sizes = offsets[row_indices + 1] - offsets[row_indices]
        ends = np.concatenate(([0], np.cumsum(sizes, dtype='<i8')))
        dest = a.output / split / task
        dest.mkdir(parents=True)
        mem = np.lib.format.open_memmap(dest / 'positions.npy', mode='w+', dtype='<i4',
                                        shape=(int(ends[-1]), OUTPUT_ATOMS))
        seen = 0
        for i, (prefix, src) in enumerate(zip(prompts, row_indices, strict=True)):
            positions = slot_positions(prefix, codes[offsets[src]:offsets[src + 1]], token_starts)
            mem[ends[i]:ends[i + 1]] = positions
            seen += 1
        if seen != len(task_ids):
            raise ValueError('Missing language prompt in the paired layout')
        mem.flush()
        del mem
        np.save(dest / 'trip_ids.npy', np.asarray(task_ids, dtype='<i8'), allow_pickle=False)
        np.save(dest / 'offsets.npy', ends.astype('<i8', copy=False), allow_pickle=False)
        result[task] = dict(rows=seen, support_tuples=int(ends[-1]), no_rq_rows=int((sizes == 0).sum()),
                            input_view=VIEWS[task], replaced_prompt_slots=int(ends[-1]) * OUTPUT_ATOMS,
                            output_sha256={n: sha256(dest / n) for n in ('positions.npy', 'trip_ids.npy', 'offsets.npy')})
        dump_json(a.output / 'run.json', r)
        print(split, task, result[task]['rows'], result[task]['support_tuples'], flush=True)


def execute(a, r):
    train = JointTrainPacket(a.train_packet, a.train_packet_sha256)
    val = ValidationPacket(a.val_packet, a.val_packet_sha256)
    evidence = train.evidence
    city, variant = train.record['city'], train.record['variant']
    if (city, variant) != (val.record['city'], val.record['variant']):
        raise ValueError('TRAIN and VAL must use their own city and tokenizer')
    for path, digest in val.evidence.hashes.items():
        evidence.check(path, digest)
    for path, digest in val.record['tokenizer_files'].items():
        if train.record['output_sha256'].get(path) != digest:
            raise ValueError('Exact same original Qwen vocabulary required')
    manifest = ROOT / 'artifacts/pilot10' / f'stage234_{city}_pilot10_population_seed42_attempt1'
    counts = {}
    for split in ('train', 'validation'):
        path = manifest / f'{split}_traj_ids.npy'
        evidence.check(path)
        counts[split] = len(np.load(path, mmap_mode='r', allow_pickle=False))
    native = audited_native(city, variant, counts, train.record['num_roads'], evidence)
    prefix = audited_prefix(city, variant, counts, train.record['num_roads'], evidence)
    vocabulary = evidence.record(train.root / 'shared_vocabulary.json')
    rq_ids = token_ids(vocabulary)
    if rq_ids != list(range(rq_ids[0], rq_ids[0] + sum(SIZES))):
        raise ValueError('The fixed RQ atom lookup does not match the original contiguous token ranges')
    token_starts = rq_ids[0] + np.cumsum((0, *SIZES[:-1]))
    evidence.check(REFERENCE, REFERENCE_SHA)
    base = evidence.record(REFERENCE)['checkpoint_contract']
    config_direct = BASE_MODEL / 'config.json'
    evidence.check(config_direct, base['base_model_files_sha256']['config.json'])
    config = evidence.record(config_direct)
    hidden = config['hidden_size']
    projected = projection(hidden)
    gram = projected @ projected.transpose(0, 2, 1)
    error = float(np.abs(gram - np.eye(WIDTH)[None]).max())
    if error > 2e-6:
        raise ValueError('Each of the four fixed projection tables must preserve latent geometry')
    np.save(a.output / 'projection.npy', projected, allow_pickle=False)
    r.update(city=city, variant=variant, counts=counts, original_vocab_size=train.record['vocabulary_size'],
             axes=['rq_atom', 'encoder_width', 'language_width'], projection_shape=list(projected.shape),
             projection_sha256=sha256(a.output / 'projection.npy'), projection_orthogonality_error=error,
             projection_target_l2=float(config['initializer_range'] * np.sqrt(hidden)))
    for split in ('train', 'validation'):
        freeze_split(a, r, train, val, dict(full_native=native, prefix80=prefix), evidence, manifest, token_starts, split)
    for path, digest in val.evidence.hashes.items():
        evidence.check(path, digest)
    evidence.recheck()
    r['source_sha256'] = evidence.hashes.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('train-packet', 'val-packet', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('train-packet-sha256', 'val-packet-sha256'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Input alignment preparation is CPU only')
    torch.set_num_threads(1)
    for name in ('train_packet', 'val_packet', 'output'):
        setattr(a, name, owned(getattr(a, name)))
    code = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind=KIND, status='running', seed=SEED, gpu_hours=0, splits={}, test_dispatch_allowed=False,
             validation_labels_read=False, model_forward_calls=0, git_revision=revision(), source_code_sha256=code,
             train_packet=str(a.train_packet), train_packet_sha256=a.train_packet_sha256,
             val_packet=str(a.val_packet), val_packet_sha256=a.val_packet_sha256,
             comparison=dict(primary_metrics=['destination_acc_at_1', 'next_road_acc_at_1', 'travel_type_macro_f1',
                 'congestion_macro_f1', 'abnormal_stop_macro_f1'], minimum_mean_absolute_improvement=.01,
                 max_single_task_relative_degradation=.03, applies_to='each frozen city separately'),
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', r)
    try:
        execute(a, r)
        if any(sha256(ROOT / n) != digest for n, digest in code.items()):
            raise ValueError('Source changed during continuous layout preparation')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
