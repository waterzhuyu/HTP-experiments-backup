"""Export authenticated pre-quantization vectors on the existing Stage 4 observation support."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_encoding import export_chunk, input_batches
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_rqvae import Stage2BlockRQVAE
from .stage234_pilot10 import SPLITS
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_od_corpus import audited_native
from .stage4_pilot10_token_initialization import train_packet
from .stage4_pilot10_u_source import audited_prefix
from .h1_sources import Evidence

KIND = 'stage4_pilot10_continuous_trajectory_features'
VIEWS = ('full_native', 'prefix80')
WIDTH = 64
ENGINEERING_ROWS = 24
COMPARE_FIELDS = ('traj_id', 'status', 'view', 'selected_input_sha256', 'selected_points', 'route',
                  'match_status', 'codes', 'block_counts', 'block_duration_s', 'length_bits', 'input_text')


def encode_with_latents(model, payload, view, variant, cfg):
    """Capture the actual pre-quant projection without altering the public discrete export."""
    backbone = model.backbone if isinstance(model, Stage2BlockRQVAE) else model
    activations = []

    def capture(_layer, _inputs, output):
        if output.ndim != 2 or output.shape[1] != WIDTH or output.dtype != torch.float32:
            raise ValueError('Expected frozen FP32 trajectories in the actual RQ input space')
        activations.append(output.detach().cpu().numpy().copy())

    hook = backbone.rq_pre_quant_linear.register_forward_hook(capture)
    try:
        rows = export_chunk(model, payload, view=view, variant=variant, cfg=cfg)
    finally:
        hook.remove()
    result = []
    active = iter(activations)
    for row in rows:
        if row['status'] == 'encoded':
            z = next(active, None)
            if z is None or z.shape != (len(row['codes']), WIDTH) or not np.isfinite(z).all():
                raise ValueError('Continuous vector count or support differs from the discrete tuple count')
        else:
            z = np.empty((0, WIDTH), dtype=np.float32)
        result.append(z)
    if next(active, None) is not None:
        raise ValueError('Additional continuous activations lack an observed trip')
    return rows, result


def check_replay(old, new):
    if (len(old) != len(new) or any(
            any(a.get(key) != b.get(key) for key in COMPARE_FIELDS)
            for a, b in zip(old, new, strict=True))):
        raise ValueError('New encoder forward differs from the original certified discrete observations')


def read_sealed(corpus, split, number, shard, evidence):
    path = corpus / split / f'chunk_{number:06d}.jsonl'
    if owned(shard['path']) != path:
        raise ValueError('Unexpected certified observation shard')
    evidence.check(path, shard['sha256'])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != shard['rows']:
        raise ValueError('Unexpected certified observation count')
    return rows


def export(a, r, model, source, view, directory, meta, split):
    e = source['evidence']
    shards = meta['splits'][split]['chunks']
    expected = source['ids'][split]
    n = len(expected) if a.mode == 'full' else min(ENGINEERING_ROWS, len(expected))
    first = read_sealed(directory, split, 0, shards[0], e)
    tuples = (meta['splits'][split]['summary']['rq_tuples'] if a.mode == 'full'
              else sum(len(row['codes'] or []) for row in first[:n]))
    output = a.output / view / split
    output.mkdir(parents=True)
    z = np.lib.format.open_memmap(output / 'latents.npy', mode='w+', dtype='<f4', shape=(tuples, WIDTH))
    codes = np.lib.format.open_memmap(output / 'codes.npy', mode='w+', dtype='u1', shape=(tuples, 4))
    offsets = np.zeros(n + 1, dtype='<i8')
    input_hashes = np.empty(n, dtype='S64')
    paths = input_batches(source, split, view=view, matching=meta['matching_path'])
    rows_done = written = missing = 0
    square_sum = 0.
    result = dict(requested=n, rows=0, tuples=tuples, written_tuples=0)
    r['views'][view][split] = result
    dump_json(a.output / 'run.json', r)
    try:
        for i, (payload, shard) in enumerate(zip(paths, shards, strict=True)):
            before = first if i == 0 else read_sealed(directory, split, i, shard, e)
            take = min(len(before), n - rows_done)
            batch = payload[:take] if view == 'full_native' else tuple(x[:take] for x in payload)
            generated, values = encode_with_latents(model, batch, view, a.variant, source['cfg'])
            check_replay(before[:take], generated)
            if [row['traj_id'] for row in generated] != expected[rows_done:rows_done + take].tolist():
                raise ValueError('Encoder input order differs from the canonical selected population')
            for row, latent in zip(generated, values, strict=True):
                limit = written + len(latent)
                if limit > tuples:
                    raise ValueError('Continuous vectors exceeded the certified tuple population')
                z[written:limit] = latent
                if len(latent):
                    codes[written:limit] = row['codes']
                    if split == 'train':
                        square_sum += np.square(latent, dtype=np.float64).sum()
                else:
                    missing += 1
                written = limit
                input_hashes[rows_done] = row['selected_input_sha256']
                rows_done += 1
                offsets[rows_done] = written
            result.update(rows=rows_done, written_tuples=written, missing_match_inputs=missing)
            dump_json(a.output / 'run.json', r)
            print(view, split, rows_done, '/', n, flush=True)
            if a.mode == 'engineering' and rows_done == n:
                break
    finally:
        paths.close()
    if (rows_done, written) != (n, tuples):
        raise ValueError('The complete declared observation population was not exported')
    z.flush()
    codes.flush()
    del z, codes
    names = ('latents.npy', 'codes.npy', 'offsets.npy', 'trip_ids.npy', 'input_sha256.npy')
    for name, value in zip(names[2:], (offsets, expected[:n].astype('<i8', copy=False), input_hashes), strict=True):
        with (output / name).open('xb') as f:
            np.save(f, value, allow_pickle=False)
    result['output_sha256'] = {name: sha256(output / name) for name in names}
    if split == 'train':
        result['train_latent_rms_l2'] = float(np.sqrt(square_sum / tuples))


def execute(a, r):
    e = Evidence()
    packet, _ = train_packet(a.packet, a.packet_sha256, e)
    a.variant = packet['variant']
    city = packet['city']
    counts = {name: 0 for name in SPLITS}
    manifest = ROOT / 'artifacts/pilot10' / f'stage234_{city}_pilot10_population_seed42_attempt1'
    for split in SPLITS:
        ids = manifest / (split + '_traj_ids.npy')
        e.check(ids)
        counts[split] = len(np.load(ids, mmap_mode='r', allow_pickle=False))
    native = audited_native(city, a.variant, counts, packet['num_roads'], e)
    prefix = audited_prefix(city, a.variant, counts, packet['num_roads'], e)
    model, source, provenance = load_terminal_pilot10(native[1]['model_provenance']['training_run'], city=city,
                                                     variant=a.variant, manifest_path=manifest)
    if any(meta['model_provenance'] != provenance for _, meta, _ in (native, prefix)):
        raise ValueError('Native and prefix vectors must use the same authenticated frozen encoder')
    for path, digest in e.hashes.items():
        source['evidence'].check(path, digest)
    r.update(city=city, variant=a.variant, count=counts, model_provenance=provenance,
             population_manifest=str(manifest))
    for view, (directory, meta, terminal) in zip(VIEWS, (native, prefix), strict=True):
        r['views'][view] = dict(certified_discrete_run=str(directory), certified_discrete_terminal=str(terminal))
        for split in SPLITS:
            export(a, r, model, source, view, directory, meta, split)
    source['evidence'].recheck()
    r['source_sha256'] = source['evidence'].hashes.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--packet-sha256', required=True)
    p.add_argument('--mode', choices=('engineering', 'full'), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('The exact observed encoder replay is CPU only')
    torch.set_num_threads(1)
    a.packet, a.output = owned(a.packet), owned(a.output)
    code = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind=KIND, mode=a.mode, status='running', views={}, seed=42, device='cpu', width=WIDTH,
             test_dispatch_allowed=False, validation_labels_read=False, gpu_hours=0, git_revision=revision(),
             packet=str(a.packet), packet_sha256=a.packet_sha256, source_code_sha256=code,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', r)
    try:
        execute(a, r)
        if any(sha256(ROOT / path) != value for path, value in code.items()):
            raise ValueError('Continuous encoding source changed during replay')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
