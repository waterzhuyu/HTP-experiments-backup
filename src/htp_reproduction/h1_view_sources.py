"""Full-split, source-verified GPS view -> frozen P features.

This is an extraction component, not an experiment launcher. The eventual H1
runner must enforce the two-city stage0 gate and authorize any GPU allocation.
No route features, labels, probes, file writes or implicit row limit are present.
"""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .common import load_upstream
from .h1_sources import CODEBOOK_KEYS, SPLITS, verified_rq_source, workspace_path
from .h1_views import encode_view_patterns, make_gps_view


MODEL_SOURCES = ('third_party/htp/model/rqvae.py', 'third_party/htp/model/unet.py',
                 'third_party/htp/model/rq_quant.py', 'uv.lock')
FEATURE_NAMES = ('P_L1', 'P_L2', 'P_L3', 'P_L4', 'P')
TASK_VIEWS = {'destination': {'prefix80'}, 'similarity': {'even_points', 'odd_points'}}


def _frozen_model(source, device):
    evidence = source['evidence']
    for name in MODEL_SOURCES:
        expected = source['training']['source_sha256'].get(name)
        if not expected:
            raise ValueError('Missing training model/environment fingerprint: ' + name)
        evidence.check(workspace_path(name), expected)
    road_path = source['data'] / 'road_emb_128d.pt'
    evidence.check(road_path, source['prepared']['source_sha256']['road_emb_128d.pt'])
    roads = torch.load(road_path, weights_only=True, map_location='cpu')
    if (not isinstance(roads, torch.Tensor) or roads.ndim != 2 or roads.shape[1] != 128
            or not len(roads) or not roads.is_floating_point() or not torch.isfinite(roads).all()):
        raise ValueError('Original Node2Vec must be a finite N by128 floating tensor')
    state = torch.load(source['checkpoint'], weights_only=True, map_location='cpu')
    if not isinstance(state, dict) or any(not isinstance(v, torch.Tensor)
            or (v.is_floating_point() and not torch.isfinite(v).all()) for v in state.values()):
        raise ValueError('Checkpoint must contain only finite state tensors')
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in state.values()):
        raise ValueError('Official frozen checkpoint must use FP32')
    load_upstream()
    from model.rqvae import RQVAE
    # Initialization is entirely overwritten, and must not consume the caller's
    # RNG. No CUDA RNG/context is touched while constructing the CPU model.
    with torch.random.fork_rng(devices=[]):
        model = RQVAE(source['cfg'], roads.float())
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def _view_batches(source, split, view, batch_size):
    """Stream raw row order, selecting the frozen positional split exactly."""
    raw = source['raw']
    selected = np.zeros(len(raw), dtype=bool)
    selected[source['indices'][split]] = True
    ids = raw.traj_id.to_numpy()
    offset = 0
    pending = []
    parquet = pq.ParquetFile(source['raw_path'])
    # Never read cpath, opath, labels, decoded offsets or full-trip token caches.
    for batch in parquet.iter_batches(batch_size=2048, columns=['traj_id', 'geometry', 'time']):
        if offset + batch.num_rows > len(raw):
            raise ValueError('Raw parquet population increased during extraction')
        batch_ids = batch.column('traj_id').to_numpy(zero_copy_only=False)
        if not np.array_equal(batch_ids, ids[offset:offset + len(batch_ids)]):
            raise ValueError('Streamed trip identity differs from authenticated metadata')
        positions = np.flatnonzero(selected[offset:offset + batch.num_rows])
        for index in positions:
            gps = batch.column('geometry')[int(index)].as_py()
            times = batch.column('time')[int(index)].as_py()
            pending.append(make_gps_view(int(batch_ids[index]), gps, times, view=view))
            if len(pending) == batch_size:
                yield pending
                pending = []
        offset += batch.num_rows
    if offset != len(raw):
        raise ValueError('Raw parquet population decreased during extraction')
    if pending:
        yield pending


def load_view_pattern_features(corpus_path, split, *, task, view, batch_size=64, device='cpu'):
    """Extract every trip in one frozen split, returning canonical trip-ID order.

    Raw geometry is lon/lat degrees and the existing per-point time column is
    seconds; no timestamp reconstruction, interpolation or sorting is performed.
    The encoder receives selected GPS only. Model route/decoder modules are
    loaded for strict checkpoint validation but never called. R/R+P require
    separate view-local map matching and are intentionally absent here.

    GPU use is explicit and must be authorized by the caller's resource guard.
    This function neither writes partial output nor returns until complete
    unique coverage and all source fingerprints have been rechecked.
    """
    if split not in SPLITS or view not in TASK_VIEWS.get(task, set()):
        raise ValueError('Only destination/prefix80 or similarity/parity views are supported')
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    device = torch.device(device)
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('Only explicit CPU/CUDA devices are supported')
    source = verified_rq_source(corpus_path)
    evidence = source['evidence']
    for name in ('h1_view_sources.py', 'h1_views.py', 'h1_sources.py', 'h1_features.py', 'common.py'):
        evidence.check(Path(__file__).with_name(name))
    model = _frozen_model(source, device)
    ids = source['ids'][split]
    features = {name: np.empty((len(ids), 64), dtype=np.float32) for name in FEATURE_NAMES}
    lengths = {name: np.empty(len(ids), dtype=np.int64)
               for name in ('native_lengths', 'selected_lengths', 'latent_lengths')}
    bits = np.empty((len(ids), 3), dtype=np.int64)
    fingerprints = np.empty(len(ids), dtype='S64')
    seen = np.zeros(len(ids), dtype=bool)
    for batch in _view_batches(source, split, view, batch_size):
        rows = encode_view_patterns(model, batch, source['cfg']['mbr'], batch_size=batch_size)
        if len(rows) != len(batch):
            raise ValueError('Encoder dropped a selected view')
        for selected, row in zip(batch, rows, strict=True):
            if (row['traj_id'], row['view']) != (selected.traj_id, selected.name):
                raise ValueError('Encoder changed trip/view identity')
            index = int(np.searchsorted(ids, row['traj_id']))
            if index == len(ids) or ids[index] != row['traj_id'] or seen[index]:
                raise ValueError('Duplicate or out-of-split view result')
            seen[index] = True
            for name in FEATURE_NAMES:
                value = row['features'][name]
                if value.shape != (64,) or not np.isfinite(value).all():
                    raise ValueError('Nonfinite or wrong-shaped pooled feature')
                features[name][index] = value
            lengths['native_lengths'][index] = selected.native_length
            lengths['selected_lengths'][index] = len(selected.lonlat)
            lengths['latent_lengths'][index] = len(row['codes'])
            bits[index] = row['length_bits']
            fingerprints[index] = row['selected_input_sha256'].encode('ascii')
    if not seen.all():
        raise ValueError('Incomplete frozen split coverage')
    evidence.recheck()
    return dict(traj_ids=ids.copy(), features=features, **lengths, length_bits=bits,
        selected_input_sha256=fingerprints, provenance=dict(
            kind='verified_full_split_view_pattern_features', city=source['city'], split=split,
            task=task, view=view, seed=42, samples=len(ids), batch_size=batch_size, device=str(device),
            corpus=str(source['corpus']), tokenizer_run=str(source['rq']), data=str(source['data']),
            source_training_revision=source['training']['git_revision'],
            source_corpus_revision=source['cr']['git_revision'],
            checkpoint_sha256=source['cr']['checkpoint_sha256'], source_sha256=evidence.hashes,
            codebook_keys=list(CODEBOOK_KEYS), feature_dimensions={name: 64 for name in FEATURE_NAMES},
            time_source='Existing per-point time column, seconds; no reconstruction or encoder time input',
            coordinate_source='Existing geometry lon/lat degrees; original fixed-city MBR; FP32 before scaling',
            processing_order='Raw parquet order within the frozen split; returned arrays sorted by trip ID',
            limitation='Pattern-only extraction component; no route/label/probe/GPS decode or stage0 gate. '
                       'No claim of complete-task no-leakage or formal H1 result.'))
