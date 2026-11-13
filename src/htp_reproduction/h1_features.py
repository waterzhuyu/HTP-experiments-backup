"""H1 pooling primitives for complete native trips, without fitting any probe.

This module has no experiment launcher. Prefix and retrieval views must be
constructed and re-encoded separately; a full-trip token cache is insufficient.
"""
import re

import numpy as np


FULL_TRIP_TASKS = frozenset({'travel_type', 'congestion', 'abnormal_stop'})
CODEBOOK_SIZES = (32, 64, 128, 256)
CODE_PATTERNS = tuple(re.compile(rf'<{letter}_(0|[1-9][0-9]*)>') for letter in 'abcd')


def _integer_ids(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in 'iu':
        raise ValueError(f'{name} must be a nonempty integer vector')
    if np.any(array < 0):
        raise ValueError(f'{name} contains negative IDs')
    return array


def _table(value, shape, name):
    table = np.asarray(value)
    if table.ndim != 2 or table.shape[1] != shape[1] or not len(table):
        raise ValueError(f'{name} has an invalid embedding shape')
    if shape[0] is not None and table.shape[0] != shape[0]:
        raise ValueError(f'{name} has an invalid codebook size')
    if table.dtype.kind != 'f' or not np.isfinite(table).all():
        raise ValueError(f'{name} must contain finite floating-point embeddings')
    # A private FP32 copy avoids mutation or aliasing with a source checkpoint.
    return table.astype(np.float32, copy=True)


def _codes(tokens):
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ValueError('A trip must contain valid, unpadded four-layer tuples')
    codes = np.empty((len(tokens), 4), dtype=np.int64)
    for position, row in enumerate(tokens):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError('Every latent position must retain all four RQ layers')
        for layer, (word, pattern, size) in enumerate(zip(row, CODE_PATTERNS, CODEBOOK_SIZES, strict=True)):
            match = pattern.fullmatch(word) if isinstance(word, str) else None
            if match is None or int(match[1]) >= size:
                raise ValueError('Malformed, reordered, padded or out-of-range code token')
            codes[position, layer] = int(match[1])
    return codes


def pool_full_trip_features(records, road_embedding, codebooks, expected_ids, *, task, view):
    """Return ID-aligned R, individual residual layers, summed P and R+P.

    R uses zero-based IDs in the original Node2Vec table, not the RQ model's
    fine-tuned, padding-offset road table. Every route occurrence gets equal
    weight. Each P_Lj is a mean over valid latent positions; P sums these four
    means, matching the official RQ quantized representation before its output
    projection. No time, length-type, class label or condition text is appended.

    The caller must verify source checkpoint/data hashes and complete stage0
    before formal H1. The task/view guard prevents accidental use of this
    full-cache API for prefix/retrieval work; it does not certify map matching.
    """
    if view != 'full_native' or task not in FULL_TRIP_TASKS:
        raise ValueError('Full-trip caches cannot serve prefix, retrieval or TTE tasks; construct and re-encode the required view')
    expected = _integer_ids(expected_ids, 'expected_ids')
    if len(np.unique(expected)) != len(expected):
        raise ValueError('Expected trip IDs must be unique')
    roads = _table(road_embedding, (None, 128), 'Original road Node2Vec')
    if len(codebooks) != 4:
        raise ValueError('All four frozen RQ codebooks are required')
    books = [_table(table, (size, 64), f'RQ layer {j+1}')
             for j, (table, size) in enumerate(zip(codebooks, CODEBOOK_SIZES, strict=True))]
    by_id = {}
    for row in records:
        trip_id = _integer_ids([row['traj_id']], 'traj_id')[0].item()
        if trip_id in by_id:
            raise ValueError('Duplicate corpus trip ID')
        by_id[trip_id] = row
    if set(by_id) != set(expected.tolist()):
        raise ValueError('Corpus and expected split IDs differ; no silent subset or intersection')
    result = {'R': np.empty((len(expected), 128), dtype=np.float32)}
    result.update({f'P_L{j+1}': np.empty((len(expected), 64), dtype=np.float32) for j in range(4)})
    for i, trip_id in enumerate(expected):
        row = by_id[trip_id.item()]
        road_ids = _integer_ids(row['road_seq'], 'road_seq')
        if np.any(road_ids >= len(roads)):
            raise ValueError('Road ID outside original Node2Vec table')
        codes = _codes(row['latent_token'])
        result['R'][i] = roads[road_ids].mean(axis=0)
        for j, table in enumerate(books):
            result[f'P_L{j+1}'][i] = table[codes[:, j]].mean(axis=0)
    result['P'] = np.stack([result[f'P_L{j+1}'] for j in range(4)], axis=-1).sum(axis=-1)
    result['R+P'] = np.concatenate([result['R'], result['P']], axis=1)
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError('Pooled features must be finite')
    return {'traj_ids': expected.copy(), 'features': result}
