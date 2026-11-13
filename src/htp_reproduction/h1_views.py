"""Construct H1 GPS views before encoding; never slice full-trip latent caches.

These are components, not a formal experiment runner. Authenticating raw splits
and checkpoint sources, completing stage0, and independently matching roads for
each view remain the caller's responsibility. No route, label or target reaches
the pattern encoder through this API.
"""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from .h1_features import CODEBOOK_SIZES


VIEW_NAMES = frozenset({'prefix80', 'even_points', 'odd_points'})


def _id(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('traj_id must be a nonnegative integer')
    return int(value)


def _indices(length, view):
    if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)) or length < 2:
        raise ValueError('Native trip must contain at least two points')
    if view == 'prefix80':
        # Integer arithmetic: discard ceil(N/5), keep floor(4*N/5).
        return np.arange(4 * int(length) // 5, dtype=np.int64)
    if view == 'even_points':
        return np.arange(0, int(length), 2, dtype=np.int64)
    if view == 'odd_points':
        return np.arange(1, int(length), 2, dtype=np.int64)
    raise ValueError('Only prefix80/even_points/odd_points are GPS views')


def _gps(value):
    x = np.asarray(value)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or x.dtype.kind not in 'fiu':
        raise ValueError('GPS must be a nonempty numeric N by 2 lon/lat array')
    x = x.astype(np.float64, copy=True)
    if not np.isfinite(x).all() or np.any(np.abs(x[:, 0]) > 180) or np.any(np.abs(x[:, 1]) > 90):
        raise ValueError('GPS must be finite lon/lat degrees')
    return x


def _times(value, length):
    t = np.asarray(value)
    if t.shape != (length,) or t.dtype.kind not in 'fiu':
        raise ValueError('Timestamps must be one numeric second value per GPS point')
    t = t.astype(np.float64, copy=True)
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('Timestamps must be finite and nondecreasing; never silently sort')
    return t


def _readonly(array):
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class GPSView:
    traj_id: int
    name: str
    native_length: int
    native_indices: np.ndarray
    lonlat: np.ndarray
    timestamps_s: np.ndarray

    def __post_init__(self):
        trip_id = _id(self.traj_id)
        indices = np.asarray(self.native_indices)
        expected = _indices(self.native_length, self.name)
        if indices.dtype.kind not in 'iu' or not np.array_equal(indices, expected):
            raise ValueError('View indices must match the declared native selection exactly')
        gps = _gps(self.lonlat)
        if len(gps) != len(expected):
            raise ValueError('Selected GPS count and native indices disagree')
        times = _times(self.timestamps_s, len(gps))
        object.__setattr__(self, 'traj_id', trip_id)
        object.__setattr__(self, 'native_length', int(self.native_length))
        object.__setattr__(self, 'native_indices', _readonly(expected))
        object.__setattr__(self, 'lonlat', _readonly(gps))
        object.__setattr__(self, 'timestamps_s', _readonly(times))

    @property
    def input_sha256(self):
        """Fingerprint selected input only; never includes the held-out suffix."""
        h = hashlib.sha256(json.dumps([self.traj_id, self.name, self.native_length]).encode())
        for value, dtype in [(self.native_indices, '<i8'), (self.lonlat, '<f8'), (self.timestamps_s, '<f8')]:
            h.update(value.astype(dtype, copy=False).tobytes(order='C'))
        return h.hexdigest()


def make_gps_view(traj_id, lonlat, timestamps_s, *, view):
    """Copy selected native points/times without interpolation or endpoint repair.

    Index parity is zero based. even_points and odd_points are disjoint and do
    not share forced endpoints. prefix80 keeps [0:floor(4*N/5)] and has no future
    GPS, timestamp, route, full duration or target field. No sample is dropped.
    The native length and index metadata are audit fields, not encoder inputs.
    """
    _id(traj_id)
    gps = _gps(lonlat)
    times = _times(timestamps_s, len(gps))
    indices = _indices(len(gps), view)
    return GPSView(traj_id, view, len(gps), indices, gps[indices], times[indices])


def _bounds(mbr):
    names = ('min_lon', 'min_lat', 'max_lon', 'max_lat')
    try:
        values = np.array([mbr[n] for n in names], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('A fixed source-city MBR is required') from error
    if not np.isfinite(values).all() or np.any(values[2:] <= values[:2]):
        raise ValueError('MBR bounds must be finite with positive extent')
    return dict(zip(names, values.tolist(), strict=True))


def encode_view_patterns(model, views, mbr, *, batch_size=64):
    """Run official encoder -> pre-quant projection -> four-layer RQ in FP32.

    Returns per-view codes, length bits and P_L1..4/P means. It does not call
    RQVAE.encode, because that wrapper additionally consumes a route and runs a
    decoder/loss branch that is unnecessary for P. No R or R+P is returned:
    per-view map matching must be implemented and audited separately.

    The model must already be frozen and in eval mode on a single CPU/CUDA
    device. No device moves or training-mode changes are made. Diagnostic hit
    buffers touched by the official quantizer are restored even on failure.
    This function does not load/authenticate a checkpoint or authorize a GPU.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    views = list(views)
    if not views or any(not isinstance(v, GPSView) for v in views):
        raise ValueError('Construct nonempty GPSView inputs; full-trip cache rows are forbidden')
    keys = [(v.traj_id, v.name) for v in views]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate trip/view identity')
    # Revalidate/copy to avoid accidental changes through externally held arrays.
    views = [GPSView(v.traj_id, v.name, v.native_length, v.native_indices, v.lonlat, v.timestamps_s) for v in views]
    mbr = _bounds(mbr)
    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Every model module must be eval and every parameter frozen')
    parameters = list(model.parameters())
    if not parameters or any(p.dtype != torch.float32 for p in parameters):
        raise ValueError('Frozen RQ parameters must be FP32')
    device = parameters[0].device
    if device.type not in {'cpu', 'cuda'} or any(p.device != device for p in parameters):
        raise ValueError('RQ parameters must share one CPU/CUDA device')
    books = list(model.rq_quant.codebooks)
    if len(books) != 4 or any(tuple(b.codebook.weight.shape) != (size, 64) for b, size in zip(books, CODEBOOK_SIZES, strict=True)):
        raise ValueError('Official four RQ codebooks 32/64/128/256 by64 required')
    hits = [book.codebook_hit.detach().clone() for book in books]
    results = []
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(views), batch_size):
                batch = views[start:start + batch_size]
                lengths = torch.tensor([len(v.lonlat) for v in batch], dtype=torch.long, device=device)
                x = torch.zeros(len(batch), int(lengths.max()), 2, dtype=torch.float32, device=device)
                for index, v in enumerate(batch):
                    # Match upstream's float32 cast BEFORE MBR arithmetic.
                    coords = torch.tensor(v.lonlat.copy(), dtype=torch.float32, device=device)
                    coords[:, 0] = (coords[:, 0] - mbr['min_lon']) / (mbr['max_lon'] - mbr['min_lon'])
                    coords[:, 1] = (coords[:, 1] - mbr['min_lat']) / (mbr['max_lat'] - mbr['min_lat'])
                    x[index, :len(coords)] = coords
                encoded, latent_lengths, length_bits, mask = model.encoder(x, lengths)
                z = model.rq_pre_quant_linear(encoded[mask])
                quantized, codes, _, _ = model.rq_quant(z)
                if codes.shape != (int(latent_lengths.sum()), 4) or not torch.isfinite(quantized).all():
                    raise ValueError('Invalid/ nonfinite quantizer output')
                if len(length_bits) != 3 or not torch.equal(latent_lengths, (lengths + 7) // 8):
                    raise ValueError('Expected official three stride2 encoder reductions')
                if not torch.equal(mask.sum(-1), latent_lengths):
                    raise ValueError('Encoder latent mask/length mismatch')
                chunks = codes.split(latent_lengths.tolist())
                bits = torch.stack(length_bits, dim=-1)
                for index, (v, code) in enumerate(zip(batch, chunks, strict=True)):
                    means = {}
                    for layer, book in enumerate(books):
                        selected = code[:, layer]
                        if torch.any(selected < 0) or torch.any(selected >= CODEBOOK_SIZES[layer]):
                            raise ValueError('Code outside its residual layer')
                        means[f'P_L{layer+1}'] = book.codebook(selected).mean(0).cpu().numpy().copy()
                    means['P'] = np.stack(list(means.values()), axis=-1).sum(axis=-1)
                    if not all(np.isfinite(value).all() for value in means.values()):
                        raise ValueError('Pattern features must be finite')
                    results.append({'traj_id': v.traj_id, 'view': v.name, 'native_length': v.native_length,
                        'native_indices': v.native_indices.copy(), 'timestamps_s': v.timestamps_s.copy(),
                        'selected_input_sha256': v.input_sha256, 'codes': code.cpu().numpy().copy(),
                        'length_bits': bits[index].long().cpu().numpy().copy(), 'features': means})
    finally:
        with torch.no_grad():
            for book, hit in zip(books, hits, strict=True):
                book.codebook_hit.copy_(hit)
    return results
