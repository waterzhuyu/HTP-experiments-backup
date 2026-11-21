"""Common E3′ point/decoder inputs and prespecified paired H3 metrics."""
import numpy as np

from .stage2_segments import point_block_ids, road_blocks
from .stage3_e3prime_pilot10_prior import time_bins, trip_intervals

CODEBOOK_SIZES = (32, 64, 128, 256)


def lookup_typical(table, roads, time_s, city):
    roads = np.asarray(roads)
    time_s = np.asarray(time_s, dtype=np.float64)
    if (roads.ndim != 1 or roads.shape != time_s.shape or roads.dtype.kind not in 'iu'
            or np.any(roads < 0) or np.any(roads >= len(table)) or not np.isfinite(time_s).all()):
        raise ValueError('One valid known road and absolute timestamp per requested point')
    result = table[roads, time_bins(time_s, city)]
    if not np.isfinite(result).all() or np.any((result < 1) | (result > 60)):
        raise ValueError('Prior lookup is outside the registered m/s range')
    return result


def block_prior(typical_mps, timestamps, block_ids):
    """Use incoming positive seconds; empty support falls back to its mean prior."""
    typical_mps = np.asarray(typical_mps, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    ids = np.asarray(block_ids)
    if (typical_mps.ndim != 1 or not len(typical_mps) or ids.shape != typical_mps.shape
            or timestamps.shape != ids.shape or ids.dtype.kind not in 'iu' or ids[0] != 0
            or np.any(~np.isin(np.diff(ids), [0, 1])) or not np.isfinite(timestamps).all()
            or not np.isfinite(typical_mps).all() or np.any((typical_mps < 1) | (typical_mps > 60))):
        raise ValueError('Expected aligned positive prior, times and contiguous nonempty blocks')
    seconds = np.diff(timestamps, prepend=timestamps[0])
    if np.any(seconds < 0):
        raise ValueError('Point times regress')
    weight = np.bincount(ids, weights=seconds)
    equivalent_m = np.bincount(ids, weights=seconds * typical_mps)
    fallback = np.bincount(ids, weights=typical_mps) / np.bincount(ids)
    return (np.divide(equivalent_m, weight, out=fallback, where=weight > 0) / 15.).astype(np.float32)


def matched_motion_inputs(native, table, city, layout):
    """Share all observations and decoder condition; the two speed columns are the only contrast."""
    record = native['record']
    point_occurrence = np.asarray(native['occurrence'])
    route = np.asarray(record['path'])
    row = dict(geometry=record['gps_seq'], time=record['time_seq'], opath=route[point_occurrence])
    roads, times, seconds, speed = trip_intervals(row, len(table))
    typical_mps = lookup_typical(table, roads, times, city)
    if layout == 'E3-a':
        ids = np.arange(len(times), dtype=np.int64) // 8
    else:
        blocks = road_blocks(route, point_occurrence, times, variant=layout)
        ids = point_block_ids(blocks, len(times))
    speed = np.r_[0., speed]
    absolute = np.log1p(speed) / np.log(31.)
    relative = np.log1p(speed / typical_mps) / np.log(31.)
    return dict(absolute_speed=absolute.astype(np.float32), relative_speed=relative.astype(np.float32),
                physical_speed_mps=speed, typical_mps=typical_mps, block_ids=ids,
                decoder_typical=block_prior(typical_mps, times, ids))


def generated_block_prior(table, emitted_roads, emitted_times_s, block_ids, departure_epoch_s, city):
    """Use only output roads and output time offsets, with request departure time."""
    offsets = np.asarray(emitted_times_s, dtype=np.float64)
    if (offsets.ndim != 1 or not len(offsets) or offsets[0] != 0.
            or np.any(np.diff(offsets) < 0) or not np.isfinite(departure_epoch_s)):
        raise ValueError('Generated time offsets must start at zero and remain monotone')
    typical = lookup_typical(table, emitted_roads, departure_epoch_s + offsets, city)
    return block_prior(typical, offsets, block_ids)


def codebook_metrics(tuples):
    values = np.asarray(tuples)
    if (values.ndim != 2 or not len(values) or values.shape[1] != len(CODEBOOK_SIZES)
            or values.dtype.kind not in 'iu' or np.any(values < 0)
            or np.any(values >= np.asarray(CODEBOOK_SIZES))):
        raise ValueError('Complete valid RQ4 tuples required')
    result = []
    for size, column in zip(CODEBOOK_SIZES, values.T, strict=True):
        counts = np.bincount(column, minlength=size)
        p = counts[counts > 0] / len(values)
        entropy = -float(np.sum(p * np.log(p)))
        result.append(dict(size=size, used=len(p), utilization=len(p) / size, entropy_nats=entropy,
                           perplexity=float(np.exp(entropy)), max_share=float(p.max()), counts=counts.tolist()))
    return dict(nonempty_supports=len(values), unique_tuples=len(np.unique(values, axis=0)), levels=result)


def frozen_ridge(train_x, train_y, val_x, val_y):
    """Two continuous targets on full requested VAL; report undefined rows explicitly."""
    train_x, train_y, val_x, val_y = map(np.asarray, (train_x, train_y, val_x, val_y))
    if (train_x.ndim != 2 or val_x.ndim != 2 or train_x.shape[1] != val_x.shape[1]
            or train_y.shape != (len(train_x), 2) or val_y.shape != (len(val_x), 2)):
        raise ValueError('Two aligned regression targets and consistent feature dimensions required')
    masks = [np.isfinite(y).all(axis=1) for y in (train_y, val_y)]
    if any(np.any(np.isfinite(y).any(axis=1) != m) for y, m in zip((train_y, val_y), masks, strict=True)):
        raise ValueError('Both targets must share the same positive-duration denominator')
    valid_train, valid_val = masks
    x, y = train_x[valid_train].astype(np.float64), train_y[valid_train].astype(np.float64)
    vx, vy = val_x[valid_val].astype(np.float64), val_y[valid_val].astype(np.float64)
    if not len(x) or not len(vx) or not np.isfinite(x).all() or not np.isfinite(vx).all():
        raise ValueError('Supported rows must have finite features and nonempty train/VAL coverage')
    mean, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.
    x, vx = (x - mean) / sd, (vx - mean) / sd
    targets = y.mean(0)
    # Same fixed Ridge objective as the earlier H3 pilot, alpha=10 with intercept.
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    coefficient = vt.T @ ((s / (s * s + 10.))[:, None] * (u.T @ (y - targets)))
    err = (vx @ coefficient + targets) - vy
    return dict(mae=np.abs(err).mean(0).tolist(), rmse=np.sqrt((err * err).mean(0)).tolist(),
                train_requested=len(train_x), train_evaluable=len(x), validation_requested=len(val_x),
                validation_evaluable=len(vx), solver='TRAIN population standardization; Ridge(alpha=10) via SVD')


def paired_gate(absolute, relative, absolute_rmse, relative_rmse, absolute_probe, relative_probe):
    def reduction(a, b):
        return (a - b) / max(abs(a), 1e-9)

    source = absolute['levels']
    target = relative['levels']
    if (absolute['nonempty_supports'] != relative['nonempty_supports'] or len(source) != 4 or len(target) != 4
            or not np.isfinite([absolute_rmse, relative_rmse]).all()
            or min(absolute_rmse, relative_rmse) < 0):
        raise ValueError('Matched nonempty RQ4 support and aligned finite GPS scores required')
    keys = ('train_requested', 'train_evaluable', 'validation_requested', 'validation_evaluable')
    if any(absolute_probe[k] != relative_probe[k] for k in keys):
        raise ValueError('Paired probes must use the same requested and evaluable rows')
    def geometric_mean(levels):
        return float(np.exp(np.log([v['perplexity'] for v in levels]).mean()))
    apl, rpl = geometric_mean(source), geometric_mean(target)
    gps_increase = -reduction(absolute_rmse, relative_rmse)
    mae_reduction = [reduction(a, b) for a, b in zip(absolute_probe['mae'], relative_probe['mae'], strict=True)]
    max_share_change = float(np.mean([v['max_share'] for v in target]) - np.mean([v['max_share'] for v in source]))
    checks = dict(no_collapsed_layer=all(v['perplexity'] >= 2 and v['max_share'] < .95 for v in target),
                  gps_rmse_protected=gps_increase <= .05,
                  ppl_increased=(rpl - apl) / apl >= .05, average_max_share_protected=max_share_change <= 0,
                  two_probe_targets_improved=all(v >= .05 for v in mae_reduction))
    return dict(absolute_ppl_geomean=apl, relative_ppl_geomean=rpl, gps_rmse_relative_increase=gps_increase,
                probe_mae_relative_reduction=mae_reduction, average_max_share_change=max_share_change,
                checks=checks, passed=all(checks.values()))
