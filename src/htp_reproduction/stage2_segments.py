"""Stage2 road-aligned blocks, independent of any fitted model or split.

The caller must map-match the selected raw GPS view before calling this module.
It deliberately has no helper that crops a full-trip matched route for a prefix.
"""
from dataclasses import dataclass

import numpy as np


# Fixed before running experiments, not fitted to TEST. Log1p admits zero
# duration (e.g. the first point or repeated timestamps) without a 17th token.
DURATION_EDGES_S = np.expm1(np.linspace(0.0, np.log1p(3600.0), 17))
DURATION_EDGES_S.setflags(write=False)


@dataclass(frozen=True)
class RoadBlock:
    occurrence: int
    road_id: int
    start: int
    stop: int
    duration_s: float

    @property
    def count(self):
        return self.stop - self.start


def _integer_vector(value, name):
    x = np.asarray(value)
    if x.ndim != 1 or x.dtype.kind not in 'iu' or np.any(x < 0):
        raise ValueError(name + ' must be a nonnegative integer vector')
    return x


def road_blocks(route, point_occurrence, timestamps_s, *, variant):
    """E3-b: <=8 points per block; E3-c: one block per road occurrence.

    Empty traversed roads are retained as zero-point blocks. Occurrences, not
    road IDs, distinguish revisits and loops. Each point occurs exactly once.
    Point i owns its incoming interval [t[i-1], t[i]]; point0 owns zero seconds.
    This uses no successor timestamp and sums to the observed trip duration.
    The final (open) block must be re-encoded after prefix cropping.
    """
    if variant not in {'E3-b', 'E3-c'}:
        raise ValueError('variant must be E3-b or E3-c')
    route = _integer_vector(route, 'route')
    occurrence = _integer_vector(point_occurrence, 'point_occurrence')
    time = np.asarray(timestamps_s)
    if (not len(route) or not len(occurrence) or time.ndim != 1
            or time.dtype.kind not in 'iuf' or len(time) != len(occurrence)
            or not np.isfinite(time).all()):
        raise ValueError('Nonempty route and aligned finite timestamps are required')
    time = time.astype(np.float64)
    if np.any(np.diff(time) < 0) or np.any(occurrence[1:] < occurrence[:-1]):
        raise ValueError('Timestamps and route occurrences must be nondecreasing')
    if np.any(occurrence >= len(route)):
        raise ValueError('Point occurrence outside the supplied view route')
    starts = np.searchsorted(occurrence, np.arange(len(route)), side='left')
    ends = np.searchsorted(occurrence, np.arange(len(route)), side='right')
    result = []
    for j, (start, stop) in enumerate(zip(starts, ends, strict=True)):
        start, stop = int(start), int(stop)
        if start == stop:
            result.append(RoadBlock(j, int(route[j]), start, stop, 0.0))
            continue
        stride = 8 if variant == 'E3-b' else stop - start
        for a in range(start, stop, stride):
            b = min(a + stride, stop)
            seconds = float(time[b - 1] - time[max(0, a - 1)])
            result.append(RoadBlock(j, int(route[j]), a, b, seconds))
    return tuple(result)


def point_block_ids(blocks, point_count):
    """Contiguous IDs for nonempty blocks only; empty road tokens stay in layout."""
    if isinstance(point_count, bool) or not isinstance(point_count, int) or point_count < 1:
        raise ValueError('point_count must be a positive integer')
    ids = np.full(point_count, -1, dtype=np.int64)
    cursor, ordinal = 0, 0
    for block in blocks:
        if block.start != cursor or block.stop < block.start or block.stop > point_count:
            raise ValueError('Blocks must partition observations in order without overlap')
        if block.count:
            ids[block.start:block.stop] = ordinal
            ordinal += 1
        cursor = block.stop
    if cursor != point_count or np.any(ids < 0):
        raise ValueError('Blocks must cover every selected point')
    return ids


def duration_code(seconds):
    if isinstance(seconds, (bool, np.bool_)) or not np.isscalar(seconds):
        raise ValueError('Duration must be finite nonnegative seconds')
    seconds = float(seconds)
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError('Duration must be finite nonnegative seconds')
    return int(np.clip(np.searchsorted(DURATION_EDGES_S, seconds, side='right') - 1, 0, 15))


def duration_representative(code):
    if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer)) or not 0 <= code < 16:
        raise ValueError('Duration code must be an integer in [0,15]')
    if code == 0:
        return 0.0
    return float(np.expm1((np.log1p(DURATION_EDGES_S[code])
                          + np.log1p(DURATION_EDGES_S[code + 1])) / 2))
