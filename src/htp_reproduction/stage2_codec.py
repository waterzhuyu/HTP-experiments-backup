"""Strict E3-b/c interleaving and token-only generated point/time support.

No reference count, time array, GPS or full-trip token cache is accepted by the
generation interface. Cadence and start time must be explicit public conditions.
"""
from dataclasses import dataclass
import math
import re

import numpy as np

from .stage2_segments import duration_code, duration_representative


SIZES = (32, 64, 128, 256)
PREFIXES = ('a', 'b', 'c', 'd')


@dataclass(frozen=True)
class RhythmToken:
    code: tuple
    length: int


@dataclass(frozen=True)
class SegmentTokens:
    roads: tuple
    units: tuple


def _int(x):
    return not isinstance(x, (bool, np.bool_)) and isinstance(x, (int, np.integer))


def validate_segments(segments, variant, num_roads):
    if variant not in {'E3-b', 'E3-c'} or not _int(num_roads) or num_roads < 1:
        raise ValueError('Invalid variant or network vocabulary size')
    if not segments or sum(len(s.roads) for s in segments) > 512:
        raise ValueError('Empty route or route exceeds original 512-position capacity')
    live = 0
    for segment in segments:
        if not segment.roads or any(not _int(r) or not 0 <= r < num_roads for r in segment.roads):
            raise ValueError('Invalid original road ID')
        if variant == 'E3-c' and len(segment.units) > 1:
            raise ValueError('E3-c has one RQ tuple per nonempty segment')
        for unit in segment.units:
            if len(unit.code) != 4 or any(not _int(v) or not 0 <= v < size
                    for v, size in zip(unit.code, SIZES, strict=True)):
                raise ValueError('Invalid four-layer RQ tuple')
            if not _int(unit.length) or not (1 <= unit.length <= 8 if variant == 'E3-b' else 0 <= unit.length < 16):
                raise ValueError('Invalid point-count or seconds-duration token')
            live += 1
    if not live:
        raise ValueError('Trajectory must contain at least one nonempty segment')


def serialize_segments(segments, *, variant, num_roads):
    validate_segments(segments, variant, num_roads)
    out = ['<traj>']
    prefix = 'n' if variant == 'E3-b' else 'dur'
    for segment in segments:
        out.append('<seg>')
        out.extend(f'<road_{r}>' for r in segment.roads)
        if not segment.units:
            out.append('<empty>')
        for unit in segment.units:
            out.extend(f'<{p}_{v}>' for p, v in zip(PREFIXES, unit.code, strict=True))
            out.append(f'<{prefix}_{unit.length}>')
    out.append('<end>')
    return ''.join(out)


def parse_segments(text, *, variant, num_roads, given_route=None):
    if not isinstance(text, str) or len(text) > 1000000:
        raise ValueError('Invalid or excessively long trajectory text')
    tokens = re.findall(r'<[^>]+>', text)
    if ''.join(tokens) != text or len(tokens) < 3 or tokens[0] != '<traj>' or tokens[-1] != '<end>':
        raise ValueError('Invalid trajectory envelope')
    i, result = 1, []
    def integer_token(prefix):
        nonlocal i
        if i >= len(tokens) - 1:
            raise ValueError('Unexpected end of trajectory')
        match = re.fullmatch(r'<' + prefix + r'_(0|[1-9][0-9]*)>', tokens[i])
        if not match:
            raise ValueError('Expected ' + prefix + ' token')
        i += 1
        return int(match[1])
    while i < len(tokens) - 1:
        if tokens[i] != '<seg>':
            raise ValueError('Expected segment boundary')
        i += 1
        roads, units = [], []
        while i < len(tokens) - 1 and tokens[i].startswith('<road_'):
            roads.append(integer_token('road'))
        if i < len(tokens) - 1 and tokens[i] == '<empty>':
            i += 1
        else:
            while i < len(tokens) - 1 and tokens[i] != '<seg>':
                code = tuple(integer_token(p) for p in PREFIXES)
                length = integer_token('n' if variant == 'E3-b' else 'dur')
                units.append(RhythmToken(code, length))
            if not units:
                raise ValueError('Missing rhythm or explicit empty token')
        result.append(SegmentTokens(tuple(roads), tuple(units)))
    result = tuple(result)
    validate_segments(result, variant, num_roads)
    if given_route is not None:
        supplied = tuple(r for s in result for r in s.roads)
        if supplied != tuple(given_route):
            raise ValueError('Generated route differs from the given route condition')
    return result


def blocks_to_segments(blocks, codes, *, variant, num_roads):
    """Native training conversion; empty roads carry no code or length token."""
    code_rows = iter(codes)
    groups, units, roads, previous = [], [], None, None
    for block in blocks:
        if block.occurrence != previous:
            if roads is not None:
                groups.append(SegmentTokens(roads, tuple(units)))
            roads, units, previous = (block.road_id,), [], block.occurrence
        if block.count:
            try:
                code = tuple(next(code_rows))
            except StopIteration as exc:
                raise ValueError('Missing RQ tuple for nonempty block') from exc
            length = block.count if variant == 'E3-b' else duration_code(block.duration_s)
            units.append(RhythmToken(code, length))
    if roads is not None:
        groups.append(SegmentTokens(roads, tuple(units)))
    if next(code_rows, None) is not None:
        raise ValueError('Surplus RQ tuples')
    validate_segments(groups, variant, num_roads)
    return tuple(groups)


def merge_empty_predecessors(segments):
    """Optional D4 road packets: attach empty predecessors to next live segment.

    No road is removed, no nonempty rhythm block is merged, and a final empty
    suffix stays explicitly empty. This is a data/serialization policy, not a
    claim that the resulting RQ token rate matches E3-a.
    """
    pending, result = [], []
    for segment in segments:
        pending.extend(segment.roads)
        if segment.units:
            result.append(SegmentTokens(tuple(pending),segment.units))
            pending=[]
    if pending:
        result.append(SegmentTokens(tuple(pending),()))
    return tuple(result)


def generated_support(segments, *, variant, num_roads, cadence_seconds, start_time_s, max_points):
    """Generate counts and time anchors from emitted tokens only.

    E3-b uses emitted n (1..8) and uniform cadence. E3-c uses the fixed duration
    representative D and nearest-integer D/cadence. The first observed block
    includes its start anchor; a positive D therefore needs >=2 points. Later
    blocks use >=1 incoming interval, ending exactly at their accumulated D.
    Zero-duration emitted blocks repeat a timestamp and are reported, not fixed
    using ground truth. No point cap silently truncates a decoded trajectory.
    """
    validate_segments(segments, variant, num_roads)
    if (not np.isscalar(cadence_seconds) or not np.isfinite(cadence_seconds) or cadence_seconds <= 0
            or not np.isscalar(start_time_s) or not np.isfinite(start_time_s)
            or not _int(max_points) or max_points < 1):
        raise ValueError('Finite positive cadence, public start time and explicit point cap required')
    counts, times, codes, segment_indices = [], [], [], []
    cursor, total = float(start_time_s), 0
    for j, segment in enumerate(segments):
        for unit in segment.units:
            if variant == 'E3-b':
                n = int(unit.length)
                anchors = float(start_time_s) + cadence_seconds * np.arange(total, total + n)
            else:
                duration = duration_representative(unit.length)
                intervals = math.floor(duration / cadence_seconds + .5)
                if total == 0:
                    n = max(2 if duration > 0 else 1, intervals + 1)
                    anchors = cursor + np.linspace(0, duration, n)
                else:
                    n = max(1, intervals)
                    anchors = cursor + duration * np.arange(1, n + 1) / n
                cursor += duration
            total += n
            if total > max_points:
                raise ValueError('Generated point count exceeds explicit cap; no truncation')
            counts.append(n); times.append(anchors); codes.append(unit.code); segment_indices.append(j)
    timestamps = np.concatenate(times).astype(np.float64)
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError('Invalid generated time support')
    return dict(roads=np.array([r for s in segments for r in s.roads], dtype=np.int64),
        codes=np.asarray(codes, dtype=np.int64), point_lengths=np.asarray(counts, dtype=np.int64),
        segment_indices=np.asarray(segment_indices, dtype=np.int64), timestamps_s=timestamps,
        duplicate_time_intervals=int(np.count_nonzero(np.diff(timestamps) == 0)),
        generated_point_count=total, reference_inputs='none')
