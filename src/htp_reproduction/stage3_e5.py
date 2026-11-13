"""E5 causal road refinement; isolated from pinned Stage2 implementations.

The caller supplies a separately matched observed view. Never crop a full-trip
matched layout to manufacture a prefix. Rule speeds affect boundaries only:
the RQ model still receives original MBR-normalized GPS and unchanged targets.
"""
from dataclasses import dataclass
import math
import re

import numpy as np
import torch

from .stage2_segments import RoadBlock, road_blocks, point_block_ids, duration_code
from .stage2_codec import RhythmToken, SegmentTokens, SIZES, PREFIXES, validate_segments
from .stage2_native_data import collate_native


EARTH_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class E5Rule:
    stop_speed_mps: float = 0.5
    speed_jump_mps: float = 3.0
    min_block_seconds: float = 30.0
    min_closed_points: int = 2

    def __post_init__(self):
        for name in ('stop_speed_mps', 'speed_jump_mps', 'min_block_seconds'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
                raise ValueError('Rule thresholds must be real scalars')
            if not np.isfinite(value) or value < 0:
                raise ValueError('Rule thresholds must be finite and nonnegative')
        if self.speed_jump_mps <= 0:
            raise ValueError('Speed jump threshold must be positive')
        if (type(self.min_closed_points) is not int or self.min_closed_points < 2):
            raise ValueError('At least two closed points required')


def observed_motion(gps_lonlat, timestamps_s):
    """Incoming great-circle displacement m / real dt s; no dt epsilon.

    Nonpositive dt has unknown speed (NaN), not zero speed/stop. Point0 has no
    incoming observation. Invalid inputs fail the trip; no clipping or dropping.
    """
    gps, times = np.asarray(gps_lonlat, dtype=np.float64), np.asarray(timestamps_s, dtype=np.float64)
    if (times.ndim != 1 or not len(times) or gps.shape != (len(times), 2)
            or not np.isfinite(times).all() or not np.isfinite(gps).all()
            or np.any(np.abs(gps[:, 0]) > 180) or np.any(np.abs(gps[:, 1]) > 90)
            or np.any(np.diff(times) < 0)):
        raise ValueError('Aligned nonempty finite lon/lat and monotone seconds required')
    lon, lat = np.deg2rad(gps).T
    dlon, dlat = np.diff(lon), np.diff(lat)
    h = np.sin(dlat / 2)**2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2)**2
    distance = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    dt = np.diff(times)
    speeds = np.full(len(times), np.nan)
    np.divide(distance, dt, out=speeds[1:], where=dt > 0)
    return dict(incoming_speed_mps=speeds, interval_m=distance, dt_s=dt,
                zero_time_intervals=int(np.count_nonzero(dt == 0)))


def refine_road_blocks(base, timestamps_s, incoming_speed_mps, *, rule):
    """Emit a boundary BEFORE point i using only observations <=i.

    At i, two adjacent within-occurrence speeds must exist. A stop-state switch
    OR abs(v_i-v_(i-1)) >= jump proposes a boundary. Suppress it if the previous
    block has fewer than min_closed_points or elapsed t_i-t_start < refractory.
    Suppression never backdates or buffers an event. Road changes always cut;
    empty road occurrences and short final blocks are retained.
    """
    if not isinstance(rule, E5Rule):
        raise ValueError('Explicit validated E5Rule required')
    t, v = np.asarray(timestamps_s, dtype=np.float64), np.asarray(incoming_speed_mps, dtype=np.float64)
    if (t.ndim != 1 or not len(t) or v.shape != t.shape or not np.isfinite(t).all()
            or np.any(np.diff(t) < 0) or np.isinf(v).any() or np.any(v[np.isfinite(v)] < 0)):
        raise ValueError('Aligned times and nonnegative/unknown incoming speeds required')
    point_block_ids(base, len(t))
    if len({b.occurrence for b in base}) != len(base):
        raise ValueError('Refinement requires the unrefined road-occurrence layout')
    result, events = [], []
    for block in base:
        if not block.count:
            result.append(block)
            continue
        start = block.start
        # Both speeds must be inside this occurrence, not across its entrance.
        for i in range(block.start + 2, block.stop):
            if not np.isfinite(v[i-1:i+1]).all():
                continue
            switch = bool((v[i] <= rule.stop_speed_mps) != (v[i-1] <= rule.stop_speed_mps))
            jump = bool(abs(v[i] - v[i-1]) >= rule.speed_jump_mps)
            if not (switch or jump):
                continue
            accepted = i - start >= rule.min_closed_points and t[i] - t[start] >= rule.min_block_seconds
            events.append(dict(index=i, occurrence=block.occurrence, stop_switch=switch,
                               speed_jump=jump, accepted=bool(accepted)))
            if accepted:
                result.append(RoadBlock(block.occurrence, block.road_id, start, i,
                                        float(t[i-1] - t[max(0, start-1)])))
                start = i
        result.append(RoadBlock(block.occurrence, block.road_id, start, block.stop,
                                float(t[block.stop-1] - t[max(0, start-1)])))
    point_block_ids(result, len(t))
    if not math.isclose(sum(b.duration_s for b in result), float(t[-1]-t[0]), rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError('Refined durations lost the incoming interval support')
    return tuple(result), tuple(events)


def rule_road_blocks(route, occurrence, timestamps_s, gps_lonlat, *, rule):
    base = road_blocks(route, occurrence, timestamps_s, variant='E3-c')
    motion = observed_motion(gps_lonlat, timestamps_s)
    blocks, events = refine_road_blocks(base, timestamps_s, motion['incoming_speed_mps'], rule=rule)
    return dict(blocks=blocks, events=events, motion=motion)


def collate_e5_native(rows, *, rule, mbr, z_score, road_geo, road_geo_lens):
    """Reuse original inputs/targets; replace ONLY the block partition."""
    batch = collate_native(rows, variant='E3-c', mbr=mbr, z_score=z_score,
                           road_geo=road_geo, road_geo_lens=road_geo_lens)
    layouts = []
    for i, row in enumerate(rows):
        r = row['record']
        blocks = rule_road_blocks(r['path'], row['occurrence'], r['time_seq'], r['gps_seq'], rule=rule)['blocks']
        n = len(r['gps_seq'])
        batch['model_inputs']['block_ids'][i, :n] = torch.from_numpy(point_block_ids(blocks, n))
        layouts.append(blocks)
    batch['layouts'] = tuple(layouts)
    return batch


def validate_e5_segments(segments, num_roads):
    # Validate old RQ tuple/duration/road contracts one unit at a time. E5 alone
    # permits several duration-bearing tuples in a single road occurrence.
    if not segments or sum(len(s.roads) for s in segments) > 512:
        raise ValueError('Nonempty route within original 512 occurrence capacity required')
    live = 0
    for segment in segments:
        if len(segment.roads) != 1:
            raise ValueError('E5 preserves one original road per occurrence')
        for unit in segment.units:
            validate_segments((SegmentTokens(segment.roads, (unit,)),), 'E3-c', num_roads)
            live += 1
        if not segment.units:
            # Dummy is transient validation only, never emitted or used to train.
            validate_segments((SegmentTokens(segment.roads, (RhythmToken((0,0,0,0), 0),)),), 'E3-c', num_roads)
    if not live:
        raise ValueError('At least one observed rhythm block required')


def e5_segments(blocks, codes, *, num_roads):
    code_rows = iter(codes)
    groups, units, road, previous = [], [], None, None
    for block in blocks:
        if block.occurrence != previous:
            if road is not None:
                groups.append(SegmentTokens((road,), tuple(units)))
            road, units, previous = block.road_id, [], block.occurrence
        elif block.road_id != road:
            raise ValueError('Road identity changed within occurrence')
        if block.count:
            try:
                code = tuple(next(code_rows))
            except StopIteration as exc:
                raise ValueError('Missing code') from exc
            units.append(RhythmToken(code, duration_code(block.duration_s)))
    if road is not None:
        groups.append(SegmentTokens((road,), tuple(units)))
    if next(code_rows, None) is not None:
        raise ValueError('Surplus code')
    result = tuple(groups)
    validate_e5_segments(result, num_roads)
    return result


def serialize_e5(segments, *, num_roads):
    validate_e5_segments(segments, num_roads)
    out = ['<traj>']
    for segment in segments:
        out.extend(('<seg>', f'<road_{segment.roads[0]}>'))
        if not segment.units:
            out.append('<empty>')
        for unit in segment.units:
            out.extend(f'<{p}_{v}>' for p,v in zip(PREFIXES, unit.code, strict=True))
            out.append(f'<dur_{unit.length}>')
    return ''.join([*out, '<end>'])


def parse_e5(text, *, num_roads, given_route=None):
    if not isinstance(text, str) or len(text) > 1000000:
        raise ValueError('Invalid E5 text')
    tokens = re.findall(r'<[^>]+>', text)
    if ''.join(tokens) != text or tokens[:1] != ['<traj>'] or tokens[-1:] != ['<end>']:
        raise ValueError('Invalid E5 envelope')
    i, result = 1, []
    def read(prefix):
        nonlocal i
        match = re.fullmatch(r'<' + prefix + r'_(0|[1-9][0-9]*)>', tokens[i]) if i < len(tokens)-1 else None
        if not match:
            raise ValueError('Expected ' + prefix)
        i += 1
        return int(match[1])
    while i < len(tokens)-1:
        if tokens[i] != '<seg>':
            raise ValueError('Expected road occurrence boundary')
        i += 1
        road, units = read('road'), []
        if i < len(tokens)-1 and tokens[i] == '<empty>':
            i += 1
        else:
            while i < len(tokens)-1 and tokens[i] != '<seg>':
                code = tuple(read(p) for p in PREFIXES)
                units.append(RhythmToken(code, read('dur')))
            if not units:
                raise ValueError('Missing rhythm or explicit empty marker')
        result.append(SegmentTokens((road,), tuple(units)))
    result = tuple(result)
    validate_e5_segments(result, num_roads)
    if given_route is not None and tuple(s.roads[0] for s in result) != tuple(given_route):
        raise ValueError('Generated route differs from public condition')
    return result
