"""Complete frozen-population native road/time audit, never a prefix matcher.

Read existing cpath/opath only to audit native full trips. Ambiguous occurrences
are reported, not silently discarded or claimed to be known. No model fitting.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import dump_json, revision, sha256
from .h1_sources import verified_rq_source
from .stage2_segments import DURATION_EDGES_S, _integer_vector


def monotone_occurrences(opath, cpath):
    """Earliest and latest strictly ordered embeddings of observed road runs.

    Consecutive observations of the same road form one run. A later observed
    return uses a later occurrence. Different earliest/latest mappings expose
    ambiguity (including invisible loops); no choice is asserted as ground truth.
    """
    observed = _integer_vector(opath, 'opath')
    route = _integer_vector(cpath, 'cpath')
    if not len(observed) or not len(route):
        raise ValueError('empty_path')
    starts = np.r_[0, np.flatnonzero(observed[1:] != observed[:-1]) + 1]
    runs = observed[starts]
    earliest = np.empty(len(runs), dtype=np.int64)
    latest = np.empty(len(runs), dtype=np.int64)
    j = 0
    for i, road in enumerate(runs):
        while j < len(route) and route[j] != road:
            j += 1
        if j == len(route):
            raise ValueError('opath_not_monotone_subsequence')
        earliest[i] = j
        j += 1
    j = len(route) - 1
    for i in range(len(runs) - 1, -1, -1):
        while j >= 0 and route[j] != runs[i]:
            j -= 1
        if j < 0:
            raise ValueError('opath_not_monotone_subsequence')
        latest[i] = j
        j -= 1
    sizes = np.diff(np.r_[starts, len(observed)])
    return np.repeat(earliest, sizes), np.repeat(latest, sizes)


def layout_counts(occurrences, times, road_count):
    """Exact native candidate counts for the deterministic earliest alignment.

    E3 structural token counts exclude language instructions/legacy delimiters;
    they are diagnostics, not an assertion of matched actual LLM token budgets.
    """
    occurrence = np.asarray(occurrences)
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or len(t) != len(occurrence) or not np.isfinite(t).all():
        raise ValueError('unaligned_or_nonfinite_time')
    dt = np.diff(t)
    if np.any(dt < 0):
        raise ValueError('decreasing_time')
    counts = np.bincount(occurrence, minlength=road_count)
    starts = np.cumsum(np.r_[0, counts[:-1]])
    live = counts > 0
    durations = t[(starts + counts - 1)[live]] - t[np.maximum(0, starts[live] - 1)]
    if not np.isclose(durations.sum(), t[-1] - t[0], rtol=0, atol=1e-7):
        raise ValueError('duration_partition_error')
    n, roads, nonempty = len(t), int(road_count), int(live.sum())
    e3b = int(((counts + 7) // 8).sum())
    e3c = nonempty
    empty = roads - nonempty
    bins = np.clip(np.searchsorted(DURATION_EDGES_S, durations, side='right') - 1, 0, 15)
    return dict(points=n, roads=roads, nonempty_roads=nonempty, empty_roads=empty,
        e3a_rq_tuples=(n + 7) // 8, e3b_rq_tuples=e3b, e3c_rq_tuples=e3c,
        e3a_content_and_codes=roads + 4 * ((n + 7) // 8) + 1,
        e3b_structural_tokens=2 + 2 * roads + 5 * e3b + empty,
        e3c_structural_tokens=2 + 2 * roads + 5 * e3c + empty,
        trip_points_per_road_sum=n / roads, trip_empty_fraction_sum=empty / roads,
        zero_duration_blocks=int((durations == 0).sum()),
        duration_saturated_blocks=int((durations >= DURATION_EDGES_S[-1]).sum()),
        duration_bins=np.bincount(bins, minlength=16), points_per_road=counts, dt=dt)


def _hist_quantiles(hist):
    if not hist:
        return None
    pairs = sorted(hist.items())
    values = np.array([x[0] for x in pairs], dtype=np.float64)
    cum = np.cumsum([x[1] for x in pairs])
    # Nearest-rank quantiles; histogram exact, no subsampling/interpolation.
    return {str(q): float(values[np.searchsorted(cum, max(1, int(np.ceil(q * cum[-1]))))])
            for q in (0, .01, .5, .99, 1)}


def audit_city(city, out, rev):
    source = verified_rq_source(f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    ids = source['raw'].traj_id.to_numpy()
    road_path = source['data'] / 'rn/edge_info.csv'
    source['evidence'].check(road_path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    road_count = len(pd.read_csv(road_path, usecols=[0]))
    membership = np.full(len(ids), -1, dtype=np.int8)
    split_names = ('train', 'validation', 'test')
    for i, split in enumerate(split_names):
        membership[source['indices'][split]] = i
    state = {s: dict(rows=0, invalid=Counter(), ambiguous_trips=0, ambiguous_points=0,
        totals=Counter(), dt=Counter(), points_per_road=Counter(),
        duration_bins=np.zeros(16, dtype=np.int64), point_lengths=Counter(), route_lengths=Counter())
        for s in split_names}
    offset = 0
    with (out / f'{city}_alignment_issues.jsonl').open('x') as issues:
        # GPS is not read here. Native geometry lengths will be authenticated in
        # the data adapter before model input; this audit checks time/opath.
        for batch in pq.ParquetFile(source['raw_path']).iter_batches(batch_size=2048,
                columns=['traj_id', 'cpath', 'opath', 'time']):
            batch_ids = batch.column('traj_id').to_numpy(zero_copy_only=False)
            if not np.array_equal(batch_ids, ids[offset:offset + len(batch_ids)]):
                raise ValueError('Raw row identity changed')
            for local, row in enumerate(batch.to_pylist()):
                split = split_names[int(membership[offset + local])]
                s = state[split]; s['rows'] += 1
                try:
                    if (any(r < 0 or r >= road_count for r in row['cpath'])
                            or any(r < 0 or r >= road_count for r in row['opath'])):
                        raise ValueError('road_outside_network')
                    earliest, latest = monotone_occurrences(row['opath'], row['cpath'])
                    counts = layout_counts(earliest, row['time'], len(row['cpath']))
                    ambiguous = int(np.count_nonzero(earliest != latest))
                    if ambiguous:
                        s['ambiguous_trips'] += 1; s['ambiguous_points'] += ambiguous
                        issues.write(json.dumps(dict(row=offset + local,
                            traj_id=row['traj_id'], split=split, issue='ambiguous_occurrence',
                            ambiguous_points=ambiguous)) + '\n')
                    s['dt'].update(counts.pop('dt').tolist())
                    s['points_per_road'].update(counts.pop('points_per_road').tolist())
                    s['duration_bins'] += counts.pop('duration_bins')
                    s['point_lengths'][counts['points']] += 1
                    s['route_lengths'][counts['roads']] += 1
                    s['totals'].update(counts)
                except ValueError as exc:
                    reason = str(exc); s['invalid'][reason] += 1
                    issues.write(json.dumps(dict(row=offset + local,
                        traj_id=row['traj_id'], split=split, issue=reason)) + '\n')
            offset += batch.num_rows
            if offset % (2048 * 25) == 0:
                print(city, offset, '/', len(ids), 'native rows audited', flush=True)
    if offset != len(ids):
        raise ValueError('Incomplete native population coverage')
    summary = {}
    for split, s in state.items():
        if s['rows'] != source['counts'][split]:
            raise ValueError('Incomplete frozen split coverage')
        total = dict(s['totals'])
        valid = s['rows'] - sum(s['invalid'].values())
        summary[split] = dict(rows=s['rows'], valid_native_layout_rows=valid,
            invalid_reasons=dict(s['invalid']), ambiguous_trips=s['ambiguous_trips'],
            ambiguous_points=s['ambiguous_points'], totals=total,
            mean_points_per_route_occurrence=total['points'] / total['roads'] if total.get('roads') else None,
            mean_trip_points_per_route_occurrence=total['trip_points_per_road_sum'] / valid if valid else None,
            mean_trip_empty_fraction=total['trip_empty_fraction_sum'] / valid if valid else None,
            empty_route_occurrence_fraction=total['empty_roads'] / total['roads'] if total.get('roads') else None,
            dt_seconds_histogram={str(k):v for k,v in sorted(s['dt'].items())},
            dt_seconds_quantiles=_hist_quantiles(s['dt']),
            points_per_road_histogram={str(k):v for k,v in sorted(s['points_per_road'].items())},
            points_per_road_quantiles=_hist_quantiles(s['points_per_road']),
            duration_bin_counts=s['duration_bins'].tolist(),
            point_lengths_histogram={str(k):v for k,v in sorted(s['point_lengths'].items())},
            route_lengths_histogram={str(k):v for k,v in sorted(s['route_lengths'].items())})
    source['evidence'].recheck()
    record = dict(city=city, status='completed', git_revision=rev, splits=summary,
        source_sha256=source['evidence'].hashes, issue_file=f'{city}_alignment_issues.jsonl',
        issue_sha256=sha256(out / f'{city}_alignment_issues.jsonl'),
        ready_for_unambiguous_native_alignment=all(not s['invalid_reasons'] and not s['ambiguous_trips']
                                                  for s in summary.values()),
        limitations=['Native full-trip caches only; unusable as prefix matching evidence',
            'Candidate token counts conditional on earliest mapping where ambiguous; no trips dropped',
            'Structural counts omit legacy wrappers and natural language; not actual token-budget equality',
            'No GPS geometry/relative targets read, no CRS/projection check or model training',
            'TEST metadata audit is descriptive only; no TEST fitting or threshold choice'])
    dump_json(out / f'{city}.json', record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rev = revision(); started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(kind='stage2_full_frozen_population_layout_audit', status='running',
        git_revision=rev, seed=42, gpu_hours=0, started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        cities={}, full_data=True, model_training=False, formal_hypothesis_result=False,
        source_sha256={n:sha256(n) for n in ['src/htp_reproduction/stage2_layout_audit.py',
            'src/htp_reproduction/stage2_segments.py','src/htp_reproduction/h1_sources.py','uv.lock']})
    dump_json(args.output / 'run.json', report)
    try:
        for city in ('chengdu','porto'):
            result = audit_city(city, args.output, rev)
            report['cities'][city] = dict(report=f'{city}.json', sha256=sha256(args.output / f'{city}.json'),
                rows=sum(s['rows'] for s in result['splits'].values()),
                ready_for_unambiguous_native_alignment=result['ready_for_unambiguous_native_alignment'])
            dump_json(args.output / 'run.json', report)
        report['status'] = 'completed'
    except BaseException:
        report['status'] = 'failed'; report['error'] = traceback.format_exc()
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        dump_json(args.output / 'run.json', report)


if __name__ == '__main__':
    main()
