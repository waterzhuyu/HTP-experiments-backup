"""Fit and audit E3′ road/time speed priors on authenticated pilot10 TRAIN only."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, load_manifest
from .stage2_generation_metrics import interval_metres
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths

TIMEZONES = {'chengdu': 'Asia/Shanghai', 'porto': 'Europe/Lisbon'}
CLASS_COLUMNS = {'chengdu': 'road_type', 'porto': 'highway_type'}
BINS = 96
STRENGTH = 20.
CONTROL_FIELDS = ('typical_mean_over15', 'typical_std_over15', 'log1p_typical_mean_over_log31')
PROBE_TARGETS = ('relative_mean_speed', 'low_speed_time_fraction', 'positive_duration_s')


def time_bins(epoch_s, city):
    ts = pd.to_datetime(np.asarray(epoch_s, dtype=np.float64), unit='s', utc=True)
    local = ts.tz_convert(TIMEZONES[city])
    return (48 * (local.weekday >= 5) + 2 * local.hour + local.minute // 30).to_numpy(dtype=np.int64)


def trip_intervals(row, num_roads):
    gps = np.asarray(row['geometry'], dtype=np.float64)
    time_s = np.asarray(row['time'], dtype=np.float64)
    roads = np.asarray(row['opath'])
    if (time_s.ndim != 1 or len(time_s) == 0 or gps.shape != (len(time_s), 2)
            or roads.shape != time_s.shape or roads.dtype.kind not in 'iu'
            or np.any(roads < 0) or np.any(roads >= num_roads)
            or not np.isfinite(time_s).all() or not np.isfinite(gps).all()
            or np.any(np.abs(gps) > [180., 90.])):
        raise ValueError('Selected raw GPS/time/road observations are misaligned')
    seconds = np.diff(time_s)
    if np.any(seconds < 0) or np.any(time_s < 946684800.):
        raise ValueError('Nondecreasing modern Unix timestamps required')
    speed = np.divide(interval_metres(gps), seconds, out=np.zeros_like(seconds), where=seconds > 0)
    return roads.astype(np.int64), time_s, seconds, speed


class Moments:
    def __init__(self, road_types):
        self.types, self.type_index = np.unique(road_types, return_inverse=True)
        support = (len(road_types), BINS)
        self.count = np.zeros(support, dtype=np.int64)
        self.seconds = np.zeros(support, dtype=np.float64)
        self.metres = np.zeros(support, dtype=np.float64)

    def update(self, roads, bins, seconds, speed):
        valid = (seconds > 0) & np.isfinite(speed) & (speed >= 0) & (speed <= 60)
        coords = (roads[valid], bins[valid])
        np.add.at(self.count, coords, 1)
        np.add.at(self.seconds, coords, seconds[valid])
        np.add.at(self.metres, coords, seconds[valid] * speed[valid])
        return int(np.count_nonzero(valid))

    def fitted(self):
        if not self.seconds.sum() > 0:
            raise ValueError('No usable positive TRAIN intervals')
        city_mean = float(self.metres.sum() / self.seconds.sum())
        def combine(values, seconds, count, parent):
            sample = np.divide(values, seconds, out=np.broadcast_to(parent, seconds.shape).copy(), where=seconds > 0)
            return parent + count / (count + STRENGTH) * (sample - parent)
        shape = (len(self.types), BINS)
        class_count = np.zeros(shape, dtype=np.int64)
        class_seconds, class_metres = np.zeros(shape), np.zeros(shape)
        for dest, source in ((class_count, self.count), (class_seconds, self.seconds), (class_metres, self.metres)):
            np.add.at(dest, self.type_index, source)
        class_mean = combine(class_metres.sum(1), class_seconds.sum(1), class_count.sum(1), city_mean)
        class_bin = combine(class_metres, class_seconds, class_count, class_mean[:, None])
        road_bin = combine(self.metres, self.seconds, self.count, class_bin[self.type_index])
        return dict(typical_mps=np.clip(road_bin, 1., 60.).astype(np.float32),
                    count=self.count, seconds=self.seconds, metres=self.metres,
                    road_type_index=self.type_index, road_classes=self.types,
                    class_bin_count=class_count, class_mean_mps=class_mean,
                    city_global_mean_mps=np.array(city_mean))


def iter_selected(path, selection):
    """Emit exactly the requested rows, in raw physical order, with canonical slots."""
    rows, ids = selection['raw_rows'], selection['traj_ids']
    order = np.argsort(rows, kind='stable')
    ordered = rows[order]
    file = pq.ParquetFile(path)
    if (len(rows) == 0 or len(rows) != len(ids) or ordered[0] < 0
            or ordered[-1] >= file.metadata.num_rows or np.any(np.diff(ordered) <= 0)):
        raise ValueError('Frozen row population is invalid')
    columns = ['traj_id', 'geometry', 'time', 'opath']
    base = cursor = 0
    for batch in file.iter_batches(batch_size=2048, columns=columns, use_threads=False):
        end = base + len(batch)
        nxt = np.searchsorted(ordered, end)
        if nxt > cursor:
            local = batch.take(ordered[cursor:nxt] - base).to_pylist()
            for slot, row in zip(order[cursor:nxt], local, strict=True):
                if row['traj_id'] != int(ids[slot]):
                    raise ValueError('Parquet row is not its frozen canonical trip')
                yield int(slot), row
        cursor, base = nxt, end
    if cursor != len(ids):
        raise ValueError('Incomplete exact split stream')


def point_prior(row, prior, city):
    roads, times, seconds, speed = trip_intervals(row, len(prior))
    bins = time_bins(times, city)
    return roads, bins, seconds, speed, prior[roads, bins]


def trip_labels(seconds, speed, typical_mps):
    weights = seconds.sum()
    if weights == 0:
        return np.full(len(CONTROL_FIELDS), np.nan), (np.nan, np.nan, 0.)
    typical = typical_mps[1:].astype(np.float64)
    mean = np.average(typical, weights=seconds)
    std = np.sqrt(np.average((typical - mean) ** 2, weights=seconds))
    controls = (mean / 15., std / 15., np.average(np.log1p(typical), weights=seconds) / np.log(31.))
    labels = (np.average(speed / typical, weights=seconds),
              np.average(speed < .5 * typical, weights=seconds), weights)
    return controls, labels


def coverage_for_split(path, split, selection, city, table, out):
    count = len(selection['traj_ids'])
    labels = np.empty((count, len(PROBE_TARGETS)))
    controls = np.empty((count, len(CONTROL_FIELDS)))
    coverage = np.zeros(4, dtype=np.int64)
    available_bins = np.zeros(BINS, dtype=bool)
    road_unseen = table['count'].sum(1) == 0
    seen = 0
    for slot, row in iter_selected(path, selection):
        roads, bins, seconds, speed, prior = point_prior(row, table['typical_mps'], city)
        controls[slot], labels[slot] = trip_labels(seconds, speed, prior)
        positive = seconds > 0
        rr, bb = roads[1:][positive], bins[1:][positive]
        available_bins[bb] = True
        n = table['count'][rr, bb]
        coverage += [len(n), np.count_nonzero(n == 0), np.count_nonzero(n < STRENGTH), np.count_nonzero(road_unseen[rr])]
        seen += 1
    if seen != count or coverage[0] == 0:
        raise ValueError('Incomplete split or no positive intervals')
    with (out / (split + '_labels.npz')).open('xb') as handle:
        np.savez(handle, traj_ids=selection['traj_ids'], labels=labels, prior_controls=controls,
                 label_columns=np.asarray(PROBE_TARGETS), control_columns=np.asarray(CONTROL_FIELDS))
    return dict(trips=seen, positive_intervals=int(coverage[0]), time_bins_seen=int(available_bins.sum()),
                trips_without_positive_duration=int(np.count_nonzero(labels[:, 2] == 0)),
                unseen_road_bin_fraction=float(coverage[1] / coverage[0]),
                below20_road_bin_fraction=float(coverage[2] / coverage[0]),
                unseen_road_fraction=float(coverage[3] / coverage[0]))


def execute(a, out, r):
    population, arrays, hashes = load_manifest(a.manifest, a.city)
    evidence = Evidence()
    evidence.hashes.update(hashes)
    data = Path(population['source_data'])
    raw = data / 'traj.parquet'
    prepared = evidence.record(data / 'run.json')
    road_path = data / 'rn/edge_info.csv'
    evidence.check(road_path, prepared['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(road_path, usecols=[CLASS_COLUMNS[a.city]])
    meta = roads[CLASS_COLUMNS[a.city]].fillna('unknown').astype(str).to_numpy(dtype=str)
    moments = Moments(meta)
    seen = considered = used = 0
    r.update(phase='fit_train', source_sha256=evidence.hashes.copy(), source_data=str(data),
             road_classes=CLASS_COLUMNS[a.city], road_count=len(roads))
    dump_json(out / 'run.json', r)
    for _, row in iter_selected(raw, arrays['train']):
        road, time_s, seconds, speed = trip_intervals(row, len(roads))
        bins = time_bins(time_s[1:], a.city)
        used += moments.update(road[1:], bins, seconds, speed)
        considered += len(speed)
        seen += 1
        if seen % 8192 == 0:
            r.update(train_trips=seen, train_intervals_considered=considered, train_intervals_used=used)
            dump_json(out / 'run.json', r)
            print(json.dumps(dict(city=a.city, phase='fit_train', trips=seen, intervals=used)), flush=True)
    if seen != len(arrays['train']['traj_ids']):
        raise ValueError('Only the whole frozen TRAIN may fit the prior')
    table = moments.fitted()
    fit_path = out / 'train_prior.npz'
    with fit_path.open('xb') as handle:
        np.savez(handle, **table)
    fit_sha = sha256(fit_path)
    r.update(phase='query_frozen_table', train_trips=seen, train_intervals_considered=considered,
             train_intervals_used=used, rejected_train_intervals=considered - used,
             fit_sha256=fit_sha, city_global_unclipped_mps=float(table['city_global_mean_mps']))
    dump_json(out / 'run.json', r)
    r['coverage'] = {}
    for split in SPLITS:
        r['coverage'][split] = coverage_for_split(raw, split, arrays[split], a.city, table, out)
        dump_json(out / 'run.json', r)
    if sha256(fit_path) != fit_sha:
        raise ValueError('Frozen TRAIN table changed during lookup')
    evidence.recheck()
    r['output_sha256'] = {p.name: sha256(p) for p in [fit_path, *(out / (s + '_labels.npz') for s in SPLITS)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=TIMEZONES, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Prior fitting requires empty CUDA visibility')
    out, commit = owned(a.output), revision()
    code = set(code_paths(__file__)) | {'third_party/htp/stage4_evaluation.py'}
    hashes = {k: sha256(ROOT / k) for k in sorted(code)}
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    r = dict(kind='stage3_e3prime_pilot10_speed_prior', status='running', phase='authenticate_population',
             city=a.city, population_manifest=str(owned(a.manifest)), policy=POLICY, data_fraction=.1,
             seed=42, timezone=TIMEZONES[a.city], time_bins=BINS, shrinkage_interval_count=STRENGTH,
             fit_speed_mps_bounds=[0, 60], lookup_speed_mps_bounds=[1, 60],
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             git_revision=commit, source_code_sha256=hashes, test_dispatch_allowed=False,
             started_utc=datetime.now(timezone.utc).isoformat(), device='cpu', gpu_hours=0,
             statistics_only=True, trainable_updates=0, formal_hypothesis_result=False)
    dump_json(out / 'run.json', r)
    try:
        execute(a, out, r)
        if any(sha256(ROOT / k) != value for k, value in hashes.items()):
            raise ValueError('Source changed during prior fitting')
        r.update(status='completed', phase='completed')
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r.update(ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
