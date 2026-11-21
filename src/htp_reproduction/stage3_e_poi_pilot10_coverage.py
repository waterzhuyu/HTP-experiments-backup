"""Audit historical Porto OSM node-POI coverage around the original roads."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, load_manifest
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e2_pilot10_content import read_routes
from .stage3_e5_pilot10_training import code_paths


SCOPE = 'Porto historical conservative coverage: OSM visible tagged nodes unchanged since before TRAIN start.'
RADIUS_M = 500.
KEYS = ('amenity', 'shop', 'tourism', 'leisure', 'office', 'healthcare')
SOURCE = 'https://download.geofabrik.de/europe/portugal-140101.osm.pbf'
EXTRACTOR = ROOT / 'scripts/extract_porto_d6_poi_nodes.py'
UNNAMED_ROADS = {'', '[]', 'none', 'nan', 'unnamed', 'unnamed road'}


def train_start(raw, selected_rows):
    parquet = pq.ParquetFile(raw)
    ordered = np.sort(selected_rows)
    offset = index = 0
    minimum = None
    for rg in range(parquet.num_row_groups):
        end = offset + parquet.metadata.row_group(rg).num_rows
        stop = int(np.searchsorted(ordered, end))
        if index < stop:
            pos = ordered[index:stop] - offset
            table = parquet.read_row_group(rg, columns=['time']).take(pos)
            earliest = min(int(item[0]) for item in table['time'].to_pylist())
            minimum = earliest if minimum is None else min(minimum, earliest)
        offset, index = end, stop
    if minimum is None or index != len(selected_rows):
        raise ValueError('Exact selected TRAIN start time required')
    return datetime.fromtimestamp(minimum, timezone.utc)


def point_source(a, earliest, e):
    pbf = owned(a.pbf)
    points = owned(a.points)
    e.check(pbf, a.pbf_sha256)
    e.check(points, a.points_sha256)
    artifact = e.record(points)
    required = dict(kind='porto_d6_geofabrik_pre_cutoff_poi_nodes', status='completed', source_url=SOURCE,
                    source_pbf_sha256=a.pbf_sha256, extractor_sha256=e.check(EXTRACTOR),
                    source_pbf_bytes=pbf.stat().st_size, extractor_osmium='4.3.2', tag_keys=list(KEYS))
    if any(artifact.get(k) != v for k, v in required.items()):
        raise ValueError('Authentic public-archive extraction manifest required')
    cutoff = datetime.fromisoformat(artifact['cutoff_exclusive_utc'])
    if cutoff > earliest:
        raise ValueError('OSM cutoff must predate selected TRAIN observations')
    nodes = artifact['nodes']
    if len(nodes) != artifact['counts']['selected_pre_cutoff_nodes'] or len({r['id'] for r in nodes}) != len(nodes):
        raise ValueError('Unique frozen OSM point identities required')
    if any(datetime.fromisoformat(r['timestamp']) >= cutoff or r['version'] < 1
           or not r['keys'] or not set(r['keys']).issubset(KEYS) for r in nodes):
        raise ValueError('Ineligible POI at or after the cutoff')
    counts = Counter(key for row in nodes for key in row['keys'])
    if dict(counts) != artifact['tag_counts']:
        raise ValueError('Archived class totals differ')
    return artifact


def spatial_counts(roads, points, frame):
    lower = np.asarray(frame[:2], dtype=np.float64)
    upper = np.asarray(frame[2:], dtype=np.float64)
    origin = (lower + upper) / 2
    scale = np.array([np.cos(np.deg2rad(origin[1])), 1.]) * (6371000. * np.pi / 180.)
    geometry = shapely.from_wkt(roads['geometry'].to_numpy())
    coast = shapely.total_bounds(geometry)
    if np.any((coast[:2] - lower) * scale < RADIUS_M) or np.any((upper - coast[2:]) * scale < RADIUS_M):
        raise ValueError('Archive extraction bounds must contain every road buffer')
    coords = np.array([(row['lon'], row['lat']) for row in points], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all() or np.any(coords < lower) or np.any(coords > upper):
        raise ValueError('Expected finite WGS84 POI nodes in the frozen archival region')
    metric = shapely.transform(geometry, lambda xy: (xy - origin) * scale)
    tree = shapely.STRtree(shapely.points((coords - origin) * scale))
    road_ids, point_ids = tree.query(metric, predicate='dwithin', distance=RADIUS_M)
    total = np.bincount(road_ids, minlength=len(roads))
    by_key = []
    for key in KEYS:
        contains = np.array([key in v['keys'] for v in points])
        by_key.append(np.bincount(road_ids[contains[point_ids]], minlength=len(roads)))
    return total, np.column_stack(by_key)


def execute(a, out, r, e):
    manifest, selections, provenance = load_manifest(a.manifest, 'porto')
    pin(e, provenance)
    path = Path(manifest['source_data'])
    e.check(path / 'run.json', manifest['source_sha256'][str(path / 'run.json')])
    prepared = e.record(path / 'run.json')
    raw = path / 'traj.parquet'
    road_file = path / 'rn/edge_info.csv'
    e.check(raw, prepared['source_sha256']['traj.parquet'])
    e.check(road_file, prepared['source_sha256']['rn/edge_info.csv'])
    earliest = train_start(raw, selections['train']['raw_rows'])
    art = point_source(a, earliest, e)
    road_frame = pd.read_csv(road_file)
    road_count = len(road_frame)
    total, by_key = spatial_counts(road_frame, art['nodes'], art['bounding_box_wgs84'])
    train = read_routes(raw, {'train': selections['train']}, road_count)['train']
    exposure = Counter(i for route in train.values() for i in route)
    freq = np.asarray([exposure[i] for i in range(road_count)], dtype=np.int64)
    seen = freq > 0
    if not seen.any() or not len(train):
        raise ValueError('Nonempty selected TRAIN route exposure required')
    known_name = road_frame['road_name'].dropna().astype(str).str.strip().str.lower()
    fields = dict(highway_type_nonmissing=float(road_frame['highway_type'].notna().mean()),
                  lanes_positive=float((road_frame['lanes'] > 0).mean()),
                  road_name_nonempty=float((~known_name.isin(UNNAMED_ROADS)).sum() / road_count))
    np.savez(out / 'road_poi_counts.npz', total=total, counts_by_key=by_key, train_road_visits=freq)
    r.update(earliest_selected_train_start_utc=earliest.isoformat(), train_trips=len(train),
             source_public={k: v for k, v in art.items() if k != 'nodes'}, static_road_fields=fields,
             metrics=dict(network_roads=road_count, train_observed_roads=int(seen.sum()),
                          roads_with_poi=int((total > 0).sum()), network_road_coverage=float((total > 0).mean()),
                          train_seen_road_coverage=float((total[seen] > 0).mean()),
                          train_road_visit_coverage=float(freq[total > 0].sum()/freq.sum()),
                          point_count_quantiles={str(q):float(np.quantile(total,q)) for q in (0,.25,.5,.75,.95,1.)},
                          fraction_with_each_key={k:float((by_key[:,i]>0).mean()) for i,k in enumerate(KEYS)}),
             output_sha256={'road_poi_counts.npz':sha256(out / 'road_poi_counts.npz')},
             source_sha256=e.hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('manifest', 'pbf', 'points', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('manifest-sha256', 'pbf-sha256', 'points-sha256'):
        p.add_argument('--' + n, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('POI data coverage audit is CPU only')
    e = Evidence()
    e.check(owned(a.manifest) / 'run.json', a.manifest_sha256)
    out = owned(a.output)
    sources = set(code_paths(__file__)) | {str(EXTRACTOR.relative_to(ROOT))}
    code = {n: sha256(ROOT / n) for n in sorted(sources)}
    out.mkdir(parents=True, exist_ok=False)
    r = dict(kind='stage3_porto_pilot10_e_poi_coverage', status='running', city='porto', seed=42,
             population_policy=POLICY, test_dispatch_allowed=False, gpu_hours=0, source_code_sha256=code,
             radius_m=RADIUS_M, scope=SCOPE, git_revision=revision(),
             projection='Local equirectangular with midpoint latitude and sphere radius 6371000 m',
             category_order=list(KEYS), started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', r)
    try:
        execute(a, out, r, e)
        e.recheck()
        if any(sha256(ROOT / n) != h for n, h in code.items()):
            raise ValueError('POI audit source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
