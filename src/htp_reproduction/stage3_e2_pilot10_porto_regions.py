"""Freeze disjoint Porto road regions for the D5 transfer fallback."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import shapely

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage3_e2_pilot10_od_routes import city_data, evaluate_city, transitions
from .stage3_e5_pilot10_training import code_paths


SIDES = {'west': -1, 'east': 1}
BUFFER_METRES = 250.
EARTH_RADIUS_METRES = 6371000.
SEED = 42


def classify_roads(geometry):
    bbox = shapely.total_bounds(geometry)
    if bbox.shape != (4,) or not np.isfinite(bbox).all() or bbox[2] <= bbox[0]:
        raise ValueError('Finite WGS84 Porto road bounds required')
    meridian = (bbox[0] + bbox[2]) / 2.
    latitude = (bbox[1] + bbox[3]) / 2.
    longitude_offset = BUFFER_METRES / (EARTH_RADIUS_METRES * np.pi / 180. * np.cos(np.deg2rad(latitude)))
    road_bounds = shapely.bounds(geometry)
    if not np.isfinite(road_bounds).all():
        raise ValueError('Every Porto road must have nonempty finite geometry')
    region = np.zeros(len(geometry), dtype=np.int8)
    region[road_bounds[:, 2] <= meridian - longitude_offset] = SIDES['west']
    region[road_bounds[:, 0] >= meridian + longitude_offset] = SIDES['east']
    return region, dict(bbox_wgs84=bbox.tolist(), meridian_lon=meridian, center_lat=latitude,
                        west_max_lon=meridian-longitude_offset, east_min_lon=meridian+longitude_offset)


def disjoint_routes(routes, road_region):
    partitions = {side: {} for side in SIDES}
    for ident, route in routes.items():
        side = road_region[route[0]]
        if side and np.all(road_region[route] == side):
            name = 'west' if side == SIDES['west'] else 'east'
            partitions[name][ident] = route
    return partitions


def matched_training(splits):
    n = min(map(len, splits.values()))
    if not n:
        raise ValueError('Both Porto regions require nonempty TRAIN')
    matched = {}
    for side, values in splits.items():
        # Sorted canonical IDs make the sampling independent of Parquet traversal.
        ids = np.asarray(sorted(values), dtype=np.int64)
        if len(ids) > n:
            ids = np.sort(np.random.default_rng(SEED).choice(ids, size=n, replace=False))
        matched[side] = {int(i): values[i] for i in ids}
    return matched


def execute(args, out, r, e):
    city = city_data('porto', args, e)
    pop = e.record(args.porto_manifest / 'run.json')
    road_file = Path(pop['source_data']) / 'rn/edge_info.csv'
    if str(road_file.resolve()) not in e.hashes:
        raise ValueError('Road geometry must be bound to the same verified static source')
    roads = pd.read_csv(road_file, usecols=['geometry'])
    region, boundaries = classify_roads(shapely.from_wkt(roads['geometry'].to_numpy()))
    if len(region) != len(city['graph']):
        raise ValueError('Porto road geometry and graph disagree')
    np.save(out/'road_region.npy', region, allow_pickle=False)
    partitions = {split: disjoint_routes(city[split], region) for split in ('train','validation')}
    train = matched_training(partitions['train'])
    comparison = {}
    selection = {}
    for name, code in SIDES.items():
        val = partitions['validation'][name]
        if not val:
            raise ValueError('Both Porto regions require held-out validation routes')
        if train[name].keys() & val.keys():
            raise ValueError('Road-region TRAIN/VAL canonical IDs overlap')
        for split,data in (('train',train[name]),('validation',val)):
            np.save(out/f'{name}_{split}_ids.npy', np.asarray(sorted(data),dtype=np.int64), allow_pickle=False)
        keep = region == code
        graph = [{j for j in links if keep[j]} if keep[i] else set()
                 for i, links in enumerate(city['graph'])]
        comparison[name] = dict(city, graph=graph, train=train[name], validation=val)
        selection[name] = dict(roads=int(keep.sum()), train_eligible=len(partitions['train'][name]),
                               train_matched=len(train[name]), validation=len(val),
                               train_transitions=sum(len(route)-1 for route in train[name].values()))
    factor_counts = {side:transitions(info['train'].values(), info['factors'])
                     for side,info in comparison.items()}
    results = {}
    for target,source in (('west','east'),('east','west')):
        rows = [{'a':a,'b':b,'count':n} for (a,b),n in sorted(factor_counts[target].items())]
        dump_json(out/f'{target}_train_factor_bigrams.json', rows)
        result = evaluate_city(f'porto_{target}', comparison[target], source, factor_counts[source],
                               factor_counts[target], out)
        result.update(region=target, road_id_vocabulary=selection[target]['roads'], source_training_region=source)
        results[target] = result
    rejected = {split:len(city[split])-sum(len(x) for x in groups.values()) for split,groups in partitions.items()}
    r.update(boundaries=boundaries, source_full_trips={s:len(city[s]) for s in partitions},
             cross_or_buffer_trip_exclusions=rejected, region_selections=selection,
             region_result=results, source_sha256=e.hashes,
             output_sha256={p.name:sha256(p) for p in out.iterdir() if p.name!='run.json'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--porto-manifest', type=Path, required=True)
    p.add_argument('--porto-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('D5 road region fallback audit is CPU only')
    args.porto_manifest, out = owned(args.porto_manifest), owned(args.output)
    e = Evidence()
    sources = set(code_paths(__file__)) | {f'src/htp_reproduction/{name}.py' for name in
        ('stage3_e2_pilot10_content','stage3_e2_pilot10_od_routes')}
    code = {k:sha256(ROOT/k) for k in sorted(sources)}
    out.mkdir(parents=True, exist_ok=False)
    r = dict(kind='stage3_e2_pilot10_porto_d5_regions', status='running', seed=SEED, data_fraction=.1,
             buffer_each_side_m=BUFFER_METRES, city='porto', gpu_hours=0, population_policy=POLICY,
             split='validation', test_dispatch_allowed=False, git_revision=revision(), source_code_sha256=code,
             road_partition='Whole LINESTRING west or east of original graph bounding-box mid-meridian; '
                            '250 m gap facing each side; a trip must use only roads in one region.',
             source_training='Exact matched source and in-region TRAIN trip counts. If unequal, sample the '
                             'larger set without replacement with NumPy default_rng(42) from sorted canonical IDs.',
             scope='Formal D5 fallback cohort and count-based OD route baseline. Qwen and GPS not evaluated.',
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json', r)
    try:
        execute(args, out, r, e)
        e.recheck()
        if any(sha256(ROOT/k)!=h for k,h in code.items()):
            raise ValueError('Porto region code changed during run')
        r['status']='completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(out/'run.json', r)


if __name__=='__main__':
    main()
