"""Selected-GPS-only matching with the pinned, unchanged FMM STMATCH CLI.

Never accepts full cpath/opath or destination labels. All network/trajectory
coordinates use one explicitly recorded local metre frame. CLI output is kept
single-threaded: upstream loses the trajectory ID on no-candidate failure, so
its one-row-per-input order is required to retain those rows correctly.
"""
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
import shapely

from .common import dump_json, sha256
from .h1_views import GPSView


IMAGE = 'htp-fmm:19ef34e1-cpu-v1'
IMAGE_ID = 'sha256:9a34272bdf240d33c625350a3e2196f5b63bbbcecf4986fe50db17c9c2fe3c29'
FMM_SOURCE = '19ef34e1f57ff2f2484231aa0d01dfffea986ec1'
LOCAL_SRS = 'LOCAL_CS["HTP local equirectangular",LOCAL_DATUM["Shared raw coordinate frame",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'


@dataclass(frozen=True)
class LocalFrame:
    lon0: float
    lat0: float
    radius_m: float = 6371008.8

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.lon0, self.lat0, self.radius_m)) or self.radius_m <= 0 or abs(self.lat0) >= 89 or abs(self.lon0) > 180:
            raise ValueError('Invalid fixed local coordinate frame')

    @classmethod
    def from_mbr(cls, mbr):
        return cls((mbr['min_lon'] + mbr['max_lon']) / 2,
                   (mbr['min_lat'] + mbr['max_lat']) / 2)

    @property
    def scale(self):
        return self.radius_m * np.pi / 180 * np.array([math.cos(math.radians(self.lat0)), 1.])

    def project(self, lonlat):
        x = np.asarray(lonlat, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or np.any(np.abs(x) > [180, 90]):
            raise ValueError('Finite longitude/latitude degree pairs required')
        return (x - [self.lon0, self.lat0]) * self.scale

    def inverse(self, xy):
        x = np.asarray(xy, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError('Finite local metre coordinates required')
        return x / self.scale + [self.lon0, self.lat0]


@dataclass(frozen=True)
class MatchConfig:
    candidates: int = 8
    radius_m: float = 300.
    error_m: float = 50.
    vmax_mps: float = 30.
    factor: float = 1.5
    reverse_tolerance: float = 0.

    def __post_init__(self):
        if isinstance(self.candidates, bool) or not isinstance(self.candidates, int) or self.candidates < 1:
            raise ValueError('Positive integer candidates required')
        if (not all(math.isfinite(v) and v > 0 for v in [self.radius_m, self.error_m, self.vmax_mps, self.factor])
                or not math.isfinite(self.reverse_tolerance) or self.reverse_tolerance < 0):
            raise ValueError('Invalid explicit matching parameters')


def verified_image():
    actual = subprocess.check_output(['docker', 'image', 'inspect', IMAGE, '--format', '{{.Id}}'], text=True).strip()
    if actual != IMAGE_ID:
        raise ValueError('FMM image differs from recorded build')
    return actual


def docker_command(output, network=None):
    cmd = ['docker', 'run', '--rm', '--network=none', '--cpus=1', '--memory=4g',
        '--user', f'{os.getuid()}:{os.getgid()}', '--env', 'OMP_NUM_THREADS=1',
        '--volume', f'{Path(output).resolve()}:/job:rw']
    if network is not None:
        cmd += ['--volume', f'{Path(network).resolve()}:/network:ro']
    return cmd + [IMAGE_ID]


def run_command(command, log):
    with Path(log).open('x') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'FMM/GDAL exited {result.returncode}; preserve log {log}')


def network_features(geometries, adjacency, frame):
    starts = defaultdict(list)
    ends = []
    for i, points in enumerate(geometries):
        if len(points) < 2:
            raise ValueError('Road must contain at least two vertices')
        starts[tuple(points[0])].append(i)
        ends.append(tuple(points[-1]))
    implied = {(i, j) for i, end in enumerate(ends) for j in starts.get(end, [])}
    expected = set(map(tuple, np.asarray(adjacency, dtype=np.int64).tolist()))
    if implied != expected:
        raise ValueError('Endpoint topology differs from original directed edge graph')
    nodes = {point:i + 1 for i, point in enumerate(sorted(set(starts) | set(ends)))}
    features, lengths = [], []
    for i, points in enumerate(geometries):
        xy = frame.project(points)
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        if length <= 0:
            raise ValueError('Zero-length projected road')
        features.append(dict(type='Feature', properties=dict(id=i + 1,
            source=nodes[tuple(points[0])], target=nodes[tuple(points[-1])]),
            geometry=dict(type='LineString', coordinates=xy.tolist())))
        lengths.append(length)
    return features, np.array(lengths), dict(nodes=len(nodes), roads=len(features), adjacency_pairs=len(implied), topology_exact=True)


def build_network(road_csv, graph_csv, mbr, output):
    """Export static roads with unchanged IDs/direction; no trajectory is read."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frame = LocalFrame.from_mbr(mbr)
    roads = pd.read_csv(road_csv)
    geoms = [np.asarray(shapely.from_wkt(g).coords) for g in roads.geometry]
    adjacency = pd.read_csv(graph_csv)[['from_edge_id','to_edge_id']].to_numpy(dtype=np.int64)
    features, lengths, audit = network_features(geoms, adjacency, frame)
    r = dict(kind='stage2_static_matching_network', status='building', image=IMAGE,
        image_id=verified_image(), fmm_source=FMM_SOURCE, frame=asdict(frame), mbr=mbr,
        coordinate_semantics='Same numerical raw lon/lat frame for road and GPS, local equirectangular metres; no assertion that unpublished datum is WGS84/GCJ02',
        road_id_mapping='FMM edge ID = original row-position road ID + 1; no new/merged/reversed edges',
        source_sha256={str(Path(p).resolve()):sha256(p) for p in [road_csv, graph_csv]}, **audit)
    dump_json(output / 'run.json', r)
    (output / 'network.geojson').write_text(json.dumps(dict(type='FeatureCollection', features=features), allow_nan=False))
    np.save(output / 'road_lengths_m.npy', lengths, allow_pickle=False)
    np.save(output / 'adjacency.npy', adjacency, allow_pickle=False)
    command = docker_command(output) + ['ogr2ogr','-f','ESRI Shapefile','/job/network.shp',
        '/job/network.geojson','-nlt','LINESTRING','-a_srs',LOCAL_SRS]
    r['export_command'] = command
    run_command(command, output / 'export.log')
    command = docker_command(output) + ['ogr2ogr','-f','CSV','/job/roundtrip.csv','/job/network.shp','-lco','GEOMETRY=AS_WKT']
    r['roundtrip_command'] = command
    run_command(command, output / 'roundtrip.log')
    back = pd.read_csv(output / 'roundtrip.csv')
    if len(back) != len(features): raise ValueError('GDAL changed road count')
    for row, feature in zip(back.itertuples(index=False), features, strict=True):
        if (row.id, row.source, row.target) != tuple(feature['properties'][k] for k in ['id','source','target']):
            raise ValueError('GDAL changed ID or directed nodes')
        np.testing.assert_allclose(np.asarray(shapely.from_wkt(row.WKT).coords), feature['geometry']['coordinates'], rtol=1e-12, atol=1e-6)
    r.update(status='completed', gdal_roundtrip_all_roads_verified=True,
        output_sha256={p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'run.json'})
    dump_json(output / 'run.json', r)
    return r


def load_network(path):
    path = Path(path)
    r = json.loads((path / 'run.json').read_text())
    if r.get('kind') != 'stage2_static_matching_network' or r.get('status') != 'completed' or r['image_id'] != IMAGE_ID:
        raise ValueError('Authenticated completed static network required')
    for name, expected in r['output_sha256'].items():
        if sha256(path / name) != expected: raise ValueError('Network output changed: ' + name)
    for name, expected in r['source_sha256'].items():
        if sha256(name) != expected: raise ValueError('Network source changed: ' + name)
    return dict(path=path.resolve(), record=r, frame=LocalFrame(**r['frame']),
        lengths=np.load(path / 'road_lengths_m.npy', allow_pickle=False),
        adjacency=set(map(tuple, np.load(path / 'adjacency.npy', allow_pickle=False).tolist())))


def write_selected_views(views, frame, path):
    if not views or any(not isinstance(view, GPSView) for view in views):
        raise ValueError('Only explicit selected GPSView inputs are accepted')
    if len(set((v.traj_id, v.name) for v in views)) != len(views):
        raise ValueError('Repeated trip/view identity')
    with Path(path).open('x') as stream:
        stream.write('id;geom;timestamp\n')
        for i, view in enumerate(views):
            xy = frame.project(view.lonlat)
            geometry = 'LINESTRING (' + ','.join(f'{x:.17g} {y:.17g}' for x,y in xy) + ')'
            times = ','.join(f'{t:.17g}' for t in view.timestamps_s)
            stream.write(f'{i};{geometry};{times}\n')


def _ids(value, roads):
    if not value: return np.empty(0, dtype=np.int64)
    pieces = value.split(',')
    if not all(re.fullmatch(r'[0-9]+', p) for p in pieces):
        raise ValueError('Noninteger engine road ID')
    result = np.array([int(p)-1 for p in pieces], dtype=np.int64)
    if np.any(result < 0) or np.any(result >= roads):
        raise ValueError('Engine road ID outside original road vocabulary')
    return result


def _values(value, expected):
    result = np.array([float(x) for x in value.split(',')], dtype=np.float64) if value else np.empty(0)
    if len(result) != expected or not np.isfinite(result).all():
        raise ValueError('Incomplete/nonfinite per-observation output')
    return result


def route_occurrences(cpath, opath, tpath, roads):
    """Recover the engine's exact occurrence indices, including invisible loops."""
    if not len(cpath) or not len(opath) or cpath[0] != opath[0]:
        raise ValueError('Missing or inconsistent matched route')
    paths = tpath.split('|') if tpath else []
    if len(paths) != len(opath)-1:
        raise ValueError('Missing per-transition paths')
    index = 0
    result = [0]
    for i, value in enumerate(paths):
        segment = _ids(value, roads)
        if not len(segment) or segment[0] != opath[i] or segment[-1] != opath[i+1]:
            raise ValueError('Transition endpoints disagree with matched observations')
        end = index + len(segment)-1
        if not np.array_equal(segment, cpath[index:end+1]):
            raise ValueError('Transition route disagrees with full selected-view route')
        index = end
        result.append(index)
    if index != len(cpath)-1:
        raise ValueError('Unobserved leading/trailing route expansion')
    return np.array(result, dtype=np.int64)


def parse_result(row, view, serial, network, config):
    n = len(view.lonlat); roads = len(network['lengths'])
    opath, cpath = _ids(row['opath'], roads), _ids(row['cpath'], roads)
    duration = _values(row['duration'], n-1)
    np.testing.assert_allclose(duration, np.diff(view.timestamps_s), atol=1e-6, rtol=1e-6)
    engine_id = int(row['id'])
    result = dict(traj_id=view.traj_id, view=view.name, native_length=view.native_length,
        native_indices=view.native_indices.tolist(), selected_points=n, selected_input_sha256=view.input_sha256,
        engine_id=engine_id, input_serial=serial, opath=opath.tolist(), cpath=cpath.tolist())
    if not len(opath) and not len(cpath):
        if engine_id not in {0, serial}:
            raise ValueError('Unexpected failure ID in ordered CLI output')
        if any(row[k] for k in ['error','offset','pgeom','tpath','length']):
            raise ValueError('Partial no-candidate output')
        return dict(result, status='unmatched_no_candidate', engine_id_recovered_by_order=engine_id != serial)
    if engine_id != serial or len(opath) != n:
        raise ValueError('Matched result identity or observed point count changed')
    if not len(cpath):
        return dict(result, status='unmatched_disconnected', engine_id_recovered_by_order=False)
    occurrence = route_occurrences(cpath, opath, row['tpath'], roads)
    if any((int(a),int(b)) not in network['adjacency'] for a,b in zip(cpath[:-1],cpath[1:])):
        raise ValueError('Matched route violates original directed adjacency')
    error, offset, length = (_values(row[k], n) for k in ['error','offset','length'])
    if np.any(error < 0) or np.any(error > config.radius_m + .001):
        raise ValueError('Matched errors outside candidate radius')
    np.testing.assert_allclose(length, network['lengths'][opath], atol=1e-6, rtol=1e-9)
    if np.any(offset < 0) or np.any(offset > length + .01):
        raise ValueError('Matched offset outside its road')
    match = re.fullmatch(r'LINESTRING\s*\((.*)\)', row['pgeom'].strip(), flags=re.IGNORECASE)
    if match is None: raise ValueError('Projected points WKT missing')
    projected = np.array([[float(v) for v in point.split()] for point in match[1].split(',')])
    if projected.shape != (n,2) or not np.isfinite(projected).all():
        raise ValueError('Projected selected point count changed')
    distances = np.linalg.norm(projected - network['frame'].project(view.lonlat), axis=1)
    np.testing.assert_allclose(distances, error, atol=.001, rtol=1e-5)
    return dict(result, status='matched', occurrence=occurrence.tolist(), error_m=error.tolist(),
        offset_m=offset.tolist(), projected_lonlat=network['frame'].inverse(projected).tolist(),
        engine_id_recovered_by_order=False)


def match_selected_views(views, network, output, config=MatchConfig()):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    verified_image()
    write_selected_views(views, network['frame'], output / 'input.csv')
    command = docker_command(output, network['path']) + ['stmatch','--network','/network/network.shp',
        '--network_id','id','--source','source','--target','target','--gps','/job/input.csv',
        '--gps_id','id','--gps_geom','geom','--gps_timestamp','timestamp','--candidates',str(config.candidates),
        '--radius',str(config.radius_m),'--error',str(config.error_m),'--vmax',str(config.vmax_mps),
        '--factor',str(config.factor),'--reverse_tolerance',str(config.reverse_tolerance),
        '--output','/job/raw_result.csv','--output_fields','opath,cpath,tpath,pgeom,offset,error,length,duration',
        '--log_level','2','--step','10000']
    record = dict(status='running', command=command, parameters=asdict(config), image_id=IMAGE_ID,
        rows=len(views), input_sha256=sha256(output/'input.csv'), omp=False,
        source_view_fingerprints=[view.input_sha256 for view in views])
    dump_json(output / 'run.json', record)
    run_command(command, output / 'matcher.log')
    if 'Run map matching in single thread' not in (output / 'matcher.log').read_text():
        raise ValueError('Ordered single-thread CLI execution was not confirmed')
    with (output / 'raw_result.csv').open() as stream:
        rows = list(csv.DictReader(stream, delimiter=';'))
    if len(rows) != len(views):
        raise ValueError('Matcher dropped or duplicated selected views')
    results = [parse_result(row,view,i,network,config) for i,(row,view) in enumerate(zip(rows,views,strict=True))]
    with (output / 'matches.jsonl').open('x') as stream:
        for result in results: stream.write(json.dumps(result, allow_nan=False)+'\n')
    record.update(status='completed', matched=sum(r['status']=='matched' for r in results),
        output_sha256={n:sha256(output/n) for n in ['raw_result.csv','matcher.log','matches.jsonl']})
    dump_json(output / 'run.json', record)
    return results
