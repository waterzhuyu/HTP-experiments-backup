"""Read the complete authenticated E-detail feature population."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import ROOT
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, load_manifest
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code

TRAIN_FIELDS = ('hidden', 'target_local_m', 'gap_ratio', 'reset')
VAL_FIELDS = TRAIN_FIELDS + ('pred_basis', 'baseline_offset_m', 'center_lonlat', 'reference_lonlat',
                             'timestamps_s', 'pred_road_id', 'ref_road_id')


def read_split(folder, meta, split, canonical_ids, width, num_roads, evidence):
    fields = TRAIN_FIELDS if split == 'train' else VAL_FIELDS
    points, trips = meta['points'], meta['trips']
    if meta['status'] != 'completed' or trips != len(canonical_ids) or points < trips:
        raise ValueError('Incomplete feature split')
    all_offsets = np.zeros(trips + 1, dtype=np.int64)
    all_values = {}
    ti = pi = resets = 0
    expected_files = []
    for i, item in enumerate(meta['shards']):
        path = folder / split / f'chunk_{i:06d}.npz'
        expected_files.append(path)
        if Path(item['path']) != path:
            raise ValueError('Unexpected frozen feature path')
        evidence.check(path, item['sha256'])
        n, p = item['trips'], item['points']
        if not 0 < n <= p or ti + n > trips or pi + p > points:
            raise ValueError('Feature shard exceeds registered split')
        with np.load(path, allow_pickle=False) as shard:
            ids, offsets = shard['traj_ids'], shard['offsets']
            if (set(shard.files) != set(VAL_FIELDS) | {'traj_ids', 'offsets'}
                    or not np.array_equal(ids, canonical_ids[ti:ti + n])
                    or offsets.dtype.kind not in 'iu' or offsets.shape != (n + 1,)
                    or offsets[0] != 0 or offsets[-1] != p or np.any(np.diff(offsets) <= 0)):
                raise ValueError('Point support or canonical trip order changed')
            reset = shard['reset']
            if reset.dtype != np.bool_ or reset.shape != (p,) or not np.all(reset[offsets[:-1]]):
                raise ValueError('A trip is missing its first reset')
            resets += int(reset.sum())
            for name in fields:
                value = shard[name]
                suffix = {'hidden': (width,), 'target_local_m': (2,), 'pred_basis': (2, 2),
                          'baseline_offset_m': (2,), 'center_lonlat': (2,), 'reference_lonlat': (2,)}
                if value.shape != (p,) + suffix.get(name, ()) or not np.isfinite(value).all():
                    raise ValueError('Invalid feature support: ' + name)
                if name.endswith('_road_id') and (value.dtype.kind not in 'iu'
                        or np.any(value < 0) or np.any(value >= num_roads)):
                    raise ValueError('Invalid dense road ID')
                if name == 'gap_ratio' and np.any(value <= 0):
                    raise ValueError('Invalid native gap ratio')
                if name not in all_values:
                    all_values[name] = np.empty((points,) + value.shape[1:], dtype=value.dtype)
                if value.dtype != all_values[name].dtype:
                    raise ValueError('Mixed feature shard precision')
                all_values[name][pi:pi + p] = value
            all_offsets[ti + 1:ti + n + 1] = offsets[1:] + pi
        ti += n
        pi += p
    if (ti, pi, resets) != (trips, points, meta['resets']) or sorted((folder / split).glob('*.npz')) != expected_files:
        raise ValueError('Missing or extra frozen feature rows')
    return all_values, all_offsets


def authenticated_cache(folder, city, digest):
    folder = owned(folder)
    evidence = Evidence()
    evidence.check(folder / 'run.json', digest)
    record = json.loads((folder / 'run.json').read_text())
    if (record.get('kind') != 'stage3_e_detail_pilot10_frozen_features'
            or record.get('status') != 'completed' or record.get('phase') != 'completed'
            or record.get('city') != city or record.get('variant') != 'E3-c'
            or record.get('seed') != 42 or record.get('data_fraction') != .1
            or record.get('population_policy') != POLICY or record.get('test_dispatch_allowed') is not False
            or record.get('trainable_steps') != 0 or set(record.get('splits', {})) != set(SPLITS)):
        raise ValueError('Own completed two-split E-detail feature cache required')
    entry = ROOT / 'src/htp_reproduction/stage3_e_detail_pilot10_features.py'
    verify_code(record, evidence, paths=sorted(set(code_paths(entry)) | {'third_party/htp/stage3_traj_generation.py'}))
    provenance = record['model_provenance']
    if (provenance['city'] != city or provenance['variant'] != 'E3-c'
            or provenance['epochs_verified'] != 100 or not provenance['final_state_equals_epoch100']):
        raise ValueError('Own frozen E3-c terminal checkpoint required')
    population_path = owned(provenance['population_manifest'])
    evidence.check(population_path / 'run.json', provenance['population_manifest_sha256'])
    population, arrays, population_hashes = load_manifest(population_path, city)
    for path, sha in population_hashes.items():
        evidence.check(path, sha)
    counts = {split: len(arrays[split]['traj_ids']) for split in SPLITS}
    if counts != provenance['counts'] or counts != record['selected_counts']:
        raise ValueError('Frozen feature and pilot counts differ')
    width = record['decoder_hidden_dimensions']
    roads_path = (Path(population['source_data']) / 'rn/edge_info.csv').resolve()
    evidence.check(roads_path, record['source_sha256'][str(roads_path)])
    roads = pd.read_csv(roads_path)
    model_path = owned(provenance['training_run']) / 'model.pt'
    evidence.check(model_path, provenance['checkpoint_sha256'])
    frozen = torch.load(model_path, map_location='cpu', weights_only=True)
    trunk = {name: frozen['dxy_head.0.' + name] for name in ('weight', 'bias')}
    trunk_width = trunk['weight'].shape[0]
    if (trunk['weight'].shape != (4 * width, width) or trunk['bias'].shape != (trunk_width,)
            or any(t.dtype != torch.float32 or not bool(torch.isfinite(t).all()) for t in trunk.values())):
        raise ValueError('Frozen original dxy trunk or decoder width changed')
    data = {split: read_split(folder, record['splits'][split], split, arrays[split]['traj_ids'],
                             width, len(roads), evidence) for split in SPLITS}
    return data, trunk, roads, record, evidence


def collect_trips(arrays, offsets, trip_indices, fields):
    rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in trip_indices])
    return tuple(torch.from_numpy(arrays[name][rows]) for name in fields)
