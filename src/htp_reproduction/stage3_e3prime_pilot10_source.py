"""Read completed immutable E3′ priors and labels without re-fitting."""
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage3_e3prime_pilot10_prior import BINS, CLASS_COLUMNS, CONTROL_FIELDS, Moments, PROBE_TARGETS
from .stage3_e5_pilot10_training import code_paths, verify_code


def verify_fitted_moments(table, road_types, intervals):
    moments = Moments(road_types)
    for key in ('count', 'seconds', 'metres'):
        values = table[key]
        if values.shape != moments.count.shape or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Unexpected or nonfinite prior moments: ' + key)
        if key == 'count' and values.dtype != np.int64:
            raise ValueError('Road/time usage must have exact integer counts')
        setattr(moments, key, values)
    if (int(moments.count.sum()) != intervals
            or np.any((moments.count == 0) != (moments.seconds == 0))
            or np.any(moments.metres > 60. * moments.seconds + 1e-6)):
        raise ValueError('Moment populations or physical bounds differ')
    expected = moments.fitted()
    if set(table) != set(expected) or any(not np.array_equal(expected[k], table[k]) for k in expected):
        raise ValueError('Road/time table differs from its frozen TRAIN moments')
    return dict(roads=len(table['typical_mps']), fitted_intervals=intervals,
                modes_per_road=BINS, sparsely_observed_road_bins=int(np.count_nonzero(table['count'] < 20)),
                used_road_bins=int(np.count_nonzero(table['count'])))


def load_prior(path, *, city, sha256, manifest):
    """Authenticate producer/source, moment reconstruction, file bytes and requested trip IDs."""
    root, manifest = owned(path), owned(manifest)
    ev = Evidence()
    r = ev.record(root / 'run.json')
    if (ev.hashes[str(root / 'run.json')] != sha256 or r.get('city') != city
            or r.get('kind') != 'stage3_e3prime_pilot10_speed_prior' or r.get('status') != 'completed'
            or r.get('phase') != 'completed' or r.get('test_dispatch_allowed') is not False
            or r.get('policy') != POLICY or r.get('data_fraction') != .1 or r.get('seed') != 42
            or r.get('population_manifest') != str(manifest) or set(r.get('coverage', {})) != set(SPLITS)):
        raise ValueError('Exact completed E3′ TRAIN-only prior required')
    files = r['output_sha256']
    if set(files) != {'train_prior.npz', *(s + '_labels.npz' for s in SPLITS)}:
        raise ValueError('Invalid E3′ file inventory')
    permit = r['source_sha256']
    entry = ROOT / 'src/htp_reproduction/stage3_e3prime_pilot10_prior.py'
    verify_code(r, ev, paths=sorted(set(code_paths(entry)) | {'third_party/htp/stage4_evaluation.py'}))
    ev.check(manifest / 'run.json', permit[str(manifest / 'run.json')])
    road_path = (Path(r['source_data']) / 'rn/edge_info.csv').resolve()
    ev.check(road_path, permit[str(road_path)])
    kind = CLASS_COLUMNS[city]
    road_types = pd.read_csv(road_path, usecols=[kind])[kind].fillna('unknown').astype(str).to_numpy(dtype=str)
    ev.check(root / 'train_prior.npz', files['train_prior.npz'])
    if r['fit_sha256'] != files['train_prior.npz'] or r['road_count'] != len(road_types):
        raise ValueError('Frozen TRAIN table SHA or static roads differ')
    with np.load(root / 'train_prior.npz', allow_pickle=False) as data:
        table = {key: data[key] for key in data.files}
    audit = verify_fitted_moments(table, road_types, r['train_intervals_used'])
    labels = {}
    for split in SPLITS:
        ids_path = manifest / (split + '_traj_ids.npy')
        ev.check(ids_path, permit[str(ids_path.resolve())])
        ids = np.load(ids_path, allow_pickle=False)
        label_file = split + '_labels.npz'
        ev.check(root / label_file, files[label_file])
        with np.load(root / label_file, allow_pickle=False) as payload:
            y, controls = payload['labels'], payload['prior_controls']
            if (not np.array_equal(payload['traj_ids'], ids) or tuple(payload['label_columns']) != PROBE_TARGETS
                    or tuple(payload['control_columns']) != CONTROL_FIELDS or y.shape != (len(ids), 3)
                    or controls.shape != (len(ids), 3) or not np.isfinite(y[:, 2]).all() or np.any(y[:, 2] < 0)
                    or r['coverage'][split]['trips'] != len(ids)):
                raise ValueError('Labels differ from the exact city split contract')
            supported = y[:, 2] > 0
            if (not np.isfinite(y[supported]).all() or not np.isfinite(controls[supported]).all()
                    or np.any(y[supported, :2] < 0) or np.any(y[supported, 1] > 1)
                    or not np.isnan(y[~supported, :2]).all() or not np.isnan(controls[~supported]).all()
                    or int((~supported).sum()) != r['coverage'][split]['trips_without_positive_duration']):
                raise ValueError('Positive-duration label masks or values differ')
        labels[split] = dict(traj_ids=ids, labels=y, controls=controls, supported=supported)
    if r['train_trips'] != len(labels['train']['traj_ids']):
        raise ValueError('Table did not fit exactly the selected TRAIN count')
    ev.recheck()
    return table, labels, audit, ev.hashes
