from datetime import datetime, timezone

import numpy as np
import pytest

from htp_reproduction.stage3_e3prime_pilot10_prior import Moments, observations, time_bins, trip_intervals, trip_labels


def ts(iso):
    return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp()


def test_half_hour_bins_observe_local_weekend_and_dst():
    values = [ts('2020-01-03T15:59:59'), ts('2020-01-03T16:00:00')]
    np.testing.assert_array_equal(time_bins(values, 'chengdu'), [47, 48])
    values = [ts('2020-03-29T00:30:00'), ts('2020-03-29T01:30:00')]
    np.testing.assert_array_equal(time_bins(values, 'porto'), [49, 53])
    assert time_bins([], 'porto').shape == (0,)


def test_weighting_and_hierarchical_fallback():
    m = Moments(['same', 'same', 'unknown'])
    assert m.update(np.array([0, 1, 0, 0]), np.array([2, 2, 2, 2]),
                    np.array([2., 1., 0., 1.]), np.array([10., 20., 3., 61.])) == 2
    table = m.fitted()
    mu = (2 * 10. + 20.) / 3.
    assert table['city_global_mean_mps'] == mu
    assert table['typical_mps'][0, 2] == pytest.approx(mu + (10. - mu) / 21.)
    assert table['typical_mps'][0, 3] == pytest.approx(mu)
    assert table['typical_mps'][2, 2] == pytest.approx(mu)
    assert table['count'].sum() == 2


def test_native_occurrence_preserves_revisits_and_zero_intervals():
    start = ts('2020-01-01T12:00:00')
    record = dict(path=[0, 1, 0], traj_id=9, time_seq=[start, start, start + 10, start + 30],
                  gps_seq=[[104., 30.6], [104.001, 30.6], [104.002, 30.6], [104.003, 30.6]])
    row = next(observations([dict(record=record, occurrence=[0, 0, 1, 2])]))
    roads, _, seconds, speeds = trip_intervals(row, 2)
    np.testing.assert_array_equal(roads, [0, 0, 1, 0])
    np.testing.assert_array_equal(seconds, [0, 10, 20])
    assert speeds[0] == 0
    assert speeds[1] == pytest.approx(2 * speeds[2])
    controls, labels = trip_labels(seconds, speeds, np.array([1., 50., 20., 20.]))
    assert controls[0] == pytest.approx(20. / 15.)
    assert labels[1] == pytest.approx(1.)
    assert labels[2] == 30.
    controls, labels = trip_labels(np.array([0.]), np.array([0.]), np.array([1., 1.]))
    assert np.isnan(controls).all() and np.isnan(labels[:2]).all() and labels[-1] == 0


def test_execute_freezes_train_table_before_any_val_lookup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from htp_reproduction.common import sha256
    from htp_reproduction.h1_sources import Evidence
    from htp_reproduction import stage3_e3prime_pilot10_prior as prior

    data = tmp_path / 'data'
    roads = data / 'rn/edge_info.csv'
    roads.parent.mkdir(parents=True)
    roads.write_text('road_type\nprimary\n')
    out = tmp_path / 'out'
    out.mkdir()
    when = ts('2020-01-01T00:00:00')
    opened = []

    class Dataset:
        def __init__(self, city, manifest, split):
            opened.append(split)
            if split == 'validation':
                assert (out / 'train_prior.npz').is_file()
            self.trip_id = 1 if split == 'train' else 9
            self.source = dict(evidence=Evidence(), data=data,
                               prepared=dict(source_sha256={'rn/edge_info.csv': sha256(roads)}))

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return dict(occurrence=[0, 0], record=dict(traj_id=self.trip_id, path=[0],
                        gps_seq=[[104., 30.6], [104.001, 30.6]], time_seq=[when, when + 10]))

    monkeypatch.setattr(prior, 'PilotNativeDataset', Dataset)
    completion = {}
    prior.execute(SimpleNamespace(city='chengdu', manifest=tmp_path), out, completion)
    assert opened == ['train', 'validation']
    assert completion['train_trips'] == completion['train_intervals_used'] == 1
    assert completion['coverage']['validation']['trips'] == 1
    assert completion['output_sha256'] == {name: sha256(out / name) for name in
        ('train_prior.npz', 'train_labels.npz', 'validation_labels.npz')}
    with np.load(out / 'validation_labels.npz', allow_pickle=False) as contents:
        np.testing.assert_array_equal(contents['traj_ids'], [9])
