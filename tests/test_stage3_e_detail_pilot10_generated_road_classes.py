import numpy as np
import pytest

from htp_reproduction.common import sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_generation_decode_run import DECODE_SCHEMA
from htp_reproduction.stage2_inference_core import write_prediction_shard
from htp_reproduction.stage3_e_detail_pilot10_generated_road_classes import (
    class_vectors,
    compare_classes,
    load_arm,
)


def test_class_variance_follows_each_observed_road_and_grid_scale():
    geometry = [np.array([[0., 0.], [1., 0.]]), np.array([[0., 0.], [0., 1.]])]
    reference = [{'gps_traj': [[.5, .1], [.6, .3], [.1, .5]], 'road_traj': [0, 0, 1]}]
    predicted = [{'gps_traj': [[.5, .15], [.5, .15]], 'road_traj': [0, 0]},
                 {'status': 'invalid_generation', 'gps_traj': None, 'road_traj': None}]
    classes = np.array(['primary', 'residential'])
    scale = np.array([20., 10.])
    stats = compare_classes(class_vectors(reference, classes, geometry, scale),
                            class_vectors(predicted, classes, geometry, scale))
    assert stats['primary']['real_mean_m'] == pytest.approx(2.)
    assert stats['primary']['real_variance_m2'] == pytest.approx(1.)
    assert stats['primary']['generated_variance_m2'] == 0.
    assert stats['residential']['real_mean_m'] == pytest.approx(-2.)
    assert stats['residential']['generated_variance_m2'] is None
    assert stats['residential']['wasserstein_m'] is None and stats['residential']['sparse']


def test_variance_keeps_classes_seen_only_in_generated_population():
    output = compare_classes({'primary': np.repeat(1., 30)},
                             {'primary': np.repeat(2., 30), 'trunk': np.array([4.])})
    assert output['primary']['wasserstein_m'] == 1.
    assert not output['primary']['sparse']
    assert output['trunk']['real_points'] == 0
    assert output['trunk']['real_variance_m2'] is None


def test_detail_shard_forbids_changes_to_time_support(tmp_path):
    baseline = dict(traj_id=1, status='decoded', failure_reason=None, stopped_on_eos=True,
        hit_generation_cap=False, generated_tokens=8, gps_traj=[[0., 0.]], road_traj=[1],
        timestamps_s=[0.], duplicate_time_intervals=0, segment_road_agreement=1., decode_seconds=.01)
    shard = tmp_path/'chunk_000000.parquet'
    replacement = dict(baseline, gps_traj=[[.1, .2]])
    write_prediction_shard(shard, [replacement], DECODE_SCHEMA)
    spec = dict(path=str(shard), rows=1, sha256=sha256(shard))
    assert load_arm(tmp_path, [spec], [baseline], Evidence())[0]['gps_traj'] == replacement['gps_traj']
    changed = tmp_path/'changed'
    changed.mkdir()
    invalid = changed/shard.name
    write_prediction_shard(invalid, [dict(replacement, timestamps_s=[1.])], DECODE_SCHEMA)
    spec.update(path=str(invalid), sha256=sha256(invalid))
    with pytest.raises(ValueError, match='changed public support'):
        load_arm(changed, [spec], [baseline], Evidence())
