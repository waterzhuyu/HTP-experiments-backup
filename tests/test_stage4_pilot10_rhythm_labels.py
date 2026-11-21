"""Exercise topology, observation limits, and exact prior-to-native label joins."""
import numpy as np
import pytest

from htp_reproduction.stage4_pilot10_rhythm_labels import make_split, protocol
from htp_reproduction.stage4_stop_topology import abnormal_stop_features, exclusion_mask, intersection_endpoints


def test_intersection_detects_three_physical_arms_without_parallel_doubles():
    lines = [
        'LINESTRING (-1 0, 0 0)',  # west -> junction
        'LINESTRING (0 0, 1 0)',   # junction -> east
        'LINESTRING (0 0, 0 1)',   # junction -> north
        'LINESTRING (0 0, 2 0)',   # duplicate east bearing
        'LINESTRING (0 0, 0 -1)',  # geometric overlap, no legal incident arc
    ]
    scale = np.array([100., 100.])
    endpoints, mask, audit = intersection_endpoints(lines, np.array([[0, 1], [0, 2], [0, 3]]), scale)
    assert audit['junction_components'] == 1
    np.testing.assert_array_equal(mask, [[False, True],[True, False],[True, False],[True, False],[False, False]])
    gps = np.array([[-.1,0], [0,-.1], [-.9,0]])
    np.testing.assert_array_equal(exclusion_mask(gps, np.array([0,4,0]), endpoints, mask, scale), [True,False,False])
    _, mask, _ = intersection_endpoints(lines, np.array([[0, 1], [0, 3]]), scale)
    assert not mask.any()
    with pytest.raises(ValueError, match='join'):
        intersection_endpoints(lines, np.array([[1,2]]), scale)


def test_abnormal_stop_requires_strict_duration_and_resets_on_insufficient_support():
    speed = np.zeros(7)
    none = np.zeros(8, dtype=bool)
    occurrence = np.zeros(8, dtype=int)
    assert abnormal_stop_features(np.full(7, 10.), speed, occurrence, none, 10.)['label'] == 1
    assert abnormal_stop_features(np.full(6, 10.), speed[:6], occurrence[:7], none[:7], 10.)['label'] == 0
    near = none.copy()
    near[3] = True
    assert abnormal_stop_features(np.full(7, 10.), speed, occurrence, near, 10.)['longest_s'] == 30.
    padded_gap = np.array([10.,10.,10.,30.,10.,10.,10.])
    result = abnormal_stop_features(padded_gap, speed, occurrence, none, 10.)
    assert result['long_gap_intervals'] == 1 and result['longest_s'] == 30.
    occurrence[4:] = 1
    assert abnormal_stop_features(np.full(7, 10.), speed, occurrence, none, 10.)['label'] == 0
    assert abnormal_stop_features(np.zeros(7),speed,occurrence,none,10.)['label'] == -1


def test_two_label_outputs_keep_canonical_rows_and_exact_support():
    start = 1_600_000_000.
    first = dict(record=dict(path=[0], traj_id=7, time_seq=start+np.arange(8)*10.,
                             gps_seq=np.tile([104.,30.],(8,1))), occurrence=np.zeros(8,dtype=int))
    second = dict(record=dict(path=[0], traj_id=8, time_seq=[start,start+10.],
                              gps_seq=[[104.,30.],[104.001,30.]]), occurrence=[0,0])
    prior = dict(traj_ids=np.array([7,8]), labels=np.array([[.2,.51,70.],[.4,.50,10.]]),
                 supported=np.array([True,True]))
    ends = np.array([[[103.9,30.],[104.1,30.]]])
    near = np.zeros((1,2),dtype=bool)
    scale = np.array([90_000.,110_000.])
    arrays, score = make_split([first,second], prior, ends, near, scale, 'chengdu', 'train')
    np.testing.assert_array_equal(arrays['labels'],[[1,1],[0,0]])
    assert score['outcomes']['congestion']['positive'] == 1
    assert protocol('porto')['abnormal_stop']['maximum_interval_s'] == 30.
    with pytest.raises(ValueError, match='identities'):
        make_split([second,first], prior, ends, near, scale, 'chengdu', 'train')
