import numpy as np
import pytest

from htp_reproduction.stage4_pilot10_next_road import build_split, following_road, next_road_accuracy
from htp_reproduction.h1_views import make_gps_view


def test_following_road_is_occurrence_not_first_next_observed_road_or_different_id():
    assert following_road([5, 7, 5, 9], [0, 0, 2, 3], 2) == (5, 7)
    assert following_road([5, 5, 7], [0, 0, 1, 2], 2) == (5, 5)
    assert following_road([5, 7, 9], [0, 1, 1, 1], 2) == (7, -1)
    with pytest.raises(ValueError):
        following_road([0,1], [1,0], 1)


def test_output_fingerprint_matches_independent_prefix_and_retains_no_target():
    gps=np.column_stack((104. + np.arange(5)*.001, np.full(5, 30.6)))
    times=np.arange(5)*10.
    data = [dict(record=dict(traj_id=9, path=[0,1,2], gps_seq=gps, time_seq=times), occurrence=[0,0,0,0,2]),
            dict(record=dict(traj_id=10,path=[0],gps_seq=gps,time_seq=times), occurrence=[0]*5)]
    values, summary = build_split(data, [{1},{2},set()], 'chengdu', 'train')
    np.testing.assert_array_equal(values['road_ids'], [1,-1])
    assert summary['no_later_road'] == 1 and summary['native_transition_in_graph'] == 1
    assert values['selected_input_sha256'][0] == make_gps_view(9, gps, times, view='prefix80').input_sha256.encode()


def test_accuracy_reports_missing_match_and_no_target_without_counting_padding():
    targets=dict(traj_ids=np.array([7,8,9]), selected_input_sha256=np.array([b'a',b'b',b'c']),
                 road_ids=np.array([4,-1,5]))
    preds=np.array([[3,4,-1,-1,-1],[-1,-1,-1,-1,-1],[-1,-1,-1,-1,-1]])
    score=next_road_accuracy(targets, targets['traj_ids'], targets['selected_input_sha256'], preds, 10, [False,False,True])
    assert score['has_next_road'] == dict(trips=2,acc_at_1=0.,acc_at_5=.5)
    assert score['missing_prefix_match']['acc_at_5'] == 0. and score['no_later_road'] == 1
    with pytest.raises(ValueError, match='fingerprints'):
        next_road_accuracy(targets, targets['traj_ids'], [b'x',b'b',b'c'], preds, 10, [False,False,True])
