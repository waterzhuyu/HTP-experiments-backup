import numpy as np
import pytest

from htp_reproduction.stage2_destination import (
    DestinationMetrics,DestinationTargets,destination_target,haversine_metres,road_midpoints,top5_road_ids,
)
from htp_reproduction.stage2_matching import LocalFrame


def test_static_midpoint_uses_arclength_and_handles_duplicate_vertices():
    frame=LocalFrame(0.,0.)
    lines=[frame.inverse([[0,0],[0,0],[10,0],[100,0]]),frame.inverse([[0,0],[100,0],[100,300]])]
    np.testing.assert_allclose(frame.project(road_midpoints(lines,frame)),[[50,0],[100,100]],atol=1e-10)
    with pytest.raises(ValueError):road_midpoints([[[0.,0.],[0.,0.]]],frame)


def test_target_uses_last_observed_road_and_raw_point_not_route_tail():
    road,point=destination_target([[10.,20.],[10.1,20.2]],[3,7],8)
    assert road==7
    np.testing.assert_array_equal(point,[10.1,20.2])
    for roads in [[3],[3,8],[3.,7.]]:
        with pytest.raises(ValueError):destination_target([[10.,20.],[10.1,20.2]],roads,8)


def test_haversine_metres_and_stable_road_ties():
    np.testing.assert_allclose(haversine_metres([[0.,0.],[179.,0.]],[ [1.,0.],[-179.,0.]]),[111195.0802335,222390.160467],rtol=1e-10)
    assert top5_road_ids(np.zeros((1,6)),6).tolist()==[[0,1,2,3,4]]
    with pytest.raises(ValueError):top5_road_ids(np.array([[0.,0.,0.,0.,0.,np.nan]]),6)


def targets():
    reps=np.column_stack((np.arange(6.)*.001,np.zeros(6)))
    return DestinationTargets('test',np.array([2,5,9]),np.array([0,1,5]),reps[[0,1,5]]),reps


def test_metrics_join_all_rows_and_keep_failed_prefix_in_primary_denominator():
    y,reps=targets();metric=DestinationMetrics(y,reps)
    metric.update([9,2],[[4,5,3,2,1],[0,1,2,3,4]],matched_input=np.array([False,True]))
    with pytest.raises(ValueError,match='Incomplete'):metric.finalize()
    metric.update([5],[[0,2,3,4,5]],matched_input=np.array([True]))
    r=metric.finalize()
    assert r['all_trips']['samples']==3 and r['all_trips']['acc_at_1']==pytest.approx(1/3)
    assert r['all_trips']['acc_at_5']==pytest.approx(2/3)
    assert r['failed_prefix_diagnostic']['samples']==1
    assert r['all_trips']['mean_distance_error_m']==pytest.approx(2*111.19508023/3)
    assert r['reference_true_road_midpoint_error_m']==0


@pytest.mark.parametrize('defect',['duplicate_id','outside_split','outside_road','duplicate_top5','missing_rank'])
def test_metrics_reject_silent_drops_and_invalid_rankings(defect):
    y,reps=targets();metric=DestinationMetrics(y,reps);ids=[2];top=[[0,1,2,3,4]];matched=np.array([True])
    if defect=='duplicate_id':ids=[2,2];top*=2;matched=np.array([True,True])
    elif defect=='outside_split':ids=[8]
    elif defect=='outside_road':top=[[0,1,2,3,6]]
    elif defect=='duplicate_top5':top=[[0,1,2,3,3]]
    else:top=[[0,1,2,3]]
    with pytest.raises(ValueError):metric.update(ids,top,matched_input=matched)
    assert not metric.seen.any()


def test_repeated_prediction_across_batches_is_rejected():
    y,reps=targets();metric=DestinationMetrics(y,reps)
    metric.update([2],[[0,1,2,3,4]],matched_input=np.array([True]))
    with pytest.raises(ValueError):metric.update([2],[[0,1,2,3,4]],matched_input=np.array([True]))


def test_loader_refuses_incomplete_or_wrong_kind_before_loading_private_sources(tmp_path):
    import json
    from htp_reproduction.stage2_destination_labels import load_destination_targets
    for record in [dict(kind='stage2_full_destination_labels',status='running',seed=42),
                   dict(kind='full_native_features',status='completed',seed=42)]:
        (tmp_path/'run.json').write_text(json.dumps(record))
        with pytest.raises(ValueError,match='Completed full'):
            load_destination_targets(tmp_path,'test',corpus_path='/nonexistent')
