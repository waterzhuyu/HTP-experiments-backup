from copy import deepcopy

import numpy as np
import pytest

from htp_reproduction.stage2_destination import DestinationTargets
from htp_reproduction.stage2_destination_evaluate import evaluate_rows


def fixture():
    representatives=np.column_stack((np.arange(6.)*.001,np.zeros(6)))
    targets=DestinationTargets('test',np.array([2,5,9]),np.array([0,1,5]),representatives[[0,1,5]])
    rows=[dict(traj_id=2,top_road_ids=[0,1,2,3,4],match_status='matched',unconstrained_top1_is_road=True),
        dict(traj_id=5,top_road_ids=[0,2,3,4,5],match_status='matched',unconstrained_top1_is_road=True),
        dict(traj_id=9,top_road_ids=[5,4,3,2,1],match_status='unmatched_no_candidate',unconstrained_top1_is_road=False)]
    for r in rows:r.update(conditional_road_log_probs=[-2.,-3.,-4.,-5.,-6.],road_probability_mass=.8)
    return rows,targets,representatives


def test_all_label_metrics_include_failure_and_separate_unconstrained_output():
    rows,targets,reps=fixture();r=evaluate_rows([rows[:2],rows[2:]],targets,reps)
    assert r['all_trips']['samples']==3 and r['all_trips']['acc_at_1']==pytest.approx(2/3)
    assert r['all_trips']['acc_at_5']==pytest.approx(2/3)
    assert r['all_trips']['mean_distance_error_m']==pytest.approx(111.19508023/3)
    assert r['failed_prefix_diagnostic']['samples']==1 and r['failed_prefix_diagnostic']['acc_at_1']==1
    assert r['unconstrained_top1_road_rate']==pytest.approx(2/3) and r['unconstrained_top1_acc']==pytest.approx(1/3)
    assert r['mean_road_probability_mass']==pytest.approx(.8)


@pytest.mark.parametrize('defect',['missing','duplicate','nonfinite','bad_probability','unknown_match'])
def test_scoring_rejects_hidden_drops_and_corrupt_diagnostics(defect):
    rows,targets,reps=fixture()
    if defect=='missing':rows.pop()
    elif defect=='duplicate':rows.append(deepcopy(rows[0]))
    elif defect=='nonfinite':rows[0]['conditional_road_log_probs'][0]=float('nan')
    elif defect=='bad_probability':rows[0]['road_probability_mass']=1.1
    else:rows[0]['match_status']='unverified'
    with pytest.raises(ValueError):evaluate_rows([rows],targets,reps)
