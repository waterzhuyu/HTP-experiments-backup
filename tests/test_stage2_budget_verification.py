from copy import deepcopy
import json

import numpy as np
import pytest

from htp_reproduction.verify_stage2_token_budget import check_statistics,verify,verify_arrays


def data():
    arrays=dict(traj_ids=np.array([7,9]),native_points=np.array([10,17]),roads=np.array([3,4]),prefix_tokens=np.array([100,130]))
    counts={'E3-a':[2,3],'E3-b':[3,4],'E3-c':[2,2]}
    for v,k in counts.items():
        arrays[v+'_rq_tuples']=np.array(k);arrays[v+'_empty_roads']=np.array([0,0] if v=='E3-a' else [1,2])
        arrays[v+'_target_tokens']=(8*arrays[v+'_rq_tuples']+4 if v=='E3-a' else 3+2*arrays['roads']+arrays[v+'_empty_roads']+5*arrays[v+'_rq_tuples'])
        arrays[v+'_context_tokens']=arrays['prefix_tokens']+arrays[v+'_target_tokens']
    return arrays


@pytest.mark.parametrize('bad',['duplicate','missing_column','context','target','empty','support'])
def test_full_count_checker_rejects_corrupt_or_incomplete_artifact(bad):
    arrays=data();assert verify_arrays(arrays,np.array([7,9]),legacy_unit_tokens=8,legacy_overhead=4)['all_row_equations_passed']
    if bad=='duplicate':arrays['traj_ids'][1]=7
    elif bad=='missing_column':del arrays['E3-a_target_tokens']
    elif bad=='context':arrays['E3-c_context_tokens'][0]+=1
    elif bad=='target':arrays['E3-b_target_tokens'][0]+=1;arrays['E3-b_context_tokens'][0]+=1
    elif bad=='empty':arrays['E3-c_empty_roads'][0]+=1
    else:arrays['native_points'][1]=18;arrays['E3-a_rq_tuples'][1]=2
    with pytest.raises(ValueError):verify_arrays(arrays,np.array([7,9]),legacy_unit_tokens=8,legacy_overhead=4)


def test_statistics_must_match_all_rows_not_only_row_count():
    values=np.array([2,4,6]);report=dict(mean=4.,min=2,max=6,quantiles={'0.5':4.})
    check_statistics(values,report);bad=deepcopy(report);bad['mean']=4.1
    with pytest.raises(ValueError):check_statistics(values,bad)


def test_running_audit_is_not_a_completed_result(tmp_path):
    (tmp_path/'run.json').write_text(json.dumps(dict(kind='stage2_full_train_text_budget_audit',status='running')))
    with pytest.raises(ValueError,match='Completed'):verify(tmp_path)
