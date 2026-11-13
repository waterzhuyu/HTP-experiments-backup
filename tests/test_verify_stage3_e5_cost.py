from copy import deepcopy
import numpy as np
import pytest
from htp_reproduction.verify_stage3_e5_cost import validate_arrays, VARIANTS


def fixture():
    a=dict(traj_ids=np.array([9,3,7]),observed_points=np.array([10,4,1]),
           distance_m=np.array([120.,50.,0.]),zero_dt=np.array([1,0,0]),
           rq_tuples=np.array([[2,3,4,4,3,2],[1,1,2,1,1,1],[1,1,1,1,1,1]]))
    a['target_tokens']=np.array([11,7,5])[:,None]+5*a['rq_tuples']
    a['accepted_events']=a['rq_tuples'][:,2:]-a['rq_tuples'][:,:1]
    a['candidate_events']=np.array([4,2,0])[:,None]*np.ones((3,4),dtype=int)
    r=dict(variants=VARIANTS,full_train_population=3,full_unique_coverage=3,processed_rows=3,
        zero_dt_intervals=1,zero_distance_trips=1,total_observed_points=15,total_distance_km=.17,summary={})
    for j,v in enumerate(VARIANTS):
        s={}
        for field in ['rq_tuples','target_tokens']:
            x=a[field][:,j]
            s[field]=dict(sum=float(x.sum()),mean=float(x.mean()),min=float(x.min()),max=float(x.max()),
                quantiles={str(q):float(np.quantile(x,q)) for q in [.5,.9,.95,.99]})
        costs=a['target_tokens'];tuples=a['rq_tuples']
        s.update(corpus_tokens_per_km=float(costs[:,j].sum()/.17),
            target_ratio_to_road_only=float(costs[:,j].sum()/costs[:,0].sum()),
            trips_equal_road_only=int(np.count_nonzero(costs[:,j]==costs[:,0])),
            added_blocks=int((tuples[:,j]-tuples[:,0]).sum()))
        r['summary'][v]=s
    return r,a,np.array([3,7,9])


def test_complete_identity_and_all_six_statistics_checked():
    r,a,ids=fixture()
    result=validate_arrays(r,a,ids)
    assert result['complete_unique_train_ids']==3 and result['all_saved_statistics_recomputed']
    assert result['formal_e5_result'] is False
    assert 'not independently replayed' in result['limitations']


@pytest.mark.parametrize('fault',['duplicate','wrong_id','partial','float_count','negative','nan_distance',
    'event_count','candidate_count','overhead','point_limit','zero_dt','mean','rate','extra_array'])
def test_corruption_is_not_accepted_as_complete(fault):
    r,a,ids=fixture()
    if fault=='duplicate':a['traj_ids'][0]=3
    elif fault=='wrong_id':a['traj_ids'][0]=99
    elif fault=='partial':r['processed_rows']=2
    elif fault=='float_count':a['rq_tuples']=a['rq_tuples'].astype(float)
    elif fault=='negative':a['distance_m'][0]=-1
    elif fault=='nan_distance':a['distance_m'][0]=np.nan
    elif fault=='event_count':a['accepted_events'][0,0]+=1
    elif fault=='candidate_count':a['candidate_events'][0,0]=0
    elif fault=='overhead':a['target_tokens'][0,0]+=1
    elif fault=='point_limit':a['observed_points'][0]=1
    elif fault=='zero_dt':a['zero_dt'][2]=1
    elif fault=='mean':r['summary']['road_only']['target_tokens']['mean']+=1
    elif fault=='rate':r['summary']['rule_gap60s']['target_ratio_to_road_only']=9
    else:a['untracked']=np.array([1])
    with pytest.raises(ValueError):validate_arrays(r,a,ids)
