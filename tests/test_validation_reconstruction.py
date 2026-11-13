import copy

import numpy as np
import pytest

from htp_reproduction.validation_reconstruction import combine_targets,normalized_targets,VARIANTS


def fixture():
    norm=dict(mean_percent_dist=.1,std_percent_dist=.2,mean_dx=.001,std_dx=.01,mean_dy=.002,std_dy=.02)
    truth={7:dict(percent_dist=np.array([.2,.3]),dxy=np.array([[.01,.02],[.03,.04]]),path=np.array([0,2]))}
    pred=[dict(traj_id=7,pred_percent=np.array([4.,5.]),pred_dxy=np.array([[6.,7.],[8.,9.]]),gen_road_seq=np.array([0,2]))]
    return norm,truth,pred


def test_true_targets_roundtrip_units_and_variants_do_not_mix_trip_alignment():
    norm,truth,pred=fixture();before=copy.deepcopy(pred)
    p,d=normalized_targets(truth[7],norm)
    np.testing.assert_allclose(p*norm['std_percent_dist']+norm['mean_percent_dist'],truth[7]['percent_dist'])
    np.testing.assert_allclose(d*[norm['std_dx'],norm['std_dy']]+[norm['mean_dx'],norm['mean_dy']],truth[7]['dxy'])
    for name,(use_p,use_d) in VARIANTS.items():
        row=combine_targets(pred,truth,norm,name)[0]
        np.testing.assert_array_equal(row['pred_percent'],before[0]['pred_percent'] if use_p else p)
        np.testing.assert_array_equal(row['pred_dxy'],before[0]['pred_dxy'] if use_d else d)
        assert row['real_road_seq']==[]
    np.testing.assert_array_equal(pred[0]['pred_percent'],before[0]['pred_percent'])
    np.testing.assert_array_equal(pred[0]['pred_dxy'],before[0]['pred_dxy'])


@pytest.mark.parametrize('failure',['ids','duplicate','length','route'])
def test_diagnostic_rejects_identity_native_length_and_route_mismatch(failure):
    norm,truth,pred=fixture()
    if failure=='ids':pred[0]['traj_id']=8
    if failure=='duplicate':pred=pred+copy.deepcopy(pred)
    if failure=='length':pred[0]['pred_percent']=np.ones(3)
    if failure=='route':pred[0]['gen_road_seq']=np.array([2,0])
    with pytest.raises(ValueError):combine_targets(pred,truth,norm,'pred_percent_pred_dxy')
