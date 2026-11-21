import numpy as np
import pytest
import shapely

from htp_reproduction.stage2_vector_check import geometry_bank
from htp_reproduction.stage3_e_detail_pilot10_features import continuity, tangent_frame, trip_features
from test_stage2_codec import decoder


def test_directed_frame_ignores_duplicate_vertices_and_preserves_left_sign():
    geometry=[np.array([[0.,0.],[0.,0.],[2.,0.],[2.,1.]])]
    point=np.array([[1.,0.],[2.,.7],[2.,0.]])
    frame=tangent_frame(point,[0,0,0],geometry,np.array([2.,1.]))
    np.testing.assert_allclose(frame[0],np.eye(2))
    np.testing.assert_allclose(frame[1],[[0,1],[-1,0]])
    np.testing.assert_allclose(frame[2],np.eye(2))
    np.testing.assert_allclose(frame@frame.transpose(0,2,1),np.broadcast_to(np.eye(2),(3,2,2)))


def test_duplicate_time_and_repeated_road_occurrence_reset_without_dropping_points():
    gap,reset=continuity([0,0,0,1,1],[0.,20.,20.,30.,35.],10.)
    np.testing.assert_array_equal(reset,[True,False,True,True,False])
    np.testing.assert_allclose(gap,[1,2,1,1,.5])
    with pytest.raises(ValueError,match='regress'):
        continuity([0,0],[10.,9.],10.)


def test_real_decoder_hidden_and_targets_align_to_all_native_points(tmp_path,decoder):
    model,roads,mbr,norm=decoder
    model.eval().requires_grad_(False)
    data=tmp_path/'rn'
    data.mkdir()
    roads.to_csv(data/'edge_info.csv',index=False)
    bank,lengths=geometry_bank(dict(data=tmp_path,cfg={'mbr':mbr}))
    geometry=[np.asarray(shapely.from_wkt(w).coords) for w in roads.geometry]
    n=6
    path=[0,1,2]
    occurrence=np.repeat(np.arange(3),2)
    truth=np.vstack([g[[0,1]] for g in geometry])
    dxy=np.tile([.00001,.00002],(n,1))
    export=dict(traj_id=1,route=path,codes=[[1,2,3,4]]*3,block_counts=[2,2,2],selected_points=n)
    item=dict(record=dict(traj_id=1,path=path,gps_seq=truth+dxy,dxy=dxy,time_seq=np.arange(n)*10),
              occurrence=occurrence)
    scale=np.array([90000.,110000.])
    out=trip_features(model,export,item,bank,lengths,roads,geometry,scale,norm,10.)
    assert out['hidden'].shape==(n,model.backbone.dxy_head[0].in_features)
    np.testing.assert_array_equal(out['reset'],[True,False,True,False,True,False])
    np.testing.assert_allclose(np.linalg.norm(out['target_local_m'],axis=1),np.linalg.norm(dxy*scale,axis=1),rtol=1e-6)
    np.testing.assert_allclose(out['pred_basis']@out['pred_basis'].transpose(0,2,1),
                               np.broadcast_to(np.eye(2),(n,2,2)),atol=1e-6)
