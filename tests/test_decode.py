import numpy as np
import pandas as pd
from htp_reproduction.decode import reconstruct_official


def test_official_abs_cumsum_clip_and_offsets_without_reference_inputs():
    roads=pd.DataFrame({'geometry':['LINESTRING (104 30, 104.01 30)',
                                   'LINESTRING (104.01 30, 104.03 30)']})
    norm=dict(std_percent_dist=1.,mean_percent_dist=0.,std_dx=1.,mean_dx=0.,std_dy=1.,mean_dy=0.)
    row=dict(traj_id=7,pred_percent=np.array([-.1,.6,.8]),
        pred_dxy=np.array([[1e-5,2e-5],[0.,0.],[0.,0.]]),gen_road_seq=np.array([0,1]),real_road_seq=[])
    a=reconstruct_official([row],norm,roads)[0]
    np.testing.assert_allclose(a['gps_traj'][:,0],[104.00301,104.015,104+.03*.9999999],rtol=0,atol=1e-11)
    np.testing.assert_allclose(a['gps_traj'][:,1],[30.00002,30.,30.],rtol=0,atol=1e-11)
    assert a['road_traj'].tolist()==[0,1,1]
    assert len(a['gps_traj'])==3
    row['real_road_seq']=[999,888,777,666]
    b=reconstruct_official([row],norm,roads)[0]
    np.testing.assert_array_equal(a['gps_traj'],b['gps_traj'])
