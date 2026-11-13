import numpy as np
import pandas as pd
from htp_reproduction.common import load_upstream


def test_official_relative_targets_and_train_stats_after_arrow_read(tmp_path):
    load_upstream()
    from preprocess_stage1 import traj_csv_to_pkl
    frame = pd.DataFrame([dict(traj_id=0, user_id=3, flag=1,
        geometry=[[104.1,30.7],[104.1001,30.7001]], cpath=[1,2], time=[100.,110.],
        path_percent=[.2,.5], dx=[.001,.003], dy=[-.002,.002])])
    p=tmp_path/'nested.parquet'
    frame.to_parquet(p, engine='pyarrow')
    restored=pd.read_parquet(p,engine='pyarrow')
    records, stats=traj_csv_to_pkl('chengdu',restored)
    assert len(records)==1
    np.testing.assert_allclose(records[0]['gps_seq'], frame.iloc[0].geometry)
    np.testing.assert_allclose(records[0]['percent_dist'], [.2,.3])
    np.testing.assert_allclose(records[0]['dxy'], [[.001,-.002],[.003,.002]])
    assert records[0]['gps_seq'].dtype == np.float64
    assert records[0]['dxy'].dtype == np.float64
    assert np.isclose(stats['mean_dx'], .002)
    assert np.isclose(stats['std_dx'], .001)
