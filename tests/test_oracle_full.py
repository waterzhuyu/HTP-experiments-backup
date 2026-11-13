import numpy as np
import pytest
from htp_reproduction.oracle_full import paired_gps_errors


def test_native_alignment_and_point_vs_trip_weighting():
    a=[np.array([[0.,0.],[1.,0.],[2.,0.]]),np.array([[0.,0.]])]
    b=[a[0].copy(),np.array([[1.,0.]])]
    r=paired_gps_errors(a,b)
    degree=111194.92664455874
    assert r['points']==4 and r['samples']==2
    assert r['point_mean_m']==pytest.approx(degree/4)
    assert r['equal_trip_mean_m']==pytest.approx(degree/2)
    assert r['point_rmse_m']==pytest.approx(degree/2)
    assert paired_gps_errors(a,a)['point_rmse_m']==0
    with pytest.raises(ValueError):paired_gps_errors(a,[b[0][:-1],b[1]])
    with pytest.raises(ValueError):paired_gps_errors(a,[b[0],np.array([[np.nan,0.]])])
