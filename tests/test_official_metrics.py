import numpy as np
import pandas as pd
from htp_reproduction.official_metrics import score_population, paper_gate, PAPER, official, physical_distributions


def test_identity_population_has_zero_divergence_and_pr_wasserstein():
    roads=pd.DataFrame({'geometry':['LINESTRING (104.1 30.7, 104.11 30.7)']*150})
    gps=[np.array([[104.1001,30.7001],[104.1002,30.7001],[104.1003,30.7001]]),
         np.array([[104.1004,30.7002],[104.1006,30.7002],[104.1007,30.7002]])]
    assigned=[np.array([0,0,1]),np.array([1,1,1])]
    result=score_population(gps,assigned,gps,assigned,roads,'chengdu')
    for key in ['T_Dist','S_Dist','Radius','PR_Dist']:assert abs(result['htp8'][key])<1e-12
    for key in ['G_Den','G_Pat','R_Den','R_Pat']:assert abs(result['htp8'][key]-1)<1e-12
    assert result['additional']['pr_wasserstein_m']==0
    assert result['additional']['real_pr_mean_m']>10


def test_vendor_pattern_metric_keeps_nonstandard_recall_formula():
    a=np.zeros(200);b=np.zeros(200)
    a[:100]=np.arange(100,0,-1);b[50:150]=np.arange(100,0,-1)
    assert np.isclose(official.eval_pattern(a,b,100),.4)
    # The paper says RMS radius; released code takes mean radial distance.
    pts=np.array([[104.1,30.7],[104.1,30.7],[104.103,30.7]])
    center=pts.mean(0)
    radii=[official.geodistance(*p,*center) for p in pts]
    assert np.isclose(official.get_geogradius(pts),np.mean(radii))
    assert not np.isclose(np.mean(radii),np.sqrt(np.mean(np.square(radii))))


def test_paper_match_cannot_hide_missing_requested_trajectories():
    assert paper_gate(PAPER['chengdu'],'chengdu',True)['gate_passed']
    assert not paper_gate(PAPER['chengdu'],'chengdu',False)['gate_passed']


def test_generated_time_is_not_warped_to_reference_duration():
    gps=[np.array([[104.1001,30.7001],[104.1011,30.7001],[104.1011,30.7001]])]
    result=physical_distributions(gps,[np.array([0.,20.,40.])],gps,'chengdu')
    assert result['real_mean_longest_stop_seconds']==20
    assert result['generated_mean_longest_stop_seconds']==10
    assert result['speed_js_fixed']>0
    assert result['point_count_js_fixed']==0
    same=physical_distributions(gps,[np.array([0.,10.,20.])],gps,'chengdu')
    assert same['speed_js_fixed']==same['longest_stop_js_fixed']==0
