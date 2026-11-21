from copy import deepcopy

import numpy as np
import pytest
import torch

from htp_reproduction.stage3_e5 import E5Rule, collate_e5_native
from htp_reproduction.stage3_e5_io import encode_e5_native_batch
from htp_reproduction.stage3_e5_pilot10_reconstruction import (
    decode_native, point_errors, error_summary, local_sl, matched_sl_errors)
from test_stage2_native_data import fixture
from test_stage2_rqvae import model
from htp_reproduction.stage3_e5_evaluation_source import require_subset


def test_consumed_source_must_exist_and_match_certified_inventory():
    require_subset({'final': 'abc'}, {'final': 'abc', 'historical': 'def'})
    with pytest.raises(ValueError, match='certified producer'):
        require_subset({'final': 'changed'}, {'final': 'abc'})
    with pytest.raises(ValueError, match='certified producer'):
        require_subset({'unattested': 'abc'}, {'final': 'abc'})


def test_consumed_symlink_uses_resolved_separately_verified_input(tmp_path):
    real = tmp_path/'edge_info.csv'; real.write_text('verified separately')
    alias = tmp_path/'road.csv'; alias.symlink_to(real)
    require_subset({str(real): 'abc'}, {}, separately_verified=[alias])
    with pytest.raises(ValueError, match='certified producer'):
        require_subset({str(real): 'abc', str(tmp_path/'foreign'): 'def'}, {}, separately_verified=[alias])


def test_gps_units_population_weighting_and_alignment():
    a = np.array([[0., 0.], [0., 0.]])
    b = np.array([[0., 0.], [0., .001]])
    e = point_errors(a, b)
    np.testing.assert_allclose(e, [0., 111.19492664455875], atol=1e-9)
    r = error_summary([e, np.array([0.])])
    assert r['mean_m'] == pytest.approx(e[1]/3)
    assert r['equal_trip_mean_m'] == pytest.approx(e[1]/4)
    with pytest.raises(ValueError, match='alignment'): point_errors(a, b[:1])
    with pytest.raises(ValueError, match='Nonfinite'): point_errors(a, b*np.nan)


def test_directed_road_sl_units_sign_duplicate_vertices_and_endpoint_clamping():
    geo = np.array([[0.,0.],[0.,0.],[.01,0.]])
    pts = np.array([[.001,.001],[.002,-.001],[.02,.001]])
    got = local_sl(pts, geo, np.array([0.,0.]))
    np.testing.assert_allclose(got, np.array([[1,1],[2,-1],[10,1]])*111.19492664455875, atol=1e-8)
    reverse = local_sl(pts[:1], geo[::-1], np.array([0.,0.]))
    assert reverse[0,1] == pytest.approx(-got[0,1])
    with pytest.raises(ValueError): local_sl(pts, np.zeros((2,2)), np.zeros(2))


def test_local_metric_requires_reference_road_and_preserves_native_order():
    a = np.array([[.001,0.],[0.,.001]])
    b = a+np.array([.0001,.0002])
    roads = [np.array([[0.,0.],[.01,0.]]),np.array([[0.,0.],[0.,.01]])]
    e = matched_sl_errors(a,b,[0,1],[0,1],roads)
    np.testing.assert_allclose(e, np.array([[.1,.2],[.2,-.1]])*111.19492664455875, atol=1e-8)
    with pytest.raises(ValueError): matched_sl_errors(a,b,[0,1],[0,2],roads)


def test_real_native_decoder_matches_training_forward_without_target_leakage(model):
    model.requires_grad_(False)
    rows,mbr,z,geo,geo_n = fixture()
    row = rows[:1]
    rule = E5Rule(min_block_seconds=0)
    batch = collate_e5_native(row,rule=rule,mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    with torch.no_grad():
        expected = model(**batch['model_inputs'])
    exported = encode_e5_native_batch(model,row,rule=rule,mbr=mbr,num_roads=3,view='full_native')[0]
    saved = {n:t.clone() for n,t in model.state_dict().items()}
    actual = decode_native(model, exported, geo, geo_n)
    np.testing.assert_allclose(actual['pred_percent'],expected['percent'][expected['point_mask']].numpy(),rtol=0,atol=0)
    np.testing.assert_allclose(actual['pred_dxy'],expected['dxy'][expected['point_mask']].numpy(),rtol=0,atol=0)
    assert len(actual['pred_percent']) == 11
    assert actual['gen_road_seq'].tolist() == [0,2]
    for name,tensor in model.state_dict().items(): torch.testing.assert_close(tensor,saved[name],rtol=0,atol=0)
    broken = deepcopy(exported);broken['selected_points'] += 1
    with pytest.raises(ValueError,match='support'): decode_native(model,broken,geo,geo_n)
    broken = deepcopy(exported);broken['codes'][0][0] = 32
    with pytest.raises(ValueError,match='outside'): decode_native(model,broken,geo,geo_n)
