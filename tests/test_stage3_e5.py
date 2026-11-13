from copy import deepcopy

import numpy as np
import pytest
import torch

from htp_reproduction.stage2_segments import road_blocks, point_block_ids
from htp_reproduction.stage2_codec import blocks_to_segments, serialize_segments
from htp_reproduction.stage2_native_data import collate_native
from htp_reproduction.stage3_e5 import (E5Rule, observed_motion, refine_road_blocks,
    rule_road_blocks, collate_e5_native, e5_segments, serialize_e5, parse_e5)
from test_stage2_native_data import fixture
from test_stage2_rqvae import model


def case():
    t = np.arange(12, dtype=float) * 10
    occ = np.array([0]*10 + [2]*2)
    # Point0 has no speed; boundary at4 (moving->stop), at7 (stop->moving).
    v = np.array([np.nan, 5, 5, 5, 0, 0, 0, 6, 6, 6, 100, 100.])
    return t, occ, v


def test_events_preserve_empty_roads_revisits_incoming_intervals_and_tail():
    t, occ, v = case()
    base = road_blocks([1,2,1], occ, t, variant='E3-c')
    blocks, events = refine_road_blocks(base, t, v, rule=E5Rule())
    assert [(b.occurrence,b.start,b.stop) for b in blocks] == [(0,0,4),(0,4,7),(0,7,10),(1,10,10),(2,10,12)]
    assert [e['index'] for e in events if e['accepted']] == [4,7]
    assert sum(b.count for b in blocks) == 12
    assert sum(b.duration_s for b in blocks) == 110
    assert blocks[1].duration_s == 30
    assert point_block_ids(blocks,12).tolist() == [0]*4+[1]*3+[2]*3+[3]*2


def test_prefix_causality_of_rule_given_same_observed_match_not_future_match():
    t, occ, v = case()
    full, _ = refine_road_blocks(road_blocks([1,2,1],occ,t,variant='E3-c'),t,v,rule=E5Rule())
    for n in range(1,13):
        # This checks rule causality only. Real prefixes must separately rematch.
        route = [1,2,1][:int(occ[n-1])+1]
        partial, _ = refine_road_blocks(road_blocks(route,occ[:n],t[:n],variant='E3-c'),t[:n],v[:n],rule=E5Rule())
        assert [(b.occurrence,b.start) for b in partial if b.count] == [
            (b.occurrence,b.start) for b in full if b.count and b.start < n]


def test_refractory_suppression_is_not_backdated_and_road_changes_override():
    t, occ, v = case()
    b,e = refine_road_blocks(road_blocks([1,2,1],occ,t,variant='E3-c'),t,v,rule=E5Rule(min_block_seconds=60))
    assert [x.start for x in b if x.count] == [0,7,10]
    assert [(x['index'],x['accepted']) for x in e] == [(4,False),(7,True)]


def test_zero_dt_is_unknown_not_stop_and_speed_uses_physical_seconds():
    g = np.array([[0,0],[.0001,0],[.0001,0],[.0002,0]])
    t = [0,10,10,20]
    m = observed_motion(g,t)
    assert m['zero_time_intervals'] == 1
    assert np.isnan(m['incoming_speed_mps'][[0,2]]).all()
    assert m['incoming_speed_mps'][1] == pytest.approx(1.111950802335329)
    b,e=refine_road_blocks(road_blocks([0],[0]*4,t,variant='E3-c'),t,m['incoming_speed_mps'],rule=E5Rule(min_block_seconds=0))
    assert len(b)==1 and not e


@pytest.mark.parametrize('bad',[{'stop_speed_mps':-1},{'speed_jump_mps':0},
    {'min_block_seconds':float('nan')},{'min_closed_points':1},{'min_closed_points':True},
    {'min_block_seconds':False}])
def test_bad_rule_rejected(bad):
    with pytest.raises(ValueError):E5Rule(**bad)


@pytest.mark.parametrize('gps,t',[
    ([[181,0]],[0]),([[0,float('nan')]],[0]),([[0,0],[0,0]],[1,0]),
    ([[0,0]],[0,1]),([],[])])
def test_bad_observations_fail_no_filter(gps,t):
    with pytest.raises(ValueError):observed_motion(gps,t)


def test_exact_baseline_layout_if_rule_never_splits_and_exact_codec():
    t,occ,v=case()
    base=road_blocks([1,2,1],occ,t,variant='E3-c')
    b,_=refine_road_blocks(base,t,v,rule=E5Rule(min_block_seconds=1e9))
    assert b==base
    codes=np.zeros((2,4),dtype=np.int64)
    original=serialize_segments(blocks_to_segments(base,codes,variant='E3-c',num_roads=3),variant='E3-c',num_roads=3)
    assert serialize_e5(e5_segments(b,codes,num_roads=3),num_roads=3)==original


def test_multi_unit_codec_retains_route_once_and_rejects_invalid_strings():
    t,occ,v=case()
    b,_=refine_road_blocks(road_blocks([1,2,1],occ,t,variant='E3-c'),t,v,rule=E5Rule())
    codes=np.array([[i,i+1,i+2,i+3] for i in range(4)])
    segments=e5_segments(b,codes,num_roads=3)
    text=serialize_e5(segments,num_roads=3)
    assert parse_e5(text,num_roads=3,given_route=[1,2,1])==segments
    assert text.count('<seg>')==3 and text.count('<road_1>')==2 and text.count('<dur_')==4
    for bad in [text+'junk',text.replace('<dur_', '<n_',1),text.replace('<a_0>','<a_32>'),
                text.replace('<road_1>','<road_1><road_1>',1),text.replace('<empty>','',1)]:
        with pytest.raises(ValueError):parse_e5(bad,num_roads=3)
    with pytest.raises(ValueError):parse_e5(text,num_roads=3,given_route=[1,1,2])


def test_collation_changes_only_layout_not_features_targets_or_cache():
    rows,mbr,z,geo,geo_n=fixture()
    # Introduce a physical stop after initial movement in second occurrence.
    rows[0]['record']['gps_seq'][6:9]=rows[0]['record']['gps_seq'][5]
    before=deepcopy(rows)
    kwargs=dict(mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    old=collate_native(rows,variant='E3-c',**kwargs)
    new=collate_e5_native(rows,rule=E5Rule(min_block_seconds=0),**kwargs)
    for k in old['model_inputs']:
        if k!='block_ids':torch.testing.assert_close(old['model_inputs'][k],new['model_inputs'][k],rtol=0,atol=0)
    assert not torch.equal(old['model_inputs']['block_ids'],new['model_inputs']['block_ids'])
    for a,b in zip(rows,before,strict=True):
        for k in ['gps_seq','time_seq','percent_dist','dxy']:
            np.testing.assert_array_equal(a['record'][k],b['record'][k])


def test_actual_backbone_smoke_rule_to_rq_codes_text_and_reconstruction_gradients(model):
    rows,mbr,z,geo,geo_n=fixture()
    rows[0]['record']['gps_seq'][6:9]=rows[0]['record']['gps_seq'][5]
    batch=collate_e5_native(rows,rule=E5Rule(min_block_seconds=0),mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    out=model(**batch['model_inputs'])
    assert out['point_mask'].sum()==16
    assert out['codes'].shape==(sum(b.count>0 for bs in batch['layouts'] for b in bs),4)
    torch.testing.assert_close(out['loss'],out['percent_loss']+out['dxy_loss']+out['quant_loss'])
    out['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.backbone.encoder.conv_in.weight.grad.abs().sum()>0
    for i,blocks in enumerate(batch['layouts']):
        codes=out['codes'][out['layout'].owners==i].detach().numpy()
        segments=e5_segments(blocks,codes,num_roads=3)
        assert parse_e5(serialize_e5(segments,num_roads=3),num_roads=3)==segments
