import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream
from htp_reproduction.stage2_codec import (RhythmToken, SegmentTokens, blocks_to_segments,
    generated_support, merge_empty_predecessors, parse_segments, serialize_segments)
from htp_reproduction.stage2_decode import decode_interleaved
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
from htp_reproduction.stage2_segments import duration_representative, road_blocks

load_upstream()
from model.rqvae import RQVAE


@pytest.mark.parametrize('variant', ['E3-b','E3-c'])
def test_native_block_to_text_roundtrip_preserves_empty_and_repeated_roads(variant):
    route = [0, 1, 0, 2]
    occ = [0] * 11 + [2] * 3
    blocks = road_blocks(route, occ, np.arange(14) * 15, variant=variant)
    codes = np.tile([31, 63, 127, 255], (sum(b.count > 0 for b in blocks), 1))
    segments = blocks_to_segments(blocks, codes, variant=variant, num_roads=3)
    text = serialize_segments(segments, variant=variant, num_roads=3)
    parsed = parse_segments(text, variant=variant, num_roads=3, given_route=route)
    assert parsed == segments and text.count('<empty>') == 2
    assert len(segments[0].units) == (2 if variant == 'E3-b' else 1)
    assert len(segments) == 4
    if variant == 'E3-b':
        out = generated_support(parsed, variant=variant,num_roads=3,cadence_seconds=15,
                                start_time_s=100, max_points=20)
        assert out['point_lengths'].tolist() == [8, 3, 3]
        np.testing.assert_array_equal(out['timestamps_s'], 100 + np.arange(14) * 15)


def text_c():
    return '<traj><seg><road_0><a_1><b_2><c_3><d_4><dur_5><end>'


@pytest.mark.parametrize('change', [lambda s:' '+s, lambda s:s+'x', lambda s:s.replace('<dur_5>',''),
    lambda s:s.replace('<road_0>','<road_00>'), lambda s:s.replace('<road_0>','<road_3>'),
    lambda s:s.replace('<a_1>','<a_32>'), lambda s:s.replace('<dur_5>','<dur_16>'),
    lambda s:s.replace('<dur_5>','<n_5>'), lambda s:s.replace('<seg>',''),
    lambda s:s.replace('<a_1><b_2><c_3><d_4><dur_5>','<empty>'),
    lambda s:s.replace('<end>','<a_1><b_2><c_3><d_4><dur_5><end>')])
def test_invalid_or_empty_generated_sequence_is_not_silently_repaired(change):
    with pytest.raises(ValueError): parse_segments(change(text_c()),variant='E3-c',num_roads=3)


def test_given_route_is_exact_and_optional_road_packets_preserve_all_ids():
    packet = (SegmentTokens((0, 2, 0), (RhythmToken((1,2,3,4),5),)),)
    text = serialize_segments(packet,variant='E3-c',num_roads=3)
    assert parse_segments(text,variant='E3-c',num_roads=3,given_route=[0,2,0]) == packet
    with pytest.raises(ValueError): parse_segments(text,variant='E3-c',num_roads=3,given_route=[0,2])


def test_d4_empty_predecessor_packets_keep_route_codes_lengths_and_generated_support():
    u=RhythmToken((1,2,3,4),5)
    segments=(SegmentTokens((0,),()),SegmentTokens((1,),()),SegmentTokens((2,),(u,)),
        SegmentTokens((0,),()),SegmentTokens((1,),(u,)),SegmentTokens((2,),()))
    packed=merge_empty_predecessors(segments)
    assert [x.roads for x in packed]==[(0,1,2),(0,1),(2,)]
    assert [x.units for x in packed]==[(u,),(u,),()]
    a=generated_support(segments,variant='E3-c',num_roads=3,cadence_seconds=15,start_time_s=0,max_points=100)
    b=generated_support(packed,variant='E3-c',num_roads=3,cadence_seconds=15,start_time_s=0,max_points=100)
    for key in ['roads','codes','point_lengths','timestamps_s']:
        np.testing.assert_array_equal(a[key],b[key])
    text=serialize_segments(packed,variant='E3-c',num_roads=3)
    assert parse_segments(text,variant='E3-c',num_roads=3)==packed


def test_generated_seconds_only_determine_counts_and_time_endpoints():
    segments = (SegmentTokens((0,),()), SegmentTokens((1,), (RhythmToken((1,2,3,4),0),)),
        SegmentTokens((2,), (RhythmToken((1,2,3,4),5),)),
        SegmentTokens((0,), (RhythmToken((1,2,3,4),0),)))
    out = generated_support(segments,variant='E3-c',num_roads=3,cadence_seconds=15,
                            start_time_s=100,max_points=100)
    assert out['point_lengths'][0] == out['point_lengths'][-1] == 1
    assert out['timestamps_s'][0] == 100
    assert out['timestamps_s'][-1] == pytest.approx(100 + duration_representative(5))
    assert out['duplicate_time_intervals'] == 1
    assert out['reference_inputs'] == 'none'
    with pytest.raises(ValueError): generated_support(segments,variant='E3-c',num_roads=3,
        cadence_seconds=15,start_time_s=100,max_points=1)


def test_first_positive_duration_keeps_both_start_and_end_even_below_half_cadence():
    parsed = parse_segments(text_c().replace('<dur_5>','<dur_1>'),variant='E3-c',num_roads=3)
    out = generated_support(parsed,variant='E3-c',num_roads=3,cadence_seconds=1000,
                            start_time_s=30,max_points=10)
    assert out['point_lengths'].tolist() == [2]
    np.testing.assert_allclose(out['timestamps_s'], [30,30+duration_representative(1)])


@pytest.fixture
def decoder():
    cfg = yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text())
    cfg['dropout'] = 0.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Stage2BlockRQVAE(RQVAE(cfg,torch.randn(3,128))).eval()
    roads = pd.DataFrame({'geometry':['LINESTRING (104 30.6, 104.01 30.6)',
        'LINESTRING (104.01 30.6, 104.02 30.6)', 'LINESTRING (104.02 30.6, 104.03 30.6)']})
    norm = dict(std_percent_dist=.01,mean_percent_dist=.01,std_dx=.0001,mean_dx=0.,std_dy=.0001,mean_dy=0.)
    return model,roads,cfg['mbr'],norm


@pytest.mark.parametrize('variant,length_token', [('E3-b','<n_3>'),('E3-c','<dur_5>')])
def test_emitted_tokens_to_finite_gps_without_reference_inputs(decoder,variant,length_token):
    model, roads, mbr, norm = decoder
    text = text_c().replace('<dur_5>',length_token)
    records = [dict(traj_id=9,text=text,start_time_s=100,given_route=[0]),
        dict(traj_id=2,text=text.replace('<road_0>','<road_2>'),start_time_s=200)]
    output = decode_interleaved(records,model,roads,mbr,norm,variant=variant,cadence_seconds=10,max_points=100)
    assert [r['traj_id'] for r in output] == [9,2]
    for row in output:
        assert np.isfinite(row['gps_traj']).all()
        assert len(row['gps_traj']) == len(row['timestamps_s']) == len(row['road_traj'])
        assert 0 <= row['segment_road_agreement'] <= 1
    records[0]['true_count'] = 198
    with pytest.raises(ValueError,match='Records accept only'):
        decode_interleaved(records,model,roads,mbr,norm,variant=variant,cadence_seconds=10,max_points=100)


def test_duplicate_ids_and_invalid_train_normalization_rejected(decoder):
    model, roads, mbr, norm = decoder
    row = dict(traj_id=9,text=text_c(),start_time_s=100)
    with pytest.raises(ValueError,match='Duplicate'):
        decode_interleaved([row,row],model,roads,mbr,norm,variant='E3-c',cadence_seconds=10,max_points=100)
    norm['std_dx'] = 0
    with pytest.raises(ValueError,match='TRAIN normalization'):
        decode_interleaved([row],model,roads,mbr,norm,variant='E3-c',cadence_seconds=10,max_points=100)
