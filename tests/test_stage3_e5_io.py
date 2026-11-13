from copy import deepcopy

import numpy as np
import pytest
import torch

from htp_reproduction.stage2_codec import RhythmToken, SegmentTokens, generated_support
from htp_reproduction.stage2_decode import decode_interleaved
from htp_reproduction.stage2_generation_decode import InvalidGeneration
from htp_reproduction.stage2_segments import duration_representative
from htp_reproduction.stage3_e5 import E5Rule, collate_e5_native, parse_e5, serialize_e5
from htp_reproduction.stage3_e5_io import (encode_e5_native_batch, generated_e5_support,
    emitted_e5_support, E5EmittedDecoder)
from test_stage2_codec import decoder
from test_stage2_native_data import fixture
from test_stage2_rqvae import model


def unit(d=5):
    return RhythmToken((1,2,3,4),d)


def row(segments):
    return dict(traj_id=31,answer_text=serialize_e5(segments,num_roads=3),
        given_route=[s.roads[0] for s in segments],stopped_on_eos=True,hit_generation_cap=False)


@pytest.mark.parametrize('duration',range(16))
def test_duration_support_exact_e3c_parity_for_all_original_buckets(duration):
    segments=(SegmentTokens((0,),()),SegmentTokens((1,),(unit(duration),)),
              SegmentTokens((2,),()),SegmentTokens((1,),(unit(0),)))
    a=generated_support(segments,variant='E3-c',num_roads=3,cadence_seconds=15,start_time_s=30,max_points=1000)
    b=generated_e5_support(segments,num_roads=3,cadence_seconds=15,start_time_s=30,max_points=1000)
    for k in ['roads','codes','point_lengths','segment_indices','timestamps_s']:
        np.testing.assert_array_equal(a[k],b[k])
    assert a['duplicate_time_intervals']==b['duplicate_time_intervals']


def test_multiple_units_do_not_duplicate_roads_reset_time_or_drop_zero_duration():
    segments=(SegmentTokens((0,),()),SegmentTokens((1,),(unit(1),unit(0),unit(5))),
              SegmentTokens((1,),(unit(0),)))
    b=generated_e5_support(segments,num_roads=3,cadence_seconds=1000,start_time_s=90,max_points=10)
    assert b['roads'].tolist()==[0,1,1]
    assert b['point_lengths'].tolist()==[2,1,1,1]
    assert b['segment_indices'].tolist()==[1,1,1,2]
    assert b['duplicate_time_intervals']==2
    assert b['timestamps_s'][0]==90
    assert b['timestamps_s'][-1]==pytest.approx(90+duration_representative(1)+duration_representative(5))


@pytest.mark.parametrize('kwargs',[{'max_points':1},{'max_points':True},{'cadence_seconds':0},
    {'cadence_seconds':True},{'start_time_s':float('nan')}])
def test_public_support_contract_and_cap_fail_without_reference_repair(kwargs):
    args=dict(num_roads=3,cadence_seconds=10,start_time_s=0,max_points=100)
    args.update(kwargs)
    with pytest.raises(ValueError):
        generated_e5_support((SegmentTokens((0,),(unit(),unit())),),**args)


@pytest.mark.parametrize('extra',['true_count','true_timestamps','true_endpoint','gps','normalization'])
def test_emitted_row_rejects_all_reference_channels(extra):
    r=row((SegmentTokens((0,),(unit(),unit())),))
    r[extra]=[1,2,3]
    with pytest.raises(ValueError,match='Only emitted'):
        emitted_e5_support(r,num_roads=3,cadence_seconds=10)


def test_cap_grammar_and_route_failures_distinct_from_corrupt_manifest_contract():
    r=row((SegmentTokens((0,),(unit(),unit())),))
    for text in ['<traj><end>',r['answer_text'].replace('<dur_5>','<dur_16>'),
                 r['answer_text'].replace('<road_0>','<road_1>')]:
        with pytest.raises(InvalidGeneration):
            emitted_e5_support(dict(r,answer_text=text),num_roads=3,cadence_seconds=10)
    with pytest.raises(InvalidGeneration,match='cap_without_eos'):
        emitted_e5_support(dict(r,stopped_on_eos=False,hit_generation_cap=True),num_roads=3,cadence_seconds=10)
    with pytest.raises(ValueError,match='termination'):
        emitted_e5_support(dict(r,stopped_on_eos=True,hit_generation_cap=True),num_roads=3,cadence_seconds=10)


def test_real_frozen_native_encoding_matches_collator_codes_and_ignores_decoder_targets(model):
    model.requires_grad_(False)
    rows,mbr,z,geo,geo_n=fixture()
    rows[0]['record']['gps_seq'][6:9]=rows[0]['record']['gps_seq'][5]
    rule=E5Rule(min_block_seconds=0)
    batch=collate_e5_native(rows,rule=rule,mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    books=list(model.backbone.rq_quant.codebooks)
    with torch.no_grad():
        ref=model.encode(batch['model_inputs']['x'],batch['model_inputs']['lengths'],batch['model_inputs']['block_ids'])
    hits=[b.codebook_hit.clone() for b in books]
    # Labels are inaccessible to the encoder by contract, including corrupt ones.
    altered=deepcopy(rows)
    for r in altered:
        r['record']['dxy'][:]=np.nan
        r['record']['percent_dist'][:]=float('inf')
    out=encode_e5_native_batch(model,altered,rule=rule,mbr=mbr,num_roads=3,view='full_native')
    assert [x['traj_id'] for x in out]==[7,4]
    for i,r in enumerate(out):
        np.testing.assert_array_equal(r['codes'],ref['codes'][ref['layout'].owners==i].numpy())
        s=parse_e5(r['input_text'],num_roads=3,given_route=r['route'])
        assert sum(len(x.units) for x in s)==len(r['codes'])
        assert sum(r['block_counts'])==r['selected_points']
    for b,h in zip(books,hits,strict=True):torch.testing.assert_close(b.codebook_hit,h,rtol=0,atol=0)


def test_encoding_rejects_unrematched_views_and_nonfrozen_models(model):
    rows,mbr,*_=fixture()
    for view in ['prefix80','even_points','unknown']:
        with pytest.raises(ValueError,match='independently rematch'):
            encode_e5_native_batch(model,rows,rule=E5Rule(),mbr=mbr,num_roads=3,view=view)
    with pytest.raises(ValueError,match='Frozen eval FP32'):
        encode_e5_native_batch(model,rows,rule=E5Rule(),mbr=mbr,num_roads=3,view='full_native')


def test_real_frozen_decoder_multi_tuple_outputs_finite_gps_without_reference_inputs(decoder):
    model,roads,mbr,norm=decoder;model.requires_grad_(False)
    segments=(SegmentTokens((0,),(unit(5),unit(0),unit(4))),SegmentTokens((1,),()),
              SegmentTokens((2,),(unit(3),)))
    r=row(segments);support=emitted_e5_support(r,num_roads=3,cadence_seconds=10)
    engine=E5EmittedDecoder(model,roads,mbr,norm,city='chengdu')
    hits=[b.codebook_hit.clone() for b in model.backbone.rq_quant.codebooks]
    out=engine.decode(r)
    assert out['traj_id']==31
    assert np.asarray(out['gps_traj']).shape==(support['generated_point_count'],2)
    np.testing.assert_array_equal(out['timestamps_s'],support['timestamps_s'])
    assert out['duplicate_time_intervals']==1
    assert np.isfinite(out['gps_traj']).all()
    for b,h in zip(model.backbone.rq_quant.codebooks,hits,strict=True):torch.testing.assert_close(b.codebook_hit,h,rtol=0,atol=0)


def test_no_refinement_gps_is_exact_old_e3c_decoder_and_autocast_does_not_change_it(decoder):
    model,roads,mbr,norm=decoder;model.requires_grad_(False)
    r=row((SegmentTokens((0,),(unit(5),)),SegmentTokens((1,),()),
           SegmentTokens((2,),(unit(3),))))
    old=decode_interleaved([dict(traj_id=r['traj_id'],text=r['answer_text'],given_route=r['given_route'],start_time_s=0.)],
        model,roads,mbr,norm,variant='E3-c',cadence_seconds=10,max_points=65536)[0]
    engine=E5EmittedDecoder(model,roads,mbr,norm,city='chengdu')
    with torch.autocast('cpu',dtype=torch.bfloat16):
        new=engine.decode(r)
    for k in ['gps_traj','road_traj','timestamps_s']:
        np.testing.assert_array_equal(new[k],old[k])
    assert new['segment_road_agreement']==old['segment_road_agreement']


def test_engineering_errors_propagate_and_nonfinite_model_output_is_scientific_failure(decoder,monkeypatch):
    model,roads,mbr,norm=decoder;model.requires_grad_(False)
    engine=E5EmittedDecoder(model,roads,mbr,norm,city='porto');r=row((SegmentTokens((0,),(unit(),)),))
    original=model.decode_blocks
    def exhausted(*a,**kw):raise MemoryError('resource failure')
    monkeypatch.setattr(model,'decode_blocks',exhausted)
    with pytest.raises(MemoryError):engine.decode(r)
    def nonfinite(*a,**kw):
        p,xy,mask=original(*a,**kw)
        p[mask]=float('nan')
        return p,xy,mask
    monkeypatch.setattr(model,'decode_blocks',nonfinite)
    with pytest.raises(InvalidGeneration,match='nonfinite'):engine.decode(r)


def test_decoder_rejects_mutated_training_or_precision_state(decoder):
    model,roads,mbr,norm=decoder;model.requires_grad_(False)
    engine=E5EmittedDecoder(model,roads,mbr,norm,city='porto');r=row((SegmentTokens((0,),(unit(),)),))
    model.train()
    with pytest.raises(ValueError,match='Frozen eval FP32'):engine.decode(r)
    model.eval().to(dtype=torch.bfloat16)
    with pytest.raises(ValueError,match='Frozen eval FP32'):engine.decode(r)
