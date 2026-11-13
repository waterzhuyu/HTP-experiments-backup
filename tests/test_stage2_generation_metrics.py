import copy
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htp_reproduction.official_metrics import physical_distributions, score_population
from htp_reproduction.stage2_generation_evaluate import reference_rows, validate_decoded_support
from htp_reproduction.stage2_generation_metrics import PhysicalPopulation, score_generated_population
from htp_reproduction.stage2_text import legacy_answer


def roads():
    return pd.DataFrame({'geometry':['LINESTRING (104.1 30.7, 104.11 30.7)']*150})


def reference(trip=1, offset=0., times=(100, 110, 120)):
    return dict(traj_id=trip, gps_traj=np.array([[104.1001+offset, 30.7001],
        [104.1011+offset, 30.7001], [104.1011+offset, 30.7001]]),
        road_traj=np.array([0, 0, 1]), timestamps_s=np.array(times, dtype=float))


def prediction(ref):
    value = copy.deepcopy(ref)
    value['timestamps_s'] -= value['timestamps_s'][0]
    value.update(status='decoded', failure_reason=None, stopped_on_eos=True, hit_generation_cap=False,
        generated_tokens=20, duplicate_time_intervals=int(np.count_nonzero(np.diff(value['timestamps_s']) == 0)),
        segment_road_agreement=None, decode_seconds=.1)
    return value


def failed(trip=1, *, cap=False):
    return dict(traj_id=trip, status='invalid_generation', failure_reason='generation_cap_without_eos' if cap else 'invalid_legacy_answer_grammar',
        stopped_on_eos=not cap, hit_generation_cap=cap, generated_tokens=1024 if cap else 10,
        gps_traj=None, road_traj=None, timestamps_s=None, duplicate_time_intervals=None,
        segment_road_agreement=None, decode_seconds=.01)


def test_complete_identity_preserves_all_eight_upstream_metrics():
    refs = [reference(), reference(2, .002)]
    preds = [prediction(r) for r in refs]
    result = score_generated_population(refs, preds, roads(), 'chengdu')
    old = score_population([r['gps_traj'] for r in refs], [r['road_traj'] for r in refs],
        [r['gps_traj'] for r in preds], [r['road_traj'] for r in preds], roads(), 'chengdu')
    assert result['spatial']['htp8'] == old['htp8']
    assert result['spatial']['additional'] == old['additional']
    assert result['valid_generation_coverage'] == 1
    for key in ['speed_js_all_trips_extended', 'longest_stop_js_all_trips_extended', 'point_count_js_all_trips_extended', 'speed_js_fixed_positive_intervals']:
        assert result['physical'][key] == 0
    assert result['formal_hypothesis_result'] is False


def test_emitted_times_not_replaced_with_reference_and_interval_metric_matches_prior():
    ref = reference(times=(100, 120, 140))
    pred = prediction(reference())
    result = score_generated_population([ref], [pred], roads(), 'chengdu')['physical']
    old = physical_distributions([ref['gps_traj']], [ref['timestamps_s']], [pred['gps_traj']], 'chengdu')
    assert result['real']['mean_valid_longest_stop_seconds'] == 20
    assert result['generated']['mean_valid_longest_stop_seconds'] == 10
    assert result['speed_js_fixed_positive_intervals'] == pytest.approx(old['speed_js_fixed'])
    assert result['speed_js_all_trips_extended'] > 0


def test_partial_generation_keeps_full_reference_and_failure_histogram_mass():
    refs = [reference(), reference(2, .002)]
    result = score_generated_population(refs, [prediction(refs[0]), failed(2)], roads(), 'chengdu')
    assert result['requested_samples'] == 2 and result['decoded_samples'] == 1
    assert result['valid_generation_coverage'] == .5 and not result['spatial_full_generated_coverage']
    assert result['spatial']['additional']['real_samples'] == 2
    assert result['spatial']['additional']['generated_samples'] == 1
    physical = result['physical']
    for name in ['speed_all_trip_mass', 'stop_all_trip_counts', 'point_count_all_trip_counts']:
        assert sum(physical['generated'][name]) == pytest.approx(2)
        assert physical['generated'][name][-1] == 1
    assert physical['point_count_js_all_trips_extended'] > 0


def test_all_invalid_is_observed_zero_coverage_not_perfect_or_engineering_failure():
    result = score_generated_population([reference(), reference(2)], [failed(1), failed(2, cap=True)], roads(), 'chengdu')
    assert result['valid_generation_coverage'] == 0
    assert all(v is None for v in result['spatial']['htp8'].values())
    assert len(result['spatial']['undefined']) == 8
    assert result['spatial']['additional']['pr_wasserstein_m'] is None
    assert result['physical']['speed_js_all_trips_extended'] > .999999
    assert result['physical']['speed_js_fixed_positive_intervals'] is None
    assert result['generation_cap_samples'] == 1
    json.dumps(result, allow_nan=False)


def test_zero_interval_and_single_point_are_separate_from_generation_failure():
    refs = [reference(), reference(2)]
    first = prediction(refs[0])
    first.update(timestamps_s=np.array([0., 0., 10.]), duplicate_time_intervals=1)
    second = prediction(refs[1])
    for name in ['gps_traj', 'road_traj', 'timestamps_s']:
        second[name] = second[name][:1]
    result = score_generated_population(refs, [first, second], roads(), 'chengdu')
    assert result['valid_generation_coverage'] == 1
    g = result['physical']['generated']
    assert g['zero_time_intervals'] == 1 and g['no_interval_trips'] == 1 and g['invalid_time_trips'] == 1
    assert g['speed_all_trip_mass'][-3:] == [.5, 1, 0]
    assert g['stop_all_trip_counts'][-3:] == [1, 1, 0]
    assert g['mean_valid_longest_stop_seconds'] is None


def test_all_single_point_outputs_keep_defined_spatial_metrics_but_undefined_segments():
    ref = reference()
    pred = prediction(ref)
    for name in ['gps_traj', 'road_traj', 'timestamps_s']:
        pred[name] = pred[name][:1]
    result = score_generated_population([ref], [pred], roads(), 'chengdu')
    assert result['spatial']['htp8']['S_Dist'] is None
    assert result['spatial']['htp8']['T_Dist'] > 0
    assert result['spatial']['additional']['generated_points'] == 1
    assert result['physical']['generated']['no_interval_trips'] == 1


def test_equal_trip_speed_mass_does_not_overweight_long_trajectories():
    pop = PhysicalPopulation('chengdu')
    pop.add(np.array([[104.1,30.7], [104.1,30.7]]), np.array([0., 10.]))
    pop.add(np.tile([104.1,30.7], (101,1)), np.arange(101)*10.)
    summary = pop.summary()
    assert summary['speed_all_trip_mass'][0] == 2
    assert summary['positive_interval_speed_counts'][0] == 101
    assert summary['valid_longest_stop_trips'] == 2


@pytest.mark.parametrize('ids', [[1], [1,1], [1,3]])
def test_missing_duplicate_or_foreign_predictions_are_rejected(ids):
    with pytest.raises(ValueError, match='Missing|Repeated'):
        score_generated_population([reference(), reference(2)], [failed(i) for i in ids], roads(), 'chengdu')


@pytest.mark.parametrize('change', [dict(timestamps_s=np.array([0.,-1.,1.])),
    dict(duplicate_time_intervals=1), dict(road_traj=np.array([0,0,150])),
    dict(gps_traj=np.array([[181.,0.]])), dict(stopped_on_eos=False, hit_generation_cap=True)])
def test_invalid_decoded_artifact_is_not_silently_filtered(change):
    ref = reference()
    pred = prediction(ref)
    pred.update(change)
    with pytest.raises(ValueError):
        score_generated_population([ref], [pred], roads(), 'chengdu')


def test_failure_cannot_keep_invented_gps():
    pred = failed()
    pred['gps_traj'] = [[104.1,30.7]]
    with pytest.raises(ValueError, match='null'):
        score_generated_population([reference()], [pred], roads(), 'chengdu')


def test_reference_reader_selects_exact_frozen_trip_ids_and_no_other_rows(tmp_path):
    rows = [dict(traj_id=i, geometry=reference(i)['gps_traj'].tolist(), opath=[0,0,1], time=[1.,2.,3.]) for i in [9,3,6,1]]
    path = tmp_path/'raw.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
    source = dict(raw=pd.DataFrame({'traj_id':[9,3,6,1]}), raw_path=path,
        indices={'validation':np.array([0,3])}, ids={'validation':np.array([1,9])})
    actual = reference_rows(source, 'validation')
    assert [r['traj_id'] for r in actual] == [1,9]
    source['ids']['validation'] = np.array([1,3])
    with pytest.raises(ValueError, match='complete frozen'):
        reference_rows(source, 'validation')


def test_emitted_token_support_checked_without_reference_lengths_or_times():
    raw = dict(traj_id=1, answer_text=legacy_answer([[1,2,3,4]], [0,0,0]), given_route=[0],
        stopped_on_eos=True, hit_generation_cap=False, generated_tokens=11)
    pred = dict(traj_id=1, status='decoded', failure_reason=None, stopped_on_eos=True, hit_generation_cap=False,
        generated_tokens=11, gps_traj=np.tile([104.1,30.7], (8,1)), road_traj=[0]*8,
        timestamps_s=np.arange(8)*10., duplicate_time_intervals=0, segment_road_agreement=None)
    validate_decoded_support(pred, raw, variant='E3-a', num_roads=150, city='chengdu')
    pred['timestamps_s'] *= 2
    with pytest.raises(ValueError, match='support differs'):
        validate_decoded_support(pred, raw, variant='E3-a', num_roads=150, city='chengdu')
    pred.update(status='invalid_generation', failure_reason='some arbitrary reason')
    with pytest.raises(ValueError, match='Unexplained'):
        validate_decoded_support(pred, raw, variant='E3-a', num_roads=150, city='chengdu')


def test_malformed_generation_cannot_be_repaired_before_scoring():
    raw = dict(traj_id=1, answer_text='broken', given_route=[0], stopped_on_eos=True,
        hit_generation_cap=False, generated_tokens=10)
    pred = failed()
    validate_decoded_support(pred, raw, variant='E3-a', num_roads=150, city='chengdu')
    pred['status'] = 'decoded'
    with pytest.raises(ValueError, match='repaired'):
        validate_decoded_support(pred, raw, variant='E3-a', num_roads=150, city='chengdu')


@pytest.mark.parametrize('variant', ['E3-a', 'E3-b', 'E3-c'])
def test_real_rq_decoder_parquet_to_metrics_smoke(variant, tmp_path):
    import torch
    import yaml
    from htp_reproduction.common import UPSTREAM, load_upstream
    from htp_reproduction.stage2_generation_decode import EmittedDecoder
    from htp_reproduction.stage2_generation_decode_run import DECODE_SCHEMA, decode_row
    from htp_reproduction.stage2_inference_core import write_prediction_shard
    from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
    load_upstream()
    from model.rqvae import RQVAE
    torch.set_num_threads(1)
    cfg = yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = RQVAE(cfg, torch.randn(3,128)).eval().requires_grad_(False)
    model = base if variant == 'E3-a' else Stage2BlockRQVAE(base).eval().requires_grad_(False)
    network = roads().iloc[:3].copy()
    norm = dict(std_percent_dist=.01, mean_percent_dist=.01, std_dx=.0001, mean_dx=0., std_dy=.0001, mean_dy=0.)
    decoder = EmittedDecoder(model, network, cfg['mbr'], norm, variant=variant, city='chengdu')
    answer = legacy_answer([[1,2,3,4]], [0,0,0]) if variant == 'E3-a' else (
        '<traj><seg><road_0><a_1><b_2><c_3><d_4>'+('<n_3>' if variant == 'E3-b' else '<dur_0>')+'<end>')
    raw = dict(traj_id=8, answer_text=answer, given_route=[0], stopped_on_eos=True,
        hit_generation_cap=False, generated_tokens=12)
    output = [decode_row(raw, decoder), decode_row(dict(raw, traj_id=9, answer_text='broken'), decoder)]
    path = tmp_path/'generated.parquet'
    write_prediction_shard(path, output, DECODE_SCHEMA)
    synthetic_reference = [{k:output[0][k] for k in ['gps_traj','road_traj','timestamps_s']} | {'traj_id':i} for i in [8,9]]
    result = score_generated_population(synthetic_reference, iter(pq.read_table(path).to_pylist()), network, 'chengdu')
    assert result['valid_generation_coverage'] == .5
    if variant != 'E3-c':
        # Upstream rounds ONLY generated GPS. Identical unrounded inputs need
        # not score zero with adaptive bins; compare exact published code.
        expected = score_population([r['gps_traj'] for r in synthetic_reference],
            [r['road_traj'] for r in synthetic_reference], [output[0]['gps_traj']],
            [output[0]['road_traj']], network, 'chengdu')
        assert result['spatial']['htp8'] == expected['htp8']
    else:
        assert result['spatial']['htp8']['T_Dist'] == 0
        assert result['spatial']['htp8']['S_Dist'] is None
    assert result['physical']['point_count_js_all_trips_extended'] > 0
    assert result['physical']['generated']['failed_generation_trips'] == 1
    json.dumps(result, allow_nan=False)
