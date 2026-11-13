import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream
from htp_reproduction.decode import reconstruct_official
from htp_reproduction.stage2_generation_decode import EmittedDecoder, InvalidGeneration, emitted_support
from htp_reproduction.stage2_generation_decode_run import DECODE_SCHEMA, decode_row, validate_raw_row
from htp_reproduction.stage2_inference_core import write_prediction_shard
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
from htp_reproduction.stage2_text import legacy_answer, length_bits

load_upstream()
from model.rqvae import RQVAE
from stage3_traj_generation import get_dataloader


def row(text, trip=2):
    return dict(traj_id=trip, answer_text=text, given_route=[0, 1], stopped_on_eos=True, hit_generation_cap=False)


@pytest.mark.parametrize('points', range(1, 17))
def test_legacy_parity_reconstructs_emitted_count_only(points):
    text = legacy_answer(np.tile([31, 63, 127, 255], ((points+7)//8, 1)), length_bits(points))
    support = emitted_support(row(text), variant='E3-a', num_roads=3, cadence_seconds=15)
    assert support['generated_point_count'] == points
    np.testing.assert_array_equal(support['timestamps_s'], np.arange(points)*15)


@pytest.mark.parametrize('change', [lambda x:'prefix'+x, lambda x:x+'suffix',
    lambda x:x.replace('<|t_end|>', ''), lambda x:x+'<road_2>',
    lambda x:x.replace('<a_1>', '<a_32>'), lambda x:x.replace('<d_4>', '')])
def test_malformed_legacy_is_not_salvaged_by_regex(change):
    text = legacy_answer([[1, 2, 3, 4]], [0, 0, 0])
    with pytest.raises(InvalidGeneration):
        emitted_support(row(change(text)), variant='E3-a', num_roads=3, cadence_seconds=15)


def test_incomplete_output_and_reference_inputs_are_distinct_failures():
    sample = row(legacy_answer([[1, 2, 3, 4]], [0, 0, 0]))
    sample.update(stopped_on_eos=False, hit_generation_cap=True)
    with pytest.raises(InvalidGeneration, match='without_eos'):
        emitted_support(sample, variant='E3-a', num_roads=3, cadence_seconds=15)
    sample.update(stopped_on_eos=True, hit_generation_cap=False, real_point_count=100)
    with pytest.raises(ValueError, match='only ID'):
        emitted_support(sample, variant='E3-a', num_roads=3, cadence_seconds=15)


@pytest.fixture(scope='module')
def model_data():
    torch.set_num_threads(1)
    cfg = yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RQVAE(cfg, torch.randn(3, 128)).eval().requires_grad_(False)
    roads = pd.DataFrame({'geometry':['LINESTRING (104 30.6, 104.01 30.6)',
        'LINESTRING (104.01 30.6, 104.02 30.6)', 'LINESTRING (104.02 30.6, 104.03 30.6)']})
    norm = dict(std_percent_dist=.01, mean_percent_dist=.01, std_dx=.0001, mean_dx=0., std_dy=.0001, mean_dy=0.)
    return model, roads, cfg, norm


def test_real_original_decoder_matches_vendor_single_trip(model_data, tmp_path):
    model, roads, cfg, norm = model_data
    decoder = EmittedDecoder(model, roads, cfg['mbr'], norm, variant='E3-a', city='chengdu')
    text = legacy_answer([[1, 2, 3, 4], [2, 3, 4, 5]], [1, 0, 1])
    actual = decoder.decode(row(text))
    folder = tmp_path/'chengdu/rn'
    folder.mkdir(parents=True)
    roads.to_csv(folder/'edge_info.csv', index=False)
    generated = [dict(traj_id=2, generated_road_seq=[0, 1], pattern_list=[[1, 2, 3, 4], [2, 3, 4, 5]], sampling_type='[1, 0, 1]')]
    loader = get_dataloader(pd.DataFrame({'traj_id':[2], 'opath':[[]]}), generated, str(tmp_path), 'chengdu', 1, cfg['mbr'])
    batch = next(iter(loader))
    with torch.no_grad():
        percent, dxy, sizes = model.decode(batch['codes'], batch['code_lens'], batch['sampling_type'],
            batch['gen_road_seq'], batch['road_gps'], batch['road_gps_len'])
    n = int(sizes[0])
    expected = reconstruct_official([dict(traj_id=2, pred_percent=percent[0, :n].numpy(),
        pred_dxy=dxy[0, :n].numpy(), gen_road_seq=np.array([0, 1]), real_road_seq=[])], norm, roads)[0]
    np.testing.assert_array_equal(actual['gps_traj'], expected['gps_traj'])
    np.testing.assert_array_equal(actual['road_traj'], expected['road_traj'])
    np.testing.assert_array_equal(actual['timestamps_s'], np.arange(n)*10)


@pytest.mark.parametrize('variant, token', [('E3-b', '<n_3>'), ('E3-c', '<dur_0>')])
def test_real_interleaved_decoder_retains_generated_timing(model_data, variant, token):
    base, roads, cfg, norm = model_data
    model = Stage2BlockRQVAE(base).eval().requires_grad_(False)
    decoder = EmittedDecoder(model, roads, cfg['mbr'], norm, variant=variant, city='chengdu')
    text = '<traj><seg><road_0><a_1><b_2><c_3><d_4>'+token+'<seg><road_1><a_1><b_2><c_3><d_4>'+token+'<end>'
    actual = decoder.decode(row(text))
    assert len(actual['gps_traj']) == (6 if variant == 'E3-b' else 2)
    assert actual['duplicate_time_intervals'] == (0 if variant == 'E3-b' else 1)
    np.testing.assert_array_equal(actual['timestamps_s'], np.arange(6)*10 if variant == 'E3-b' else [0, 0])
    assert np.isfinite(actual['gps_traj']).all()
    bad = row(text)
    bad['given_route'] = [1, 0]
    with pytest.raises(InvalidGeneration):
        decoder.decode(bad)


def test_invalid_outputs_retained_in_parquet_and_program_errors_propagate(model_data, tmp_path):
    model, roads, cfg, norm = model_data
    decoder = EmittedDecoder(model, roads, cfg['mbr'], norm, variant='E3-a', city='chengdu')
    valid = row(legacy_answer([[1, 2, 3, 4]], [0, 0, 0]), trip=5)
    invalid = row('wrong', trip=6)
    for x in [valid, invalid]:
        x['generated_tokens'] = 11
    output = [decode_row(x, decoder) for x in [valid, invalid]]
    path = tmp_path/'output.parquet'
    write_prediction_shard(path, output, DECODE_SCHEMA)
    loaded = pq.read_table(path).to_pylist()
    assert [r['traj_id'] for r in loaded] == [5, 6]
    assert loaded[1]['status'] == 'invalid_generation' and loaded[1]['gps_traj'] is None
    assert loaded[0]['failure_reason'] is None and len(loaded[0]['gps_traj']) == 8
    with pytest.raises(FileExistsError):
        write_prediction_shard(path, output, DECODE_SCHEMA)
    class BrokenDecoder:
        def decode(self, row):
            raise RuntimeError('OOM or bug')
    with pytest.raises(RuntimeError, match='OOM or bug'):
        decode_row(valid, BrokenDecoder())


def test_raw_tokens_must_reproduce_text_and_exact_stop_flags():
    class Tokenizer:
        def __len__(self): return 12
        def decode(self, values, **kwargs): return ''.join(str(v) for v in values)
    sample = dict(generated_token_ids=[1, 2, 9], generated_tokens=3, stopped_on_eos=True,
        hit_generation_cap=False, stop_token_id=9, answer_text='12')
    manifest = dict(generation_config=dict(eos_token_id=[9], pad_token_id=9), max_new_tokens=4)
    validate_raw_row(sample, Tokenizer(), manifest)
    for change in [dict(answer_text='13'), dict(generated_tokens=2), dict(stop_token_id=8)]:
        with pytest.raises(ValueError):
            validate_raw_row(dict(sample, **change), Tokenizer(), manifest)
