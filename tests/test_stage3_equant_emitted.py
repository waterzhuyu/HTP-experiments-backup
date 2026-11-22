import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM
from htp_reproduction.stage2_generation_decode import InvalidGeneration
from htp_reproduction.stage2_segments import road_blocks
from htp_reproduction.stage2_text import length_bits
from htp_reproduction.stage3_equant_emitted import (
    SingleCodeEmittedDecoder, code_answer, single_code_support,
)
from htp_reproduction.stage3_equant_pilot10_corpus import encode_native
from htp_reproduction.stage3_equant_pilot10_train import models


def answer_row(text):
    return dict(traj_id=42, answer_text=text, given_route=[0, 1], stopped_on_eos=True,
                hit_generation_cap=False)


def sample(variant):
    codes = np.asarray([[0], [511]])
    options = {'length_bits': length_bits(11)} if variant == 'E3-a' else {
        'blocks': road_blocks([0, 1], np.asarray([0, 0, 1, 1]), np.asarray([0, 10, 20, 30]),
                             variant=variant)}
    text = code_answer(codes, variant=variant, num_roads=3, **options)
    assert '<q_0>' in text and '<q_511>' in text
    assert '<a_' not in text
    return codes, answer_row(text)


@pytest.mark.parametrize('variant', ['E3-a', 'E3-b', 'E3-c'])
def test_single_code_roundtrip_keeps_original_support(variant):
    codes, row = sample(variant)
    support = single_code_support(row, variant=variant, num_roads=3, cadence_seconds=10)
    np.testing.assert_array_equal(support['codes'], codes)
    assert support['generated_point_count'] > 0
    if variant == 'E3-a':
        assert support['generated_point_count'] == 11
    with pytest.raises(InvalidGeneration):
        single_code_support({**row, 'answer_text': row['answer_text'].replace('<q_511>', '<q_512>')},
                            variant=variant, num_roads=3, cadence_seconds=10)
    with pytest.raises(InvalidGeneration):
        single_code_support({**row, 'answer_text': row['answer_text'].replace('<q_511>', '<a_1>')},
                            variant=variant, num_roads=3, cadence_seconds=10)


@pytest.mark.parametrize('variant, method', [('E3-a', 'vq512'), ('E3-a', 'fsq512'),
                                           ('E3-b', 'vq512'), ('E3-c', 'fsq512')])
def test_real_decoder_uses_single_codebook_without_mutating_source(variant, method):
    torch.set_num_threads(1)
    config = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())
    backbone, model = models(config, torch.ones(3, 128), variant, method)
    model.eval().requires_grad_(False)
    original = backbone.rq_quant
    roads = pd.DataFrame({'geometry': ['LINESTRING (104 30.6, 104.01 30.6)',
                                      'LINESTRING (104.01 30.6, 104.02 30.6)',
                                      'LINESTRING (104.02 30.6, 104.03 30.6)']})
    norm = dict(std_percent_dist=.01, mean_percent_dist=.01, std_dx=.0001, mean_dx=0.,
                std_dy=.0001, mean_dy=0.)
    decoder = SingleCodeEmittedDecoder(model, roads, config['mbr'], norm, variant=variant, city='chengdu')
    _, row = sample(variant)
    support = single_code_support(row, variant=variant, num_roads=3, cadence_seconds=10)
    result = decoder.decode(row)
    assert backbone.rq_quant is original
    np.testing.assert_array_equal(result['timestamps_s'], support['timestamps_s'])
    assert np.asarray(result['gps_traj']).shape == (support['generated_point_count'], 2)
    assert np.isfinite(result['gps_traj']).all()


@pytest.mark.parametrize('variant, method', [('E3-a', 'vq512'), ('E3-b', 'fsq512'), ('E3-c', 'vq512')])
def test_native_single_code_export_has_no_decoder_inputs(variant, method):
    torch.set_num_threads(1)
    config = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())
    config['num_roads'] = 3
    _, model = models(config, torch.ones(3, 128), variant, method)
    model.eval().requires_grad_(False)
    # The candidate writer receives observations and route alignment only, not regression targets.
    item = dict(record=dict(gps_seq=[[104 + i/10000, 30.6] for i in range(11)],
                            path=[0, 1], time_seq=np.arange(11) * 10),
                occurrence=np.repeat([0, 1], [6, 5]))
    text, codes = encode_native(item, model, config, variant)
    assert codes.shape == (2, 1)
    assert np.all((codes >= 0) & (codes < 512))
    result = single_code_support(answer_row(text), variant=variant, num_roads=3, cadence_seconds=10)
    np.testing.assert_array_equal(result['codes'], codes)
