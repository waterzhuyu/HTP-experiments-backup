import numpy as np
import shapely
import torch

from htp_reproduction.stage2_generation_decode import EmittedDecoder
from htp_reproduction.stage3_e_detail_pilot10_e3a_generation import capture_generated, generated_occurrences
from htp_reproduction.stage3_e_detail_pilot10_heads import LocalHead
from htp_reproduction.stage3_e_detail_pilot10_generation import sample_heads
from test_stage2_codec import decoder


def test_same_road_can_be_revisited_between_generated_points():
    route = np.array([7, 8, 7])
    occurrence = generated_occurrences(np.array([.10, .70, .05], dtype=np.float32),
        [1., 1., 1.], dict(std_percent_dist=1., mean_percent_dist=0.))
    np.testing.assert_array_equal(occurrence, [0, 2, 2])
    np.testing.assert_array_equal(route[occurrence], [7, 7, 7])


def test_capture_and_sample_actual_legacy_emitted_support(decoder):
    wrapper, roads, mbr, norm = decoder
    model = wrapper.backbone.eval().requires_grad_(False)
    route = [0, 1, 0]
    row = dict(traj_id=2, answer_text='<t_2>, <|t_begin|><|p_begin|><a_1><b_2><c_3><d_4><|p_end|><|t_end|>',
               given_route=route, stopped_on_eos=True, hit_generation_cap=False)
    emitter = EmittedDecoder(model, roads, mbr, norm, variant='E3-a', city='chengdu')
    saved = dict(emitter.decode(row), decode_seconds=1.)
    lines = [shapely.from_wkt(wkt) for wkt in roads.geometry]
    scale = np.array([90000., 110000.])
    features = capture_generated(emitter, row, saved, [np.asarray(line.coords) for line in lines],
                                 [line.length for line in lines], scale)
    hidden, center, _, gap, reset = features
    assert hidden.shape == (6, model.dxy_head[0].in_features)
    assert reset[0] and torch.equal(gap, torch.ones(6))
    head = LocalHead('regression', model.dxy_head[0].state_dict()).eval().requires_grad_(False)
    (kind, prediction), = list(sample_heads({'regression': head}, row, saved, features, scale))
    assert kind == 'regression'
    np.testing.assert_array_equal(center, prediction['gps_traj'])
    np.testing.assert_array_equal(saved['timestamps_s'], prediction['timestamps_s'])
    np.testing.assert_array_equal(saved['road_traj'], prediction['road_traj'])
