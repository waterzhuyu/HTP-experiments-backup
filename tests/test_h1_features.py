import copy

import numpy as np
import pytest
import torch

from htp_reproduction.common import load_upstream
from htp_reproduction.h1_features import pool_full_trip_features

load_upstream()
from model.rq_quant import RQBottleneck


def fixture():
    torch.manual_seed(42)
    quantizer = RQBottleneck(256, 64, 4, [8, 4, 2, 1]).eval()
    tables = [x.codebook.weight.detach().numpy().copy() for x in quantizer.codebooks]
    roads = np.arange(3*128, dtype=np.float32).reshape(3, 128)
    codes = np.asarray([[0, 2, 3, 4], [31, 63, 127, 255], [0, 2, 3, 4]])
    tokens = [[f'<{letter}_{int(c)}>' for letter, c in zip('abcd', row, strict=True)] for row in codes]
    rows = [dict(traj_id=7, road_seq=[0, 1, 1], latent_token=tokens),
            dict(traj_id=2, road_seq=[2], latent_token=[tokens[1]])]
    return quantizer, tables, roads, codes, rows


def call(rows, roads, tables, ids=(2, 7), task='travel_type', view='full_native'):
    return pool_full_trip_features(rows, roads, tables, ids, task=task, view=view)


def test_p_matches_official_quantizer_and_preserves_zero_road_and_id_alignment():
    quantizer, tables, roads, codes, rows = fixture()
    before = [x.copy() for x in tables]
    result = call(rows, roads, tables)
    assert result['traj_ids'].tolist() == [2, 7]
    features = result['features']
    expected = quantizer.encode(torch.as_tensor(codes).T).mean(0).numpy()
    np.testing.assert_allclose(features['P'][1], expected, atol=1e-7, rtol=1e-6)
    np.testing.assert_array_equal(features['R'][0], roads[2])
    np.testing.assert_allclose(features['R'][1], (roads[0]+2*roads[1])/3, atol=2e-5)
    np.testing.assert_array_equal(features['R+P'][:, :128], features['R'])
    np.testing.assert_array_equal(features['R+P'][:, 128:], features['P'])
    for j in range(4):
        np.testing.assert_allclose(features[f'P_L{j+1}'][1], tables[j][codes[:, j]].mean(0))
        np.testing.assert_array_equal(before[j], tables[j])


@pytest.mark.parametrize('task,view', [('destination','full_native'), ('next_road','full_native'),
    ('similarity','full_native'), ('tte','full_native'), ('travel_type','prefix80'), ('travel_type','even_points')])
def test_full_cache_rejected_for_prefix_retrieval_and_tte(task, view):
    _, tables, roads, _, rows = fixture()
    with pytest.raises(ValueError, match='cannot serve'):
        call(rows, roads, tables, task=task, view=view)


@pytest.mark.parametrize('defect', ['padding','wrong_layer','out_of_range','missing_layer','negative_road','float_road'])
def test_malformed_codes_and_noncanonical_road_ids_rejected(defect):
    _, tables, roads, _, rows = fixture()
    if defect == 'padding': rows[0]['latent_token'][0][0] = '<pad>'
    elif defect == 'wrong_layer': rows[0]['latent_token'][0][0] = '<b_0>'
    elif defect == 'out_of_range': rows[0]['latent_token'][0][0] = '<a_32>'
    elif defect == 'missing_layer': rows[0]['latent_token'][0].pop()
    elif defect == 'negative_road': rows[0]['road_seq'][0] = -1
    else: rows[0]['road_seq'] = [0.0, 1.0, 1.0]
    with pytest.raises(ValueError): call(rows, roads, tables)


@pytest.mark.parametrize('ids,duplicate', [([7],False), ([2,7,9],False), ([2,2],False), ([2,7],True)])
def test_no_duplicate_trip_or_silent_split_intersection(ids, duplicate):
    _, tables, roads, _, rows = fixture()
    if duplicate: rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError): call(rows, roads, tables, ids=ids)


def test_labels_text_and_length_category_do_not_enter_features():
    _, tables, roads, _, rows = fixture()
    expected = call(rows, roads, tables)
    for row in rows:
        row.update(flag=1, call_type='target', desc='reveals answer', answer='target', len_type_token='<t_7>')
    actual = call(rows[::-1], roads, tables)
    for name in expected['features']:
        np.testing.assert_array_equal(expected['features'][name], actual['features'][name])
