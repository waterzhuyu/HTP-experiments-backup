from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream
from htp_reproduction.h1_views import encode_view_patterns, make_gps_view

load_upstream()
from dataloader_stage2 import batch_loader
from model.rqvae import RQVAE


def raw(length=23):
    i = np.arange(length, dtype=np.float64)
    return np.column_stack([-8.66 + i * .0002, 41.15 + np.sin(i / 3) * .001]), 1000 + i * 15


@pytest.fixture
def official():
    # Actual upstream architecture; synthetic weights/roads only, not a result.
    cfg = yaml.safe_load((UPSTREAM / 'config/porto/stage1_config.yaml').read_text())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RQVAE(cfg, torch.randn(3, 128)).eval().requires_grad_(False)
    return model, cfg['mbr']


@pytest.mark.parametrize('length', [2, 3, 9, 10, 20, 21, 23, 198])
def test_exact_prefix_and_disjoint_parity_cover_native_without_forced_endpoints(length):
    gps, times = raw(length)
    prefix = make_gps_view(17, gps, times, view='prefix80')
    even = make_gps_view(17, gps, times, view='even_points')
    odd = make_gps_view(17, gps, times, view='odd_points')
    np.testing.assert_array_equal(prefix.lonlat, gps[:4 * length // 5])
    np.testing.assert_array_equal(prefix.timestamps_s, times[:4 * length // 5])
    np.testing.assert_array_equal(even.native_indices, np.arange(length)[0::2])
    np.testing.assert_array_equal(odd.native_indices, np.arange(length)[1::2])
    assert set(even.native_indices).isdisjoint(odd.native_indices)
    assert set(even.native_indices) | set(odd.native_indices) == set(range(length))
    assert even.timestamps_s[0] != odd.timestamps_s[0]
    assert even.timestamps_s[-1] != odd.timestamps_s[-1]
    assert prefix.native_indices[-1] < length - 1


def test_view_owns_copies_and_preserves_irregular_times_duplicates_and_input_order():
    gps, times = raw(5)
    times = np.array([101., 101., 102.5, 109., 130.])
    v = make_gps_view(1, gps, times, view='prefix80')
    expected_gps, expected_times = gps[:4].copy(), times[:4].copy()
    gps[:] = 0
    times[:] = 1
    np.testing.assert_array_equal(v.lonlat, expected_gps)
    np.testing.assert_array_equal(v.timestamps_s, expected_times)
    for array in (v.lonlat, v.timestamps_s, v.native_indices):
        assert not array.flags.writeable
    with pytest.raises(ValueError):
        v.lonlat[0, 0] = 0


@pytest.mark.parametrize('defect', ['one_point', 'nan', 'longitude', 'latitude', 'reversed_times',
    'time_count', 'object_coordinates', 'float_id', 'bool_id', 'unknown_view'])
def test_invalid_raw_input_rejected_without_silent_sort_or_drop(defect):
    gps, times = raw()
    trip_id, name = 3, 'prefix80'
    if defect == 'one_point': gps, times = gps[:1], times[:1]
    elif defect == 'nan': gps[0, 0] = np.nan
    elif defect == 'longitude': gps[0, 0] = 181
    elif defect == 'latitude': gps[0, 1] = 91
    elif defect == 'reversed_times': times = times[::-1]
    elif defect == 'time_count': times = times[:-1]
    elif defect == 'object_coordinates': gps = gps.astype(str)
    elif defect == 'float_id': trip_id = 3.0
    elif defect == 'bool_id': trip_id = True
    else: name = 'full_native'
    with pytest.raises(ValueError):
        make_gps_view(trip_id, gps, times, view=name)


def test_declared_selection_is_validated_when_constructing_view():
    gps, times = raw()
    v = make_gps_view(1, gps, times, view='prefix80')
    with pytest.raises(ValueError, match='indices'):
        replace(v, native_indices=np.arange(len(v.lonlat)) + 1)
    with pytest.raises(ValueError, match='count'):
        replace(v, lonlat=gps)
    with pytest.raises(ValueError):
        replace(v, name='full_native')


def vendor_batch(views, mbr):
    samples = []
    for v in views:
        # The full wrapper needs a route/decoder target; the new P path does not.
        data = dict(traj_id=v.traj_id, gps_seq=v.lonlat.copy(), path=[0, 2],
            dxy=np.zeros((len(v.lonlat), 2), dtype=np.float32),
            percent_dist=np.zeros(len(v.lonlat), dtype=np.float32))
        samples.append((data, len(v.lonlat), 2))
    z_score = dict(mean_dx=0., mean_dy=0., std_dx=1., std_dy=1., mean_percent_dist=0., std_percent_dist=1.)
    return batch_loader(samples, mbr, z_score, torch.zeros(3, 3, 2), torch.tensor([2, 3, 2]))


def test_codes_and_length_bits_equal_actual_official_encode_with_variable_lengths(official):
    model, mbr = official
    views = [make_gps_view(i, *raw(n), view=name) for i, n, name in
        [(9, 23, 'prefix80'), (3, 10, 'even_points'), (9, 23, 'odd_points')]]
    original = vendor_batch(views, mbr)
    captured = []
    handle = model.encoder.register_forward_pre_hook(lambda module, args: captured.append((args[0].clone(), args[1].clone())))
    result = encode_view_patterns(model, views, mbr, batch_size=3)
    handle.remove()
    assert torch.equal(captured[0][0], original['x'])
    assert torch.equal(captured[0][1], original['traj_len'])
    with torch.no_grad():
        expected, lens = model.encode(original['x'], original['traj_len'], original['road_seq'],
            original['road_gps'], original['road_gps_len'], original['dxy'], original['road_percent'])
    assert [(r['traj_id'], r['view']) for r in result] == [(v.traj_id, v.name) for v in views]
    for index, (v, r) in enumerate(zip(views, result, strict=True)):
        np.testing.assert_array_equal(r['codes'], expected['code'][index, :lens[index]].numpy())
        np.testing.assert_array_equal(r['length_bits'], expected['lens_type'][index].long().numpy())
        assert r['codes'].shape == ((len(v.lonlat) + 7) // 8, 4)
        reconstructed_length = len(r['codes'])
        for bit in r['length_bits'][::-1]: reconstructed_length = 2 * reconstructed_length - bit
        assert reconstructed_length == len(v.lonlat)
        pooled = model.rq_quant.encode(torch.from_numpy(r['codes']).T).mean(0).numpy()
        np.testing.assert_allclose(r['features']['P'], pooled, rtol=1e-6, atol=1e-7)
        assert set(r['features']) == {'P_L1', 'P_L2', 'P_L3', 'P_L4', 'P'}


def test_future_coordinates_and_times_never_reach_prefix_encoder(official):
    model, mbr = official
    gps, times = raw()
    suffix_changed, future_times = gps.copy(), times.copy()
    suffix_changed[4 * len(gps) // 5:] = [-8.56, 41.18]
    future_times[4 * len(gps) // 5:] += 100000
    first = make_gps_view(7, gps, times, view='prefix80')
    second = make_gps_view(7, suffix_changed, future_times, view='prefix80')
    assert first.input_sha256 == second.input_sha256
    a = encode_view_patterns(model, [first], mbr)[0]
    b = encode_view_patterns(model, [second], mbr)[0]
    for name in a['features']: np.testing.assert_array_equal(a['features'][name], b['features'][name])
    np.testing.assert_array_equal(a['codes'], b['codes'])
    # Negative control: the same global encoder DOES change with a future suffix.
    def prequant(points):
        x = torch.tensor(points, dtype=torch.float32)
        x[:, 0] = (x[:, 0] - mbr['min_lon']) / (mbr['max_lon'] - mbr['min_lon'])
        x[:, 1] = (x[:, 1] - mbr['min_lat']) / (mbr['max_lat'] - mbr['min_lat'])
        with torch.no_grad():
            z, _, _, mask = model.encoder(x[None], torch.tensor([len(x)]))
            return model.rq_pre_quant_linear(z[mask])
    assert not torch.allclose(prequant(gps)[0], prequant(suffix_changed)[0])


def test_even_view_ignores_odd_point_changes_and_time_is_audit_only(official):
    model, mbr = official
    gps, times = raw(20)
    modified = gps.copy(); modified[1::2] = [-8.56, 41.18]
    first = make_gps_view(8, gps, times, view='even_points')
    second = make_gps_view(8, modified, times, view='even_points')
    third = make_gps_view(8, gps, times * 3, view='even_points')
    assert first.input_sha256 == second.input_sha256 != third.input_sha256
    results = [encode_view_patterns(model, [v], mbr)[0] for v in [first, second, third]]
    for other in results[1:]:
        np.testing.assert_array_equal(results[0]['codes'], other['codes'])
        for key in results[0]['features']:
            np.testing.assert_array_equal(results[0]['features'][key], other['features'][key])


def test_encoder_only_path_never_reads_roads_decoder_or_full_cached_tokens(official, monkeypatch):
    model, mbr = official
    def forbidden(*a, **k): raise AssertionError('No full wrapper/road/decoder use is allowed')
    for module in [model.road_emb, model.road_gps_lin, model.road_trm, model.decoder, model.percent_head, model.dxy_head]:
        monkeypatch.setattr(module, 'forward', forbidden)
    monkeypatch.setattr(model, 'encode', forbidden)
    v = make_gps_view(1, *raw(), view='prefix80')
    assert len(encode_view_patterns(model, [v], mbr)) == 1
    with pytest.raises(ValueError, match='GPSView'):
        encode_view_patterns(model, [dict(traj_id=1, latent_token=[[0, 1, 2, 3]])], mbr)


def test_complete_model_state_rng_and_gradients_unchanged_even_on_quantizer_failure(official, monkeypatch):
    model, mbr = official
    for i, book in enumerate(model.rq_quant.codebooks): book.codebook_hit.fill_(i + 2)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    view = make_gps_view(1, *raw(), view='prefix80')
    encode_view_patterns(model, [view], mbr)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(v, model.state_dict()[k]) for k,v in before.items())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    def fail_after_first_codebook(*args, **kwargs): raise RuntimeError('injected quantizer failure')
    monkeypatch.setattr(model.rq_quant.codebooks[1], 'forward', fail_after_first_codebook)
    with pytest.raises(RuntimeError, match='injected'):
        encode_view_patterns(model, [view], mbr)
    assert all(torch.equal(v, model.state_dict()[k]) for k,v in before.items())


def test_partial_batch_preserves_every_trip_view_and_raw_length(official):
    model, mbr = official
    views = [make_gps_view(i, *raw(n), view='odd_points') for i,n in enumerate([2, 9, 23, 31, 50])]
    result = encode_view_patterns(model, views, mbr, batch_size=2)
    assert len(result) == 5 and [r['traj_id'] for r in result] == list(range(5))
    for v,r in zip(views,result,strict=True):
        assert r['codes'].shape[0] == (len(v.lonlat) + 7) // 8
        np.testing.assert_array_equal(r['native_indices'],v.native_indices)
        assert r['selected_input_sha256'] == v.input_sha256


@pytest.mark.parametrize('defect', ['unfrozen', 'training_child', 'half', 'duplicate', 'empty', 'bad_batch', 'bad_mbr'])
def test_model_and_batch_guards(official, defect):
    model,mbr=official; views=[make_gps_view(3,*raw(),view='prefix80')]; batch=2
    if defect=='unfrozen': next(model.parameters()).requires_grad_(True)
    elif defect=='training_child': model.encoder.train()
    elif defect=='half': model.half()
    elif defect=='duplicate': views=views*2
    elif defect=='empty': views=[]
    elif defect=='bad_batch': batch=True
    elif defect=='bad_mbr': mbr=dict(mbr,max_lon=mbr['min_lon'])
    with pytest.raises(ValueError): encode_view_patterns(model,views,mbr,batch_size=batch)
