import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from htp_reproduction import h1_view_sources as views
from htp_reproduction.common import ROOT, UPSTREAM, dump_json, load_upstream, sha256
from htp_reproduction.h1_views import encode_view_patterns, make_gps_view
from test_h1_sources import bundle, edit


def refresh_raw(b, frame):
    frame.to_parquet(b['data'] / 'traj.parquet', index=False, row_group_size=3)
    edit(b['data'] / 'run.json', lambda r: r['source_sha256'].update(
        {'traj.parquet': sha256(b['data'] / 'traj.parquet')}))
    prepared = json.loads((b['data'] / 'run.json').read_text())
    edit(b['corpus'] / 'run.json', lambda r: r.update(data_preparation=prepared))
    b['raw'] = frame


def refresh_checkpoint(b, state):
    torch.save(state, b['rq'] / 'rqvae/rqvae.pt')
    digest = sha256(b['rq'] / 'rqvae/rqvae.pt')
    for root in ('rq', 'corpus'):
        edit(b[root] / 'run.json', lambda r: r.update(checkpoint_sha256=digest))
    edit(b['rq'] / 'checkpoint_check.json', lambda r: r.update(checkpoint_sha256=digest))


@pytest.fixture
def view_bundle(bundle):
    b = bundle
    cfg = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())
    cfg.update(city='chengdu', data_dir=str(b['root'] / 'data'), num_roads=3)
    cfg['optimizer']['n_epochs'] = 100
    (b['rq'] / 'stage1_config.yaml').write_text(yaml.safe_dump(cfg))
    edit(b['corpus'] / 'run.json', lambda r: r.update(config=cfg))
    edit(b['rq'] / 'run.json', lambda r: r.update(resolved_config=cfg))
    edit(b['rq'] / 'run.json', lambda r: r['source_sha256'].update(
        {name: sha256(ROOT / name) for name in views.MODEL_SOURCES}))
    load_upstream()
    from model.rqvae import RQVAE
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RQVAE(cfg, b['roads']).eval().requires_grad_(False)
    refresh_checkpoint(b, model.state_dict())
    frame = b['raw'].copy()
    frame['geometry'] = [np.column_stack([103.96 + np.arange(19 + i) * .0002,
        30.64 + np.sin(np.arange(19 + i) / 3) * .001]).tolist() for i in range(len(frame))]
    frame['time'] = [(1000 + np.arange(19 + i) * 15).tolist() for i in range(len(frame))]
    frame['flag'] = [0, 1] * 4
    frame['opath'] = [[2, 2]] * len(frame)
    refresh_raw(b, frame)
    b.update(model=model, cfg=cfg)
    return b


def load(b, split='train', view='prefix80', batch_size=3):
    return views.load_view_pattern_features(b['corpus'], split,
        task='destination' if view == 'prefix80' else 'similarity', view=view, batch_size=batch_size)


@pytest.mark.parametrize('split', ['train', 'validation', 'test'])
@pytest.mark.parametrize('view', ['prefix80', 'even_points', 'odd_points'])
def test_full_partition_reencoded_from_raw_and_returned_in_canonical_order(view_bundle, split, view):
    b = view_bundle
    state = torch.get_rng_state().clone()
    before = {str(p): sha256(p) for p in b['root'].rglob('*') if p.is_file()}
    result = load(b, split, view)
    assert torch.equal(state, torch.get_rng_state())
    expected_ids = np.sort(b['raw'].iloc[b['indices'][split]].traj_id.to_numpy())
    np.testing.assert_array_equal(result['traj_ids'], expected_ids)
    assert set(result['features']) == set(views.FEATURE_NAMES)
    assert not {'R', 'R+P'} & set(result['features'])
    assert not {'geometry', 'time', 'labels', 'cpath'} & set(result)
    # Reference follows actual streamed raw-row batching, preserving FP32 batch
    # arithmetic while checking canonical scatter independently.
    selected = b['raw'].iloc[np.sort(b['indices'][split])]
    reference_views = [make_gps_view(int(r.traj_id), r.geometry, r.time, view=view)
                       for r in selected.itertuples()]
    reference = encode_view_patterns(b['model'], reference_views, b['cfg']['mbr'], batch_size=3)
    for row in reference:
        index = np.flatnonzero(expected_ids == row['traj_id']).item()
        for name in views.FEATURE_NAMES:
            np.testing.assert_array_equal(result['features'][name][index], row['features'][name])
        assert result['selected_lengths'][index] == len(row['native_indices'])
        assert result['latent_lengths'][index] == len(row['codes'])
        assert result['native_lengths'][index] == row['native_length']
        np.testing.assert_array_equal(result['length_bits'][index], row['length_bits'])
        assert result['selected_input_sha256'][index].decode() == row['selected_input_sha256']
    assert result['provenance']['samples'] == len(expected_ids)
    assert result['provenance']['checkpoint_sha256'] == sha256(b['rq'] / 'rqvae/rqvae.pt')
    assert all(str((ROOT / name).resolve()) in result['provenance']['source_sha256']
               for name in views.MODEL_SOURCES)
    assert before == {str(p): sha256(p) for p in b['root'].rglob('*') if p.is_file()}


def test_reads_no_route_label_or_cached_full_trip_code_columns(view_bundle, monkeypatch):
    b = view_bundle
    # A view extraction must work even if all full-trip token pickle files are
    # absent; the completed corpus manifest anchors source identity only.
    for p in b['corpus'].glob('*_latent_token.pkl'):
        p.unlink()
    read = views.verified_rq_source.__globals__['pd'].read_parquet
    def checked_read(*args, **kwargs):
        assert kwargs['columns'] == ['traj_id', 'user_id']
        return read(*args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', checked_read)
    factory = views.pq.ParquetFile
    class CheckedParquet:
        def __init__(self, *args): self.inner = factory(*args)
        def iter_batches(self, **kwargs):
            assert kwargs['columns'] == ['traj_id', 'geometry', 'time']
            return self.inner.iter_batches(**kwargs)
    monkeypatch.setattr(views.pq, 'ParquetFile', CheckedParquet)
    assert load(b)['provenance']['samples'] == 4


def test_raw_future_suffix_change_leaves_prefix_features_identical(view_bundle):
    b = view_bundle
    a = load(b)
    frame = b['raw'].copy(deep=True)
    for index in b['indices']['train']:
        gps = np.asarray(frame.at[index, 'geometry']).copy()
        times = np.asarray(frame.at[index, 'time']).copy()
        cut = 4 * len(gps) // 5
        gps[cut:] = [104.2, 30.78]
        times[cut:] += 10000
        frame.at[index, 'geometry'] = gps.tolist()
        frame.at[index, 'time'] = times.tolist()
    refresh_raw(b, frame)
    c = load(b)
    assert a['provenance']['source_sha256'] != c['provenance']['source_sha256']
    for name in views.FEATURE_NAMES:
        np.testing.assert_array_equal(a['features'][name], c['features'][name])
    np.testing.assert_array_equal(a['selected_input_sha256'], c['selected_input_sha256'])


@pytest.mark.parametrize('defect', ['missing_time', 'reversed_time', 'wrong_point_shape'])
def test_invalid_raw_points_fail_without_dropping_or_fabricating_timestamps(view_bundle, defect):
    b = view_bundle
    frame = b['raw'].copy(deep=True)
    if defect == 'missing_time': frame.at[0, 'time'] = None
    elif defect == 'reversed_time': frame.at[0, 'time'] = frame.at[0, 'time'][::-1]
    else: frame.at[0, 'geometry'] = [[104., 30.6, 1.]] * 19
    refresh_raw(b, frame)
    with pytest.raises(ValueError): load(b)


@pytest.mark.parametrize('defect', ['missing_weight', 'nonfinite_weight', 'half_weight', 'wrong_shape'])
def test_authenticated_but_invalid_checkpoint_cannot_be_loaded(view_bundle, defect):
    b = view_bundle
    state = {k: v.clone() for k, v in b['model'].state_dict().items()}
    key = 'rq_pre_quant_linear.weight'
    if defect == 'missing_weight': del state[key]
    elif defect == 'nonfinite_weight': state[key][0, 0] = float('nan')
    elif defect == 'half_weight': state[key] = state[key].half()
    else: state[key] = state[key][:1]
    refresh_checkpoint(b, state)
    with pytest.raises((ValueError, RuntimeError)): load(b)


def test_training_encoder_fingerprint_required_before_checkpoint_deserialization(view_bundle, monkeypatch):
    b = view_bundle
    edit(b['rq'] / 'run.json', lambda r: r['source_sha256'].update(
        {'third_party/htp/model/unet.py': '0' * 64}))
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('Unauthenticated model code'))
    with pytest.raises(ValueError, match='fingerprint'): load(b)


def test_configuration_must_equal_resolved_training_config_not_only_corpus(view_bundle):
    b = view_bundle
    cfg = yaml.safe_load((b['rq'] / 'stage1_config.yaml').read_text())
    cfg['mbr']['min_lon'] -= 1
    (b['rq'] / 'stage1_config.yaml').write_text(yaml.safe_dump(cfg))
    edit(b['corpus'] / 'run.json', lambda r: r.update(config=cfg))
    with pytest.raises(ValueError, match='configuration differs'): load(b)


@pytest.mark.parametrize('defect', ['drop_tail', 'duplicate', 'wrong_id'])
def test_complete_unique_coverage_required_before_return(view_bundle, monkeypatch, defect):
    original = views._view_batches
    def damaged(*args):
        batches = list(original(*args))
        if defect == 'drop_tail': batches = batches[:-1]
        elif defect == 'duplicate': batches.append(batches[-1])
        else:
            v = batches[0][0]
            from dataclasses import replace
            batches[0][0] = replace(v, traj_id=9999)
        yield from batches
    monkeypatch.setattr(views, '_view_batches', damaged)
    with pytest.raises(ValueError, match='coverage|Duplicate|out-of-split'): load(view_bundle)


def test_source_change_during_encoding_fails_final_fingerprint_recheck(view_bundle, monkeypatch):
    original = views.encode_view_patterns
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with (view_bundle['data'] / 'traj.parquet').open('ab') as f: f.write(b'changed')
        return result
    monkeypatch.setattr(views, 'encode_view_patterns', changed)
    with pytest.raises(ValueError, match='fingerprint'): load(view_bundle)


@pytest.mark.parametrize('kwargs', [dict(task='next_road', view='prefix80'),
    dict(task='travel_type', view='full_native'), dict(task='tte', view='prefix80'),
    dict(task='destination', view='odd_points'), dict(task='similarity', view='prefix80'),
    dict(task='destination', view='prefix80', batch_size=0)])
def test_unsupported_task_or_invalid_batch_rejected_before_source_io(tmp_path, kwargs):
    with pytest.raises(ValueError):
        views.load_view_pattern_features(tmp_path / 'missing', 'train', **kwargs)
