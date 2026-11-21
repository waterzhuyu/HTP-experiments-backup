"""Check aligned cache reads and all four new heads against real metrics."""
import json
import numpy as np
import pandas as pd
import pytest
import torch

from htp_reproduction.common import sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage3_e_detail_pilot10_cache import read_split
from htp_reproduction.stage3_e_detail_pilot10_heads import FlowHead, LocalHead, flow_batch
from htp_reproduction.stage3_e_detail_pilot10_train import paired_gates, run_head


def tiny_arrays():
    offsets = np.array([0, 3, 6])
    east = np.arange(6) * .0001 + 104.
    north = np.full(6, 30.6)
    centers = np.column_stack((east, north))
    local = np.column_stack((np.zeros(6), [1, 2, 1, -1, -2, -1])).astype('float32')
    scale = np.array([95700., 111000.])
    values = dict(hidden=np.ones((6, 4), dtype=np.float32), target_local_m=local,
        pred_basis=np.broadcast_to(np.eye(2, dtype=np.float32), (6, 2, 2)),
        baseline_offset_m=np.zeros((6, 2), dtype=np.float32), center_lonlat=centers,
        reference_lonlat=centers + local / scale, timestamps_s=np.tile([0., 10., 20.], 2),
        pred_road_id=np.zeros(6, dtype=np.int32), ref_road_id=np.zeros(6, dtype=np.int32),
        gap_ratio=np.ones(6, dtype=np.float32), reset=np.array([True, False, False] * 2))
    return values, offsets, scale


def test_split_uses_all_canonical_ids_and_checks_bytes(tmp_path):
    arrays, offsets, _ = tiny_arrays()
    folder = tmp_path / 'validation'
    folder.mkdir()
    name = folder / 'chunk_000000.npz'
    ids = np.array([9, 23])
    np.savez(name, traj_ids=ids, offsets=offsets, **arrays)
    meta = dict(status='completed', trips=2, points=6, resets=2,
        shards=[dict(path=str(name), sha256=sha256(name), trips=2, points=6)])
    values, order = read_split(tmp_path, meta, 'validation', ids, 4, 1, Evidence())
    np.testing.assert_array_equal(order, offsets)
    np.testing.assert_array_equal(values['reference_lonlat'], arrays['reference_lonlat'])
    with pytest.raises(ValueError, match='canonical trip order'):
        read_split(tmp_path, meta, 'validation', ids[::-1], 4, 1, Evidence())
    with name.open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError, match='fingerprint'):
        read_split(tmp_path, meta, 'validation', ids, 4, 1, Evidence())


def test_ar1_is_normalized_and_does_not_cross_reset():
    trunk = torch.nn.Linear(4, 16).state_dict()
    gaussian, ar = LocalHead('gaussian', trunk), LocalHead('ar1', trunk)
    x = torch.ones(3, 4)
    gap = torch.tensor([1., 2., 1.])
    reset = torch.tensor([True, False, True])
    torch.testing.assert_close(ar.coefficients(gap, reset)[:, 0], torch.tensor([0., .01, 0.]))
    y = torch.ones((3, 2))
    assert torch.isfinite(ar.loss(x, y, gap, reset))
    mu, sigma = ar(x)
    a = ar.sample(mu, sigma, gap, reset, torch.Generator().manual_seed(7))
    b = gaussian.sample(mu, sigma, gap, reset, torch.Generator().manual_seed(7))
    torch.testing.assert_close(a[reset], b[reset])
    assert not torch.equal(a[~reset], b[~reset])


def test_flow_masks_and_preserves_flat_sequence_order():
    model = FlowHead(4)
    torch.nn.init.normal_(model.output.weight)
    values = torch.arange(20).view(5, 4).float()
    features, target, mask = flow_batch(values, values[:, :2], torch.tensor([1, 0, 0, 1, 0]).bool())
    torch.testing.assert_close(features[mask], values)
    t = torch.tensor([.2, .7])
    result = model.velocity(features, target, t, mask)
    features[~mask] = 999.
    target[~mask] = -999.
    torch.testing.assert_close(model.velocity(features, target, t, mask), result)
    assert not torch.count_nonzero(result[~mask])


def test_all_heads_use_real_gps_metrics_and_write_complete_runs(tmp_path, monkeypatch):
    monkeypatch.setattr('htp_reproduction.stage3_e_detail_pilot10_train.EPOCHS', 1)
    arrays, offsets, scale = tiny_arrays()
    data = dict(train=(arrays, offsets), validation=(arrays, offsets))
    trunk = torch.nn.Linear(4, 16).state_dict()
    # Use upstream metric code and enough static roads for top-100 comparisons.
    roads = pd.DataFrame(dict(geometry=['LINESTRING (104 30.6, 104.01 30.6)'] * 101,
                              road_type=['test'] * 101))
    results = {}
    for kind in ('regression', 'gaussian', 'ar1', 'flow'):
        folder = tmp_path / kind
        results[kind] = run_head(kind, folder, data, trunk, roads, scale, dict(city='chengdu'))
        record = json.loads((folder / 'run.json').read_text())
        assert record['status'] == 'completed'
        assert record['optimizer_steps'] == 1
        assert len(record['output_sha256']) == 4
        assert results[kind]['proposed']['acf_generated']['1']['pairs'] == 4
    assert 'flow_vs_ar1' in paired_gates(results)
