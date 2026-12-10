"""Unit tests for Fail-Fast physical-rate dataset, Frenet projection, and sparse views."""
from __future__ import annotations

import numpy as np
import pytest

from htp_reproduction.adaptive_dataset import (
    AdaptiveTrajectoryDataset,
    OFFSET_SCALE_M,
    STATIC_GEOM_DIM,
    STATIC_ROUTE_BINS,
    audit_records,
    build_route_polyline,
    build_split_cache,
    city_metric_scale,
    collate_adaptive_batch,
    compute_point_rates,
    compute_static_route_summary,
    downsample_view,
    frenet_to_lonlat,
    project_gps_to_route_frenet,
    validate_strict_trip,
)


def _synthetic_roads() -> list[np.ndarray]:
    # 3 connected straight/turning segments near Porto lat ~ 41.15
    return [
        np.array([[-8.620, 41.150], [-8.615, 41.150]], dtype=np.float64),
        np.array([[-8.615, 41.150], [-8.615, 41.155]], dtype=np.float64),
        np.array([[-8.615, 41.155], [-8.610, 41.155]], dtype=np.float64),
    ]


def _synthetic_trip(num_points: int = 12, dt_s: float = 15.0, traj_id: int = 1) -> dict:
    t = np.arange(num_points, dtype=np.float64) * dt_s + 1_700_000_000.0
    # Smoothly move along road 0 then road 1 with small lateral wobble
    half = num_points // 2
    lon0 = np.linspace(-8.620, -8.615, half, endpoint=False)
    lat0 = np.full(half, 41.150) + np.linspace(0.0, 2e-5, half)
    lon1 = np.full(num_points - half, -8.615) - np.linspace(0.0, 2e-5, num_points - half)
    lat1 = np.linspace(41.150, 41.155, num_points - half)
    gps = np.column_stack((np.concatenate([lon0, lon1]), np.concatenate([lat0, lat1])))
    return dict(traj_id=traj_id, gps_seq=gps, time_seq=t, path=[0, 1], flag=traj_id % 2)


def test_fail_fast_rejects_zero_and_negative_intervals() -> None:
    trip = _synthetic_trip(8)
    validate_strict_trip(trip["gps_seq"], trip["time_seq"], trip["path"], num_roads=3, traj_id=1)

    bad_zero = trip["time_seq"].copy()
    bad_zero[4] = bad_zero[3]
    with pytest.raises(ValueError, match="zero timestamp interval"):
        validate_strict_trip(trip["gps_seq"], bad_zero, trip["path"], num_roads=3, traj_id=2)

    bad_neg = trip["time_seq"].copy()
    bad_neg[4] = bad_neg[3] - 1.0
    with pytest.raises(ValueError, match="negative timestamp interval"):
        validate_strict_trip(trip["gps_seq"], bad_neg, trip["path"], num_roads=3, traj_id=3)

    bad_gap = trip["time_seq"].copy()
    bad_gap[5:] += 1000.0
    with pytest.raises(ValueError, match="excessive timestamp gap"):
        validate_strict_trip(trip["gps_seq"], bad_gap, trip["path"], num_roads=3, max_interval_s=600.0, traj_id=4)


def test_audit_reports_invalid_trips_without_silent_drop() -> None:
    good = _synthetic_trip(8, traj_id=10)
    bad = _synthetic_trip(8, traj_id=11)
    bad["time_seq"] = bad["time_seq"].copy()
    bad["time_seq"][2] = bad["time_seq"][1]
    report = audit_records([good, bad], num_roads=3)
    assert report["summary"]["valid_trips"] == 1
    assert report["summary"]["zero_dt_trips"] == 1
    assert report["bad_examples"][0]["traj_id"] == 11


def test_physical_rates_invariant_under_uniform_downsampling() -> None:
    scale = city_metric_scale(41.15)
    # Constant-velocity straight-line motion
    t = np.arange(13, dtype=np.float64) * 10.0
    lon = -8.620 + (10.0 * t) / scale[0]  # exactly 10 m/s eastward
    lat = np.full_like(lon, 41.150)
    gps = np.column_stack((lon, lat))

    r1 = compute_point_rates(gps, t, scale)
    v2 = downsample_view(gps, t, scale, stride=2)
    v3 = downsample_view(gps, t, scale, stride=3)

    assert np.allclose(r1[:, 0], 10.0, atol=1e-4)
    assert np.allclose(v2["rates"][:, 0], 10.0, atol=1e-4)
    assert np.allclose(v3["rates"][:, 0], 10.0, atol=1e-4)
    assert v2["indices"][0] == 0 and v2["indices"][-1] == len(t) - 1
    assert v3["indices"][0] == 0 and v3["indices"][-1] == len(t) - 1


def test_frenet_projection_roundtrip_and_static_summary() -> None:
    roads = _synthetic_roads()
    scale = city_metric_scale(41.15)
    trip = _synthetic_trip(12)
    origin, verts_m, cum_s, total_len = build_route_polyline(np.array([0, 1]), roads, scale)
    static_geom = compute_static_route_summary(verts_m, cum_s, total_len)
    assert static_geom.shape == (STATIC_ROUTE_BINS, STATIC_GEOM_DIM)

    frenet = project_gps_to_route_frenet(trip["gps_seq"], origin, verts_m, cum_s, total_len, scale)
    reconstructed = frenet_to_lonlat(frenet, origin, verts_m, cum_s, total_len, scale)
    err_m = np.linalg.norm((reconstructed - trip["gps_seq"]) * scale[None, :], axis=1)
    assert float(err_m.max()) < 1.0  # < 1 metre roundtrip error on smooth polyline
    assert float(np.abs(frenet[:, 1]).max() * OFFSET_SCALE_M) < 10.0


def test_cache_dataset_and_collate(tmp_path) -> None:
    roads = _synthetic_roads()
    scale = city_metric_scale(41.15)
    trips = [_synthetic_trip(12, traj_id=i) for i in range(1, 5)]

    # Build without external occurrences: monotonic Frenet occurrence IDs must still support V3-RoadBound.
    meta = build_split_cache(trips, roads, scale, tmp_path / "train", occurrences=None)
    assert meta["trips"] == 4
    assert meta["occurrence_source"] == "frenet_polyline_monotonic"
    ds = AdaptiveTrajectoryDataset(tmp_path / "train", fixed_stride=2)
    batch = collate_adaptive_batch([ds[0], ds[1]])
    assert batch["rates_in"].shape[0] == 2
    assert batch["rates_in"].shape[2] == 6
    assert batch["frenet_dense"].shape[2] == 2
    assert bool(batch["mask_in"].any()) and bool(batch["mask_dense"].any())
    assert int(batch["strides"][0].item()) == 2
    assert bool((batch["road_ids_in"][batch["mask_in"]] >= 0).all())

    # Leak-free random 30% interior mask: recomputed dt across the gap must exceed base 15s cadence.
    ds_mask = AdaptiveTrajectoryDataset(tmp_path / "train", fixed_stride=1)
    ds_mask.set_mask_middle_frac(0.30)
    item = ds_mask[0]
    assert len(item["times_in"]) < len(item["times_dense"])
    max_dt_in = float(np.max(np.diff(item["times_in"])))
    assert max_dt_in > 15.0
    raw_dt_col = item["rates_in"][:, 4] * ds_mask.std[4] + ds_mask.mean[4]
    assert float(raw_dt_col.max()) >= max_dt_in - 1e-3
