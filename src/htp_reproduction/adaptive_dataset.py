"""Fail-Fast physical-rate dataset, static-route Frenet targets, and sparse views.

Strictly separates TRAIN and VAL (never dispatches TEST). Never silently
interpolates or drops invalid/zero-dt timestamps: validation raises ValueError
unless an explicitly audited exclusion manifest is supplied.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Sequence

import numpy as np
import pandas as pd
import shapely
import torch
from torch.utils.data import Dataset

from .common import ROOT, dump_json, sha256

EARTH_RADIUS_M = 6371000.0
OFFSET_SCALE_M = 30.0
STATIC_ROUTE_BINS = 16
RATE_DIM = 6
STATIC_GEOM_DIM = 4
ALLOWED_SPLITS = ("train", "validation")
VALID_STRIDES = (1, 2, 3)
DEFAULT_MAX_INTERVAL_S = 600.0


def city_metric_scale(mid_lat_deg: float) -> np.ndarray:
    """Local equirectangular metre scale [m/deg_lon, m/deg_lat] at city mid-latitude."""
    rad = np.deg2rad(float(mid_lat_deg))
    return (EARTH_RADIUS_M * np.pi / 180.0) * np.array([np.cos(rad), 1.0], dtype=np.float64)


def wrap_angle(delta_rad: np.ndarray) -> np.ndarray:
    """Wrap angular differences into (-pi, pi]."""
    return (delta_rad + np.pi) % (2.0 * np.pi) - np.pi


def validate_strict_trip(
    gps_lonlat: np.ndarray,
    times_s: np.ndarray,
    road_path: np.ndarray,
    num_roads: int,
    *,
    max_interval_s: float | None = DEFAULT_MAX_INTERVAL_S,
    traj_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fail-Fast trip contract: finite coords, >=2 points, strictly positive bounded dt."""
    gps = np.asarray(gps_lonlat, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    path = np.asarray(road_path, dtype=np.int64)
    tag = f"traj_id={traj_id}" if traj_id is not None else "trip"

    if times.ndim != 1 or len(times) < 2:
        raise ValueError(f"{tag}: at least 2 observations required, got shape {times.shape}")
    if gps.shape != (len(times), 2):
        raise ValueError(f"{tag}: gps shape {gps.shape} != ({len(times)}, 2)")
    if not np.isfinite(gps).all() or not np.isfinite(times).all():
        raise ValueError(f"{tag}: non-finite GPS coordinates or timestamps")
    if np.any(np.abs(gps[:, 0]) > 180.0) or np.any(np.abs(gps[:, 1]) > 90.0):
        raise ValueError(f"{tag}: GPS coordinates out of lon/lat bounds")

    dt = np.diff(times)
    if np.any(dt < 0.0):
        raise ValueError(f"{tag}: negative timestamp interval detected (min dt={float(dt.min()):.6f}s)")
    if np.any(dt == 0.0):
        zero_count = int(np.count_nonzero(dt == 0.0))
        raise ValueError(f"{tag}: zero timestamp interval detected ({zero_count} duplicate intervals)")
    if max_interval_s is not None and np.any(dt > float(max_interval_s)):
        raise ValueError(
            f"{tag}: excessive timestamp gap detected (max dt={float(dt.max()):.3f}s > {float(max_interval_s):.3f}s)"
        )

    if path.ndim != 1 or len(path) == 0:
        raise ValueError(f"{tag}: non-empty 1D road path required")
    if np.any(path < 0) or np.any(path >= int(num_roads)):
        raise ValueError(f"{tag}: road IDs out of range [0, {num_roads})")

    return gps, times, path


def compute_point_rates(
    gps_lonlat: np.ndarray,
    times_s: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Compute minimal 6-dim sampling-rate-agnostic physical rate features per point.

    Columns: [speed_mps, sin_heading, cos_heading, angular_rate_rps, dt_s, t_rel_s].
    """
    gps = np.asarray(gps_lonlat, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if gps.ndim != 2 or gps.shape[1] != 2 or len(gps) < 2 or times.shape != (len(gps),):
        raise ValueError("Aligned gps[T,2] and times[T] with T>=2 required")
    dt = np.diff(times)
    if np.any(dt <= 0.0) or not np.isfinite(dt).all():
        raise ValueError("Strictly positive finite dt required for physical rate computation")

    dxy_m = np.diff(gps, axis=0) * scale[None, :]
    dist_m = np.hypot(dxy_m[:, 0], dxy_m[:, 1])
    seg_speed = dist_m / dt

    # Heading angle per interval; carry forward last valid heading on stationary steps.
    seg_heading = np.zeros(len(dt), dtype=np.float64)
    moving = dist_m > 1e-3
    if np.any(moving):
        raw_heading = np.arctan2(dxy_m[:, 1], dxy_m[:, 0])
        first_valid = int(np.flatnonzero(moving)[0])
        last = raw_heading[first_valid]
        for i in range(len(dt)):
            if moving[i]:
                last = raw_heading[i]
            seg_heading[i] = last

    speed = np.empty(len(times), dtype=np.float64)
    speed[0] = seg_speed[0]
    speed[1:] = seg_speed

    heading = np.empty(len(times), dtype=np.float64)
    heading[0] = seg_heading[0]
    heading[1:] = seg_heading

    omega = np.zeros(len(times), dtype=np.float64)
    if len(seg_heading) > 1:
        dtheta = wrap_angle(np.diff(seg_heading))
        omega[2:] = dtheta / dt[1:]

    dt_feat = np.empty(len(times), dtype=np.float64)
    dt_feat[0] = dt[0]
    dt_feat[1:] = dt

    t_rel = times - times[0]
    features = np.stack(
        (speed, np.sin(heading), np.cos(heading), omega, dt_feat, t_rel),
        axis=-1,
    )
    if not np.isfinite(features).all():
        raise ValueError("Non-finite physical rate features produced")
    return features.astype(np.float32)


def downsample_indices(length: int, stride: int) -> np.ndarray:
    """Deterministic stride slicing preserving exact start and end anchors."""
    if stride not in VALID_STRIDES:
        raise ValueError(f"Unsupported stride {stride}; expected one of {VALID_STRIDES}")
    if length < 2:
        raise ValueError(f"Cannot downsample sequence of length {length}")
    idx = np.arange(0, length, stride, dtype=np.int64)
    if idx[-1] != length - 1:
        idx = np.concatenate([idx, np.array([length - 1], dtype=np.int64)])
    return idx


def downsample_view(
    gps_lonlat: np.ndarray,
    times_s: np.ndarray,
    scale: np.ndarray,
    stride: int,
    road_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Construct a clean sparse sampling view and recompute exact physical rates."""
    idx = downsample_indices(len(times_s), stride)
    gps_sub = np.asarray(gps_lonlat, dtype=np.float64)[idx]
    times_sub = np.asarray(times_s, dtype=np.float64)[idx]
    rates_sub = compute_point_rates(gps_sub, times_sub, scale)
    out = dict(
        indices=idx,
        gps_lonlat=gps_sub.astype(np.float32),
        times_s=times_sub.astype(np.float64),
        rates=rates_sub,
    )
    if road_ids is not None:
        out["road_ids"] = np.asarray(road_ids, dtype=np.int64)[idx]
    return out


def build_route_polyline(
    road_path: np.ndarray,
    road_geometries: Sequence[np.ndarray],
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Concatenate road LineStrings into a metric route polyline with cumulative arc length.

    Returns (origin_lonlat[2], vertices_m[V, 2], cum_s_m[V], total_length_m).
    """
    coords_list: list[np.ndarray] = []
    for rid in road_path:
        pts = np.asarray(road_geometries[int(rid)], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError(f"Invalid road geometry for road_id={rid}")
        if coords_list and np.allclose(coords_list[-1][-1], pts[0], atol=1e-9):
            coords_list.append(pts[1:])
        else:
            coords_list.append(pts)
    lonlat = np.concatenate(coords_list, axis=0)
    origin = lonlat[0].copy()
    verts_m = (lonlat - origin[None, :]) * scale[None, :]

    # Remove consecutive zero-length duplicate vertices while keeping >=2 vertices.
    seg_vec = np.diff(verts_m, axis=0)
    seg_len = np.hypot(seg_vec[:, 0], seg_vec[:, 1])
    keep = np.r_[True, seg_len > 1e-6]
    verts_m = verts_m[keep]
    if len(verts_m) < 2:
        raise ValueError("Degenerate zero-length route polyline")

    seg_vec = np.diff(verts_m, axis=0)
    seg_len = np.hypot(seg_vec[:, 0], seg_vec[:, 1])
    cum_s = np.r_[0.0, np.cumsum(seg_len)]
    total_len = float(cum_s[-1])
    if total_len <= 1e-3 or not np.isfinite(total_len):
        raise ValueError(f"Invalid route total length: {total_len}")
    return origin, verts_m, cum_s, total_len


def compute_static_route_summary(
    verts_m: np.ndarray,
    cum_s: np.ndarray,
    total_len: float,
    num_bins: int = STATIC_ROUTE_BINS,
) -> np.ndarray:
    """Purely static road-geometry contour sampled uniformly along arc length s.

    Strictly independent of GPS timestamps or true progress s(t).
    Columns per bin: [log1p(total_len), sin(bearing), cos(bearing), signed_curvature].
    """
    sample_s = np.linspace(0.0, total_len, num_bins, dtype=np.float64)
    seg_idx = np.clip(np.searchsorted(cum_s, sample_s, side="right") - 1, 0, len(verts_m) - 2)
    seg_vec = verts_m[seg_idx + 1] - verts_m[seg_idx]
    bearings = np.arctan2(seg_vec[:, 1], seg_vec[:, 0])
    curvature = np.zeros(num_bins, dtype=np.float64)
    if num_bins > 1:
        step_m = max(total_len / (num_bins - 1), 1.0)
        curvature[1:] = wrap_angle(np.diff(bearings)) / step_m * 100.0
    log_len = np.full(num_bins, np.log1p(total_len), dtype=np.float64)
    summary = np.stack((log_len, np.sin(bearings), np.cos(bearings), curvature), axis=-1)
    return summary.astype(np.float32)


def project_gps_to_route_frenet(
    gps_lonlat: np.ndarray,
    origin: np.ndarray,
    verts_m: np.ndarray,
    cum_s: np.ndarray,
    total_len: float,
    scale: np.ndarray,
) -> np.ndarray:
    """Project GPS points onto route polyline -> normalized Frenet [s/L_total, n/30m]."""
    pts_m = (np.asarray(gps_lonlat, dtype=np.float64) - origin[None, :]) * scale[None, :]
    starts = verts_m[:-1]
    ends = verts_m[1:]
    seg_vec = ends - starts
    seg_len_sq = np.sum(seg_vec * seg_vec, axis=1)
    seg_len = np.sqrt(seg_len_sq)
    tangents = seg_vec / seg_len[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))

    # Vectorized point-to-segment projection: [T, S, 2]
    diff = pts_m[:, None, :] - starts[None, :, :]
    proj_frac = np.clip(np.einsum("tsd,sd->ts", diff, seg_vec) / seg_len_sq[None, :], 0.0, 1.0)
    closest = starts[None, :, :] + proj_frac[:, :, None] * seg_vec[None, :, :]
    err_vec = pts_m[:, None, :] - closest
    dist_sq = np.sum(err_vec * err_vec, axis=2)

    best_seg = np.argmin(dist_sq, axis=1)
    rows = np.arange(len(pts_m))
    best_frac = proj_frac[rows, best_seg]
    s_m = cum_s[best_seg] + best_frac * seg_len[best_seg]
    offset_vec = err_vec[rows, best_seg]
    n_m = np.einsum("td,td->t", offset_vec, normals[best_seg])

    s_norm = np.clip(s_m / total_len, 0.0, 1.0)
    n_norm = n_m / OFFSET_SCALE_M
    return np.stack((s_norm, n_norm), axis=-1).astype(np.float32)


def frenet_to_lonlat(
    frenet_norm: np.ndarray,
    origin: np.ndarray,
    verts_m: np.ndarray,
    cum_s: np.ndarray,
    total_len: float,
    scale: np.ndarray,
) -> np.ndarray:
    """Invert normalized Frenet [s/L_total, n/30m] back to (lon, lat)."""
    arr = np.asarray(frenet_norm, dtype=np.float64)
    s_m = np.clip(arr[:, 0], 0.0, 1.0) * total_len
    n_m = arr[:, 1] * OFFSET_SCALE_M

    seg_idx = np.clip(np.searchsorted(cum_s, s_m, side="right") - 1, 0, len(verts_m) - 2)
    seg_vec = verts_m[seg_idx + 1] - verts_m[seg_idx]
    seg_len = np.hypot(seg_vec[:, 0], seg_vec[:, 1])
    tangents = seg_vec / seg_len[:, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))

    local_s = np.clip(s_m - cum_s[seg_idx], 0.0, seg_len)
    base_m = verts_m[seg_idx] + local_s[:, None] * tangents
    pts_m = base_m + n_m[:, None] * normals
    return pts_m / scale[None, :] + origin[None, :]


def load_road_geometries(road_csv: Path) -> list[np.ndarray]:
    """Load directed road LineString coordinates from rn/edge_info.csv."""
    df = pd.read_csv(road_csv)
    geoms: list[np.ndarray] = []
    for wkt in df["geometry"]:
        geom = shapely.from_wkt(wkt)
        coords = np.asarray(geom.coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2:
            raise ValueError("Invalid road LineString in edge_info.csv")
        geoms.append(coords)
    return geoms


def audit_records(
    records: Sequence[dict[str, Any]],
    num_roads: int,
    *,
    max_interval_s: float | None = DEFAULT_MAX_INTERVAL_S,
    max_bad_ids: int = 50,
) -> dict[str, Any]:
    """Read-only Fail-Fast audit over prepared records (never modifies data)."""
    counts = dict(
        total_trips=len(records),
        valid_trips=0,
        short_trips=0,
        invalid_coord_trips=0,
        negative_dt_trips=0,
        zero_dt_trips=0,
        excessive_dt_trips=0,
        invalid_road_trips=0,
        other_errors=0,
    )
    bad_examples: list[dict[str, Any]] = []
    for rec in records:
        tid = int(rec.get("traj_id", -1))
        try:
            validate_strict_trip(
                rec["gps_seq"],
                rec["time_seq"],
                rec["path"],
                num_roads,
                max_interval_s=max_interval_s,
                traj_id=tid,
            )
            counts["valid_trips"] += 1
        except ValueError as exc:
            msg = str(exc)
            if "at least 2" in msg:
                counts["short_trips"] += 1
            elif "negative timestamp" in msg:
                counts["negative_dt_trips"] += 1
            elif "zero timestamp" in msg:
                counts["zero_dt_trips"] += 1
            elif "excessive timestamp gap" in msg:
                counts["excessive_dt_trips"] += 1
            elif "road IDs" in msg or "road path" in msg:
                counts["invalid_road_trips"] += 1
            elif "GPS" in msg or "non-finite" in msg:
                counts["invalid_coord_trips"] += 1
            else:
                counts["other_errors"] += 1
            if len(bad_examples) < max_bad_ids:
                bad_examples.append(dict(traj_id=tid, reason=msg))
    counts["invalid_trips"] = counts["total_trips"] - counts["valid_trips"]
    counts["invalid_fraction"] = (
        counts["invalid_trips"] / counts["total_trips"] if counts["total_trips"] else 0.0
    )
    return dict(max_interval_s=max_interval_s, summary=counts, bad_examples=bad_examples)


def load_exclusion_ids(path: Path | None) -> set[int]:
    """Load explicitly approved exclusion traj_ids (empty if not supplied)."""
    if path is None:
        return set()
    payload = json.loads(Path(path).read_text())
    ids = payload["exclude_traj_ids"] if isinstance(payload, dict) else payload
    return {int(x) for x in ids}


def build_split_cache(
    records: Sequence[dict[str, Any]],
    road_geometries: Sequence[np.ndarray],
    scale: np.ndarray,
    out_dir: Path,
    *,
    occurrences: Sequence[np.ndarray] | None = None,
    exclude_ids: set[int] | None = None,
    fit_stats: dict[str, list[float]] | None = None,
    max_interval_s: float | None = DEFAULT_MAX_INTERVAL_S,
) -> dict[str, Any]:
    """Build memory-mapped arrays for one split; raises immediately on unexcluded invalid trips."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = exclude_ids or set()
    num_roads = len(road_geometries)

    gps_chunks: list[np.ndarray] = []
    time_chunks: list[np.ndarray] = []
    rate_chunks: list[np.ndarray] = []
    frenet_chunks: list[np.ndarray] = []
    road_point_chunks: list[np.ndarray] = []
    occ_point_chunks: list[np.ndarray] = []
    path_chunks: list[np.ndarray] = []
    static_geom_list: list[np.ndarray] = []

    traj_ids: list[int] = []
    type_labels: list[int] = []
    eta_cut_idx: list[int] = []
    eta_rem_s: list[float] = []
    total_len_m: list[float] = []
    offsets = [0]
    path_offsets = [0]

    for idx, rec in enumerate(records):
        tid = int(rec["traj_id"])
        if tid in excluded:
            continue
        gps, times, path = validate_strict_trip(
            rec["gps_seq"],
            rec["time_seq"],
            rec["path"],
            num_roads,
            max_interval_s=max_interval_s,
            traj_id=tid,
        )
        rates = compute_point_rates(gps, times, scale)
        origin, verts_m, cum_s, total_len = build_route_polyline(path, road_geometries, scale)
        static_geom = compute_static_route_summary(verts_m, cum_s, total_len)
        frenet = project_gps_to_route_frenet(gps, origin, verts_m, cum_s, total_len, scale)

        if occurrences is not None:
            occ = np.asarray(occurrences[idx], dtype=np.int64)
            if occ.shape != (len(times),) or np.any(occ < 0) or np.any(occ >= len(path)):
                raise ValueError(f"traj_id={tid}: misaligned occurrence array")
            point_occ = occ
            point_roads = path[occ]
        else:
            # Derive per-point monotonic road occurrence directly from Frenet s_m along the road path
            # so V3-RoadBound works out of the box without requiring external Stage-2 alignment caches.
            road_lens = np.array(
                [
                    float(
                        np.hypot(
                            *np.diff(np.asarray(road_geometries[int(rid)], dtype=np.float64) * scale[None, :], axis=0).T
                        ).sum()
                    )
                    for rid in path
                ],
                dtype=np.float64,
            )
            road_ends = np.cumsum(road_lens)
            s_m = np.clip(frenet[:, 0].astype(np.float64), 0.0, 1.0) * total_len
            point_occ = np.clip(np.searchsorted(road_ends, s_m, side="right"), 0, len(path) - 1).astype(np.int64)
            point_occ = np.maximum.accumulate(point_occ)
            point_roads = path[point_occ]

        if len(times) < 3:
            cut = 2
            rem_s = -1.0
        else:
            cut = max(2, int(np.floor(0.3 * len(times))))
            if cut >= len(times):
                cut = len(times) - 1
            rem_s = float(times[-1] - times[cut - 1])
            if rem_s <= 0.0:
                raise ValueError(f"traj_id={tid}: non-positive ETA remaining duration {rem_s}")

        gps_chunks.append(gps.astype(np.float32))
        time_chunks.append(times.astype(np.float64))
        rate_chunks.append(rates)
        frenet_chunks.append(frenet)
        road_point_chunks.append(point_roads)
        occ_point_chunks.append(point_occ)
        path_chunks.append(path)
        static_geom_list.append(static_geom)

        traj_ids.append(tid)
        type_labels.append(int(rec.get("flag", -1)))
        eta_cut_idx.append(cut)
        eta_rem_s.append(rem_s)
        total_len_m.append(total_len)
        offsets.append(offsets[-1] + len(times))
        path_offsets.append(path_offsets[-1] + len(path))

    if not traj_ids:
        raise ValueError("No valid trips remaining to build cache")

    rates_all = np.concatenate(rate_chunks, axis=0)
    if fit_stats is None:
        mean = rates_all.mean(axis=0, dtype=np.float64)
        std = rates_all.std(axis=0, dtype=np.float64)
        std = np.where(std < 1e-6, 1.0, std)
        stats = dict(mean=mean.tolist(), std=std.tolist())
    else:
        stats = fit_stats

    np.save(out_dir / "gps_lonlat.npy", np.concatenate(gps_chunks, axis=0))
    np.save(out_dir / "times_s.npy", np.concatenate(time_chunks, axis=0))
    np.save(out_dir / "rates.npy", rates_all)
    np.save(out_dir / "frenet.npy", np.concatenate(frenet_chunks, axis=0))
    np.save(out_dir / "point_road_ids.npy", np.concatenate(road_point_chunks, axis=0))
    np.save(out_dir / "point_occ_ids.npy", np.concatenate(occ_point_chunks, axis=0))
    np.save(out_dir / "route_paths.npy", np.concatenate(path_chunks, axis=0))
    np.save(out_dir / "static_geom.npy", np.stack(static_geom_list, axis=0))
    np.save(out_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(out_dir / "path_offsets.npy", np.asarray(path_offsets, dtype=np.int64))
    np.save(out_dir / "traj_ids.npy", np.asarray(traj_ids, dtype=np.int64))
    np.save(out_dir / "type_labels.npy", np.asarray(type_labels, dtype=np.int64))
    np.save(out_dir / "eta_cut_idx.npy", np.asarray(eta_cut_idx, dtype=np.int64))
    np.save(out_dir / "eta_rem_s.npy", np.asarray(eta_rem_s, dtype=np.float32))
    np.save(out_dir / "total_len_m.npy", np.asarray(total_len_m, dtype=np.float32))

    meta = dict(
        trips=len(traj_ids),
        points=int(offsets[-1]),
        excluded_trips=len(records) - len(traj_ids),
        max_interval_s=max_interval_s,
        rate_stats=stats,
        scale=np.asarray(scale, dtype=np.float64).tolist(),
        static_route_bins=STATIC_ROUTE_BINS,
        offset_scale_m=OFFSET_SCALE_M,
        occurrence_source="alignment_cache" if occurrences is not None else "frenet_polyline_monotonic",
    )
    dump_json(out_dir / "meta.json", meta)
    return meta


@dataclass
class AdaptiveSample:
    traj_id: int
    rates_in: np.ndarray
    times_in: np.ndarray
    road_ids_in: np.ndarray
    times_dense: np.ndarray
    frenet_dense: np.ndarray
    static_geom: np.ndarray
    total_len_m: float
    stride: int
    type_label: int
    eta_cut_idx: int
    eta_rem_s: float


class AdaptiveTrajectoryDataset(Dataset):
    """Memory-mapped dataset serving 1x/2x/3x sparse inputs paired with 1x dense targets."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        stride_probs: tuple[float, float, float] | None = (0.5, 0.25, 0.25),
        fixed_stride: int | None = None,
        seed: int = 42,
        prefix_for_eta: bool = False,
    ) -> None:
        self.root = Path(cache_dir)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.scale = np.asarray(self.meta["scale"], dtype=np.float64)
        self.mean = np.asarray(self.meta["rate_stats"]["mean"], dtype=np.float32)
        self.std = np.asarray(self.meta["rate_stats"]["std"], dtype=np.float32)

        self.gps = np.load(self.root / "gps_lonlat.npy", mmap_mode="r")
        self.times = np.load(self.root / "times_s.npy", mmap_mode="r")
        self.rates = np.load(self.root / "rates.npy", mmap_mode="r")
        self.frenet = np.load(self.root / "frenet.npy", mmap_mode="r")
        occ_path = self.root / "point_occ_ids.npy"
        self.point_occ = (
            np.load(occ_path, mmap_mode="r")
            if occ_path.exists()
            else np.load(self.root / "point_road_ids.npy", mmap_mode="r")
        )
        self.static_geom = np.load(self.root / "static_geom.npy", mmap_mode="r")
        self.offsets = np.load(self.root / "offsets.npy", mmap_mode="r")
        self.traj_ids = np.load(self.root / "traj_ids.npy", mmap_mode="r")
        self.type_labels = np.load(self.root / "type_labels.npy", mmap_mode="r")
        self.eta_cut_idx = np.load(self.root / "eta_cut_idx.npy", mmap_mode="r")
        self.eta_rem_s = np.load(self.root / "eta_rem_s.npy", mmap_mode="r")
        self.total_len_m = np.load(self.root / "total_len_m.npy", mmap_mode="r")

        if fixed_stride is not None and fixed_stride not in VALID_STRIDES:
            raise ValueError(f"Invalid fixed_stride={fixed_stride}")
        self.fixed_stride = fixed_stride
        self.stride_probs = stride_probs
        self.seed = int(seed)
        self.epoch = 0
        self.prefix_for_eta = prefix_for_eta
        self.mask_middle_frac = 0.0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_mask_middle_frac(self, frac: float) -> None:
        if not (0.0 <= float(frac) < 0.8):
            raise ValueError("mask_middle_frac must lie in [0, 0.8)")
        self.mask_middle_frac = float(frac)

    def __len__(self) -> int:
        return len(self.traj_ids)

    def _pick_stride(self, index: int) -> int:
        if self.fixed_stride is not None:
            return self.fixed_stride
        assert self.stride_probs is not None
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        return int(rng.choice(VALID_STRIDES, p=self.stride_probs))

    def _normalize_rates(self, raw_rates: np.ndarray) -> np.ndarray:
        return ((raw_rates - self.mean[None, :]) / self.std[None, :]).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        a, b = int(self.offsets[index]), int(self.offsets[index + 1])
        if self.prefix_for_eta:
            b = a + int(self.eta_cut_idx[index])

        gps_dense = np.array(self.gps[a:b], dtype=np.float64)
        times_dense = np.array(self.times[a:b], dtype=np.float64)
        frenet_dense = np.array(self.frenet[a:b], dtype=np.float32)
        occ_dense = np.array(self.point_occ[a:b], dtype=np.int64)

        stride = self._pick_stride(index)
        if self.mask_middle_frac > 0.0:
            # Leak-free random 30% interior contiguous drop: recompute rates strictly from kept points!
            n = len(times_dense)
            drop_len = max(1, int(round(self.mask_middle_frac * n)))
            if n - drop_len >= 2 and n > 4:
                rng = np.random.default_rng(self.seed + 9_999_991 + int(self.traj_ids[index]))
                max_start = max(1, n - drop_len - 1)
                start = int(rng.integers(1, max_start + 1))
                end = min(n - 1, start + drop_len)
                keep = np.concatenate([np.arange(0, start), np.arange(end, n)])
            else:
                keep = np.arange(n)
            gps_in = gps_dense[keep]
            times_abs_in = times_dense[keep]
            rates_raw = compute_point_rates(gps_in, times_abs_in, self.scale)
            times_in = times_abs_in - times_dense[0]
            roads_in = occ_dense[keep]
        elif stride == 1 and not self.prefix_for_eta:
            rates_raw = np.array(self.rates[a:b], dtype=np.float32)
            times_in = times_dense - times_dense[0]
            roads_in = occ_dense
        else:
            view = downsample_view(gps_dense, times_dense, self.scale, stride, road_ids=occ_dense)
            rates_raw = view["rates"]
            times_in = view["times_s"] - times_dense[0]
            roads_in = view["road_ids"]

        return dict(
            traj_id=int(self.traj_ids[index]),
            rates_in=self._normalize_rates(rates_raw),
            times_in=times_in.astype(np.float32),
            road_ids_in=roads_in.astype(np.int64),
            times_dense=(times_dense - times_dense[0]).astype(np.float32),
            frenet_dense=frenet_dense,
            static_geom=np.array(self.static_geom[index], dtype=np.float32),
            total_len_m=float(self.total_len_m[index]),
            stride=stride,
            type_label=int(self.type_labels[index]),
            eta_cut_idx=int(self.eta_cut_idx[index]),
            eta_rem_s=float(self.eta_rem_s[index]),
        )


def collate_adaptive_batch(items: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length sparse input views and 1x dense supervision targets."""
    bsz = len(items)
    max_in = max(len(x["times_in"]) for x in items)
    max_out = max(len(x["times_dense"]) for x in items)

    rates_in = torch.zeros((bsz, max_in, RATE_DIM), dtype=torch.float32)
    times_in = torch.zeros((bsz, max_in), dtype=torch.float32)
    road_ids_in = torch.full((bsz, max_in), -1, dtype=torch.long)
    mask_in = torch.zeros((bsz, max_in), dtype=torch.bool)

    times_dense = torch.zeros((bsz, max_out), dtype=torch.float32)
    frenet_dense = torch.zeros((bsz, max_out, 2), dtype=torch.float32)
    mask_dense = torch.zeros((bsz, max_out), dtype=torch.bool)

    static_geom = torch.zeros((bsz, STATIC_ROUTE_BINS, STATIC_GEOM_DIM), dtype=torch.float32)
    traj_ids = torch.zeros(bsz, dtype=torch.long)
    strides = torch.zeros(bsz, dtype=torch.long)
    type_labels = torch.zeros(bsz, dtype=torch.long)
    eta_rem_s = torch.zeros(bsz, dtype=torch.float32)
    total_len_m = torch.zeros(bsz, dtype=torch.float32)

    for i, item in enumerate(items):
        nin = len(item["times_in"])
        nout = len(item["times_dense"])
        rates_in[i, :nin] = torch.from_numpy(item["rates_in"])
        times_in[i, :nin] = torch.from_numpy(item["times_in"])
        road_ids_in[i, :nin] = torch.from_numpy(item["road_ids_in"])
        mask_in[i, :nin] = True

        times_dense[i, :nout] = torch.from_numpy(item["times_dense"])
        frenet_dense[i, :nout] = torch.from_numpy(item["frenet_dense"])
        mask_dense[i, :nout] = True

        static_geom[i] = torch.from_numpy(item["static_geom"])
        traj_ids[i] = item["traj_id"]
        strides[i] = item["stride"]
        type_labels[i] = item["type_label"]
        eta_rem_s[i] = item["eta_rem_s"]
        total_len_m[i] = item["total_len_m"]

    return dict(
        traj_ids=traj_ids,
        rates_in=rates_in,
        times_in=times_in,
        road_ids_in=road_ids_in,
        mask_in=mask_in,
        times_dense=times_dense,
        frenet_dense=frenet_dense,
        mask_dense=mask_dense,
        static_geom=static_geom,
        strides=strides,
        type_labels=type_labels,
        eta_rem_s=eta_rem_s,
        total_len_m=total_len_m,
    )


def _load_prepared_split(data_dir: Path, split: str) -> list[dict[str, Any]]:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Split {split!r} forbidden; only {ALLOWED_SPLITS} allowed")
    pkl_path = data_dir / f"processed_{split}_traj.pkl"
    with pkl_path.open("rb") as f:
        return pickle.load(f)


def _load_city_scale(data_dir: Path) -> np.ndarray:
    run_meta = json.loads((data_dir / "run.json").read_text())
    mbr = run_meta.get("mbr") or run_meta.get("cfg", {}).get("mbr")
    if mbr is None:
        # Fallback to road geometry median latitude if run.json omits mbr
        roads = pd.read_csv(data_dir / "rn/edge_info.csv")
        lats = [shapely.from_wkt(w).centroid.y for w in roads["geometry"].iloc[:256]]
        return city_metric_scale(float(np.median(lats)))
    return city_metric_scale(0.5 * (float(mbr["min_lat"]) + float(mbr["max_lat"])))


def _load_alignment_occurrences(
    cache_path: Path, split: str, policy: str = "earliest"
) -> list[np.ndarray]:
    from .stage2_native_data import NativeStage2Dataset

    ds = NativeStage2Dataset(cache_path, split, view="full_native", ambiguity_policy=policy)
    return [np.asarray(ds[i]["occurrence"], dtype=np.int64) for i in range(len(ds))]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("porto", "chengdu"), required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--alignment-cache", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--exclude-traj-ids", type=Path, default=None)
    parser.add_argument("--max-interval-s", type=float, default=DEFAULT_MAX_INTERVAL_S)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--build-cache", action="store_true")
    args = parser.parse_args(argv)

    data_dir = args.data_dir or (ROOT / "artifacts/data_v2" / args.city)
    out_root = args.output_dir or (ROOT / "artifacts/adaptive_cache" / args.city)
    road_geoms = load_road_geometries(data_dir / "rn/edge_info.csv")

    if args.audit_only:
        report: dict[str, Any] = dict(
            city=args.city,
            data_dir=str(data_dir),
            max_interval_s=args.max_interval_s,
            audited_utc=datetime.now(timezone.utc).isoformat(),
            splits={},
        )
        for split in ALLOWED_SPLITS:
            records = _load_prepared_split(data_dir, split)
            report["splits"][split] = audit_records(records, len(road_geoms), max_interval_s=args.max_interval_s)
        dump_json(out_root / "audit_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    scale = _load_city_scale(data_dir)
    exclude_ids = load_exclusion_ids(args.exclude_traj_ids)
    train_stats = None
    manifest: dict[str, Any] = dict(
        city=args.city,
        data_dir=str(data_dir),
        max_interval_s=args.max_interval_s,
        built_utc=datetime.now(timezone.utc).isoformat(),
        exclude_manifest=str(args.exclude_traj_ids) if args.exclude_traj_ids else None,
        exclude_manifest_sha256=sha256(args.exclude_traj_ids) if args.exclude_traj_ids else None,
        splits={},
    )
    for split in ALLOWED_SPLITS:
        records = _load_prepared_split(data_dir, split)
        occs = (
            _load_alignment_occurrences(args.alignment_cache, split)
            if args.alignment_cache is not None
            else None
        )
        meta = build_split_cache(
            records,
            road_geoms,
            scale,
            out_root / split,
            occurrences=occs,
            exclude_ids=exclude_ids,
            fit_stats=train_stats,
            max_interval_s=args.max_interval_s,
        )
        if split == "train":
            train_stats = meta["rate_stats"]
        manifest["splits"][split] = meta
    dump_json(out_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
