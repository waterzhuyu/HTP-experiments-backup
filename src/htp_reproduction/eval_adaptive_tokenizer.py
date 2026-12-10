"""Three-axis evaluation suite for Adaptive FSQ-Flow Tokenizers (Spec v2.0 compliant).

Axis 1: Intrinsic codebook health, token compression rate, cross-sampling stability (1x vs 2x/3x),
        and binary-search gamma calibration for strict iso-token budget matching + Pareto curves.
Axis 2: Physical reconstruction & leak-free sparse/masked completion fidelity via Flow Matching ODE
        (pure discrete predicted durations by default; along-road speed W1 & stop-event duration W1).
Axis 3: Understanding probes (ETA regression with shared static route length + trip type Macro-F1)
        over frozen discrete z_q, same-checkpoint pre-quant u_cont, and optional HTP-RQ lower bound.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .adaptive_dataset import (
    AdaptiveTrajectoryDataset,
    OFFSET_SCALE_M,
    build_route_polyline,
    collate_adaptive_batch,
    frenet_to_lonlat,
    load_road_geometries,
)
from .adaptive_flow_decoder import align_segments_to_queries
from .adaptive_tokenizer import SimilarityMergeSegmenter
from .common import ROOT, dump_json
from .train_adaptive_tokenizer import build_model_from_config, codebook_health, set_all_seeds


def js_divergence(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    pa = counts_a.astype(np.float64)
    pb = counts_b.astype(np.float64)
    if pa.sum() <= 0 or pb.sum() <= 0:
        return 1.0
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    m = 0.5 * (pa + pb)

    def _kl(p: np.ndarray, q: np.ndarray) -> float:
        nz = p > 0
        return float(np.sum(p[nz] * np.log2(p[nz] / q[nz])))

    return 0.5 * (_kl(pa, m) + _kl(pb, m))


def _lag1_acf(values: list[np.ndarray]) -> float:
    xs = [v[:-1] for v in values if len(v) >= 2]
    ys = [v[1:] for v in values if len(v) >= 2]
    if not xs:
        return 0.0
    a = np.concatenate(xs)
    b = np.concatenate(ys)
    if len(a) < 2 or min(float(np.std(a)), float(np.std(b))) < 1e-10:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _contiguous_stop_durations_s(speeds_mps: np.ndarray, dt_s: np.ndarray, threshold_mps: float = 0.5) -> list[float]:
    """Extract durations (seconds) of each contiguous low-speed stop event."""
    events: list[float] = []
    cur = 0.0
    for spd, dt in zip(speeds_mps, dt_s, strict=True):
        if spd <= threshold_mps:
            cur += float(dt)
        elif cur > 0.0:
            events.append(cur)
            cur = 0.0
    if cur > 0.0:
        events.append(cur)
    return events if events else [0.0]


@torch.no_grad()
def measure_mean_tokens_per_trip(
    tokenizer: nn.Module,
    val_cache: Path,
    device: torch.device,
    *,
    batch_size: int = 512,
    max_trips: int | None = None,
) -> float:
    tokenizer.eval()
    ds = AdaptiveTrajectoryDataset(val_cache, fixed_stride=1)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_adaptive_batch)
    trips = 0
    tokens = 0
    for raw in loader:
        if max_trips is not None and trips >= max_trips:
            break
        batch = {k: v.to(device) for k, v in raw.items()}
        tok_out = tokenizer(batch["rates_in"], batch["times_in"], batch["mask_in"])
        bsz = int(batch["rates_in"].shape[0])
        keep = min(bsz, max_trips - trips) if max_trips is not None else bsz
        trips += keep
        tokens += int(tok_out.seg_mask[:keep].sum().item())
    return tokens / max(trips, 1)


@torch.no_grad()
def calibrate_gamma_for_target_budget(
    tokenizer: nn.Module,
    val_cache: Path,
    target_tokens_per_trip: float,
    device: torch.device,
    *,
    tol_rel: float = 0.05,
    max_iters: int = 12,
    batch_size: int = 512,
    max_trips: int | None = None,
) -> dict[str, Any]:
    """Binary-search similarity threshold gamma to match a target mean token budget on VAL."""
    if not isinstance(tokenizer.segmenter, SimilarityMergeSegmenter):
        raise ValueError("Gamma calibration requires SimilarityMergeSegmenter")
    orig_gamma = float(tokenizer.segmenter.gamma)
    lo, hi = -0.5, 0.999
    best_gamma = orig_gamma
    best_tokens = measure_mean_tokens_per_trip(
        tokenizer, val_cache, device, batch_size=batch_size, max_trips=max_trips
    )
    best_err = abs(best_tokens - target_tokens_per_trip)

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        tokenizer.segmenter.gamma = mid
        got = measure_mean_tokens_per_trip(
            tokenizer, val_cache, device, batch_size=batch_size, max_trips=max_trips
        )
        err = abs(got - target_tokens_per_trip)
        if err < best_err:
            best_err = err
            best_gamma = mid
            best_tokens = got
        if err / max(target_tokens_per_trip, 1e-6) <= tol_rel:
            break
        if got < target_tokens_per_trip:
            lo = mid
        else:
            hi = mid

    tokenizer.segmenter.gamma = best_gamma
    dev_pct = abs(best_tokens - target_tokens_per_trip) / max(target_tokens_per_trip, 1e-6) * 100.0
    return dict(
        original_gamma=orig_gamma,
        calibrated_gamma=best_gamma,
        target_tokens_per_trip=float(target_tokens_per_trip),
        achieved_tokens_per_trip=float(best_tokens),
        budget_deviation_pct=float(dev_pct),
        budget_matched=bool(dev_pct <= tol_rel * 100.0),
    )


@torch.no_grad()
def evaluate_axis1(
    tokenizer: nn.Module,
    val_cache: Path,
    device: torch.device,
    *,
    batch_size: int = 512,
    num_workers: int = 0,
    max_trips: int | None = None,
) -> dict[str, Any]:
    """Axis 1: Codebook health, compression rate, and 1x vs 2x/3x cross-sampling stability."""
    tokenizer.eval()
    per_stride: dict[int, dict[str, Any]] = {}
    aligned_store: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    counts_store: dict[int, np.ndarray] = {}

    for stride in (1, 2, 3):
        ds = AdaptiveTrajectoryDataset(val_cache, fixed_stride=stride)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_adaptive_batch)
        counts = np.zeros(tokenizer.codebook_size, dtype=np.int64)
        trips = 0
        tokens = 0
        minutes = 0.0
        dur_rel_err_sum = 0.0

        for raw in loader:
            if max_trips is not None and trips >= max_trips:
                break
            batch = {k: v.to(device) for k, v in raw.items()}
            tok_out = tokenizer(
                batch["rates_in"],
                batch["times_in"],
                batch["mask_in"],
                batch["road_ids_in"] if tokenizer.segmenter.name == "road_bound" else None,
            )
            bsz = int(batch["rates_in"].shape[0])
            keep = min(bsz, max_trips - trips) if max_trips is not None else bsz
            trips += keep
            seg_m = tok_out.seg_mask[:keep]
            tokens += int(seg_m.sum().item())
            true_dur = tok_out.seg_durations[:keep].masked_fill(~seg_m, 0.0).sum(dim=1)
            pred_dur = (
                torch.expm1(tok_out.pred_log_dur[:keep].clamp(min=0.0, max=10.0))
                .masked_fill(~seg_m, 0.0)
                .sum(dim=1)
            )
            dur_rel_err_sum += float(((pred_dur - true_dur).abs() / true_dur.clamp(min=1.0)).sum().item())
            minutes += float(true_dur.sum().item()) / 60.0

            if not tokenizer.bypass_quantizer:
                ids = tok_out.code_ids[:keep][seg_m].detach().cpu().numpy()
                np.add.at(counts, ids, 1)

            aligned, _, _ = align_segments_to_queries(
                tok_out.z_q[:keep],
                tok_out.seg_starts[:keep],
                tok_out.seg_ends[:keep],
                seg_m,
                batch["times_dense"][:keep],
                batch["mask_dense"][:keep],
            )
            for b in range(keep):
                m = batch["mask_dense"][b]
                aligned_store[stride].append(aligned[b, m].detach().cpu().numpy())

        health = (
            dict(active_codes=0, codebook_size=tokenizer.codebook_size, active_ratio=1.0, norm_perplexity=1.0)
            if tokenizer.bypass_quantizer
            else codebook_health(counts)
        )
        counts_store[stride] = counts
        per_stride[stride] = dict(
            trips=trips,
            mean_tokens_per_trip=tokens / max(trips, 1),
            mean_tokens_per_min=tokens / max(minutes, 1e-6),
            total_duration_rel_err=dur_rel_err_sum / max(trips, 1),
            **health,
        )

    cross_sampling: dict[str, dict[str, float]] = {}
    for stride in (2, 3):
        cos_vals: list[float] = []
        for a, b in zip(aligned_store[1], aligned_store[stride], strict=True):
            na = np.linalg.norm(a, axis=-1, keepdims=True)
            nb = np.linalg.norm(b, axis=-1, keepdims=True)
            denom = np.maximum(na * nb, 1e-8)
            cos = np.sum(a * b, axis=-1) / denom[:, 0]
            cos_vals.append(float(np.mean(cos)))
        cross_sampling[f"1x_vs_{stride}x"] = dict(
            time_aligned_cosine=float(np.mean(cos_vals)) if cos_vals else 0.0,
            codebook_jsd=0.0 if tokenizer.bypass_quantizer else js_divergence(counts_store[1], counts_store[stride]),
        )
    return dict(per_stride={str(k): v for k, v in per_stride.items()}, cross_sampling=cross_sampling)


@torch.no_grad()
def evaluate_axis2(
    tokenizer: nn.Module,
    decoder: nn.Module,
    val_cache: Path,
    road_geometries: Sequence[np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 256,
    ode_steps: int = 32,
    solver: str = "heun",
    use_predicted_durations: bool = True,
    max_trips: int | None = None,
) -> dict[str, Any]:
    """Axis 2: Physical fidelity on 1x recon, 2x/3x sparse completion, and leak-free 30% masked infill."""
    tokenizer.eval()
    decoder.eval()
    meta = json.loads((val_cache / "meta.json").read_text())
    scale = np.asarray(meta["scale"], dtype=np.float64)
    route_paths = np.load(val_cache / "route_paths.npy", mmap_mode="r")
    path_offsets = np.load(val_cache / "path_offsets.npy", mmap_mode="r")
    gps_all = np.load(val_cache / "gps_lonlat.npy", mmap_mode="r")
    offsets = np.load(val_cache / "offsets.npy", mmap_mode="r")

    regimes = [
        ("recon_1x", 1, 0.0),
        ("complete_2x", 2, 0.0),
        ("complete_3x", 3, 0.0),
        ("infill_mask30", 1, 0.30),
    ]
    results: dict[str, Any] = {}

    for name, stride, mask_frac in regimes:
        ds = AdaptiveTrajectoryDataset(val_cache, fixed_stride=stride)
        if mask_frac > 0.0:
            ds.set_mask_middle_frac(mask_frac)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_adaptive_batch)
        gen = torch.Generator(device=device).manual_seed(202612 + stride + (100 if mask_frac > 0 else 0))

        ades: list[float] = []
        fdes: list[float] = []
        ref_along_speeds: list[np.ndarray] = []
        gen_along_speeds: list[np.ndarray] = []
        ref_gps_speeds: list[np.ndarray] = []
        gen_gps_speeds: list[np.ndarray] = []
        ref_stop_events_s: list[float] = []
        gen_stop_events_s: list[float] = []
        ref_stops: list[float] = []
        gen_stops: list[float] = []
        ref_lat_all: list[np.ndarray] = []
        gen_lat_all: list[np.ndarray] = []

        cursor = 0
        for raw in loader:
            if max_trips is not None and cursor >= max_trips:
                break
            batch = {k: v.to(device) for k, v in raw.items()}
            tok_out = tokenizer(
                batch["rates_in"],
                batch["times_in"],
                batch["mask_in"],
                batch["road_ids_in"] if tokenizer.segmenter.name == "road_bound" else None,
            )
            seg_s = tok_out.pred_starts if use_predicted_durations else tok_out.seg_starts
            seg_e = tok_out.pred_ends if use_predicted_durations else tok_out.seg_ends
            cond = decoder.build_condition(
                tok_out.z_q,
                seg_s,
                seg_e,
                tok_out.seg_mask,
                batch["times_dense"],
                batch["mask_dense"],
                batch["static_geom"],
            )
            pred_frenet = decoder.sample(cond, batch["mask_dense"], steps=ode_steps, solver=solver, generator=gen)
            pred_np = pred_frenet.detach().cpu().numpy()
            true_frenet_np = batch["frenet_dense"].detach().cpu().numpy()
            times_np = batch["times_dense"].detach().cpu().numpy()
            mask_np = batch["mask_dense"].detach().cpu().numpy()

            bsz = pred_np.shape[0]
            for b in range(bsz):
                idx = cursor + b
                if max_trips is not None and idx >= max_trips:
                    break
                m = mask_np[b]
                t_b = times_np[b, m]
                p_f = pred_np[b, m]
                r_f = true_frenet_np[b, m]

                pa, pb = int(path_offsets[idx]), int(path_offsets[idx + 1])
                path = np.array(route_paths[pa:pb], dtype=np.int64)
                origin, verts_m, cum_s, total_len = build_route_polyline(path, road_geometries, scale)
                pred_gps = frenet_to_lonlat(p_f, origin, verts_m, cum_s, total_len, scale)
                ga, gb = int(offsets[idx]), int(offsets[idx + 1])
                ref_gps = np.array(gps_all[ga:gb], dtype=np.float64)

                err_m = np.linalg.norm((pred_gps - ref_gps) * scale[None, :], axis=1)
                ades.append(float(np.mean(err_m)))
                fdes.append(float(err_m[-1]))

                dt = np.maximum(np.diff(t_b), 1e-3)
                # Along-road speed from Frenet arc-length s(t) = s_norm * total_len (Spec §4).
                r_along = np.abs(np.diff(r_f[:, 0]) * total_len) / dt
                g_along = np.abs(np.diff(p_f[:, 0]) * total_len) / dt
                ref_along_speeds.append(r_along)
                gen_along_speeds.append(g_along)

                # Point-to-point GPS speed (secondary diagnostic).
                r_gps_spd = np.linalg.norm(np.diff(ref_gps, axis=0) * scale[None, :], axis=1) / dt
                g_gps_spd = np.linalg.norm(np.diff(pred_gps, axis=0) * scale[None, :], axis=1) / dt
                ref_gps_speeds.append(r_gps_spd)
                gen_gps_speeds.append(g_gps_spd)

                # Contiguous stop-event duration distribution in seconds (Spec §4) + stop time share.
                ref_stop_events_s.extend(_contiguous_stop_durations_s(r_along, dt))
                gen_stop_events_s.extend(_contiguous_stop_durations_s(g_along, dt))

                tot_t = float(dt.sum())
                ref_stops.append(float(dt[r_along <= 0.5].sum()) / max(tot_t, 1e-3))
                gen_stops.append(float(dt[g_along <= 0.5].sum()) / max(tot_t, 1e-3))

                ref_lat_all.append(r_f[:, 1] * OFFSET_SCALE_M)
                gen_lat_all.append(p_f[:, 1] * OFFSET_SCALE_M)
            cursor += bsz

        r_along_cat = np.concatenate(ref_along_speeds)
        g_along_cat = np.concatenate(gen_along_speeds)
        r_gps_cat = np.concatenate(ref_gps_speeds)
        g_gps_cat = np.concatenate(gen_gps_speeds)
        r_lat_cat = np.concatenate(ref_lat_all)
        g_lat_cat = np.concatenate(gen_lat_all)
        acf_ref = _lag1_acf(ref_lat_all)
        acf_gen = _lag1_acf(gen_lat_all)

        results[name] = dict(
            trips=len(ades),
            use_predicted_durations=bool(use_predicted_durations),
            ade_m=float(np.mean(ades)),
            fde_m=float(np.mean(fdes)),
            along_road_speed_w1_mps=float(wasserstein_distance(r_along_cat, g_along_cat)),
            gps_speed_w1_mps=float(wasserstein_distance(r_gps_cat, g_gps_cat)),
            stop_duration_w1_s=float(wasserstein_distance(ref_stop_events_s, gen_stop_events_s)),
            stop_share_w1=float(wasserstein_distance(ref_stops, gen_stops)),
            lateral_w1_m=float(wasserstein_distance(r_lat_cat, g_lat_cat)),
            point_to_road_w1_m=float(wasserstein_distance(np.abs(r_lat_cat), np.abs(g_lat_cat))),
            acf1_ref=acf_ref,
            acf1_gen=acf_gen,
            acf1_abs_err=abs(acf_ref - acf_gen),
        )
    return results


class LightweightProbeTransformer(nn.Module):
    """Unified 2-layer 1D-Transformer probe for Axis 3 understanding evaluation."""

    def __init__(self, in_dim: int, out_dim: int, d_model: int = 128, n_heads: int = 4, aux_dim: int = 0) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model + aux_dim), nn.Linear(d_model + aux_dim, out_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x).masked_fill(~mask[:, :, None], 0.0)
        h = self.encoder(h, src_key_padding_mask=~mask)
        denom = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = h.masked_fill(~mask[:, :, None], 0.0).sum(dim=1) / denom
        if aux is not None:
            pooled = torch.cat((pooled, aux), dim=-1)
        return self.head(pooled)


@torch.no_grad()
def extract_frozen_features(
    tokenizer: nn.Module,
    cache_dir: Path,
    device: torch.device,
    *,
    prefix_for_eta: bool,
    use_continuous: bool = False,
    batch_size: int = 512,
    max_trips: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract padded frozen [N, W_max, D] features, masks, type_labels, eta_rem_s, and log1p(total_len_m)."""
    tokenizer.eval()
    ds = AdaptiveTrajectoryDataset(cache_dir, fixed_stride=1, prefix_for_eta=prefix_for_eta)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_adaptive_batch)

    feats: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    types: list[torch.Tensor] = []
    etas: list[torch.Tensor] = []
    lens: list[torch.Tensor] = []
    seen = 0
    for raw in loader:
        if max_trips is not None and seen >= max_trips:
            break
        batch = {k: v.to(device) for k, v in raw.items()}
        tok_out = tokenizer(
            batch["rates_in"],
            batch["times_in"],
            batch["mask_in"],
            batch["road_ids_in"] if tokenizer.segmenter.name == "road_bound" else None,
        )
        rep = tok_out.u_cont if use_continuous else tok_out.z_q
        bsz = rep.shape[0]
        keep = min(bsz, max_trips - seen) if max_trips is not None else bsz
        feats.append(rep[:keep].detach().cpu())
        masks.append(tok_out.seg_mask[:keep].detach().cpu())
        types.append(batch["type_labels"][:keep].detach().cpu())
        etas.append(batch["eta_rem_s"][:keep].detach().cpu())
        lens.append(torch.log1p(batch["total_len_m"][:keep].detach().cpu()))
        seen += keep

    max_w = max(f.shape[1] for f in feats)
    dim = feats[0].shape[2]
    total = sum(f.shape[0] for f in feats)
    x_all = torch.zeros((total, max_w, dim), dtype=torch.float32)
    m_all = torch.zeros((total, max_w), dtype=torch.bool)
    pos = 0
    for f, m in zip(feats, masks, strict=True):
        n, w, _ = f.shape
        x_all[pos : pos + n, :w] = f
        m_all[pos : pos + n, :w] = m
        pos += n
    return x_all, m_all, torch.cat(types), torch.cat(etas), torch.cat(lens)[:, None]


def fit_and_eval_probes(
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    task: str,
    device: torch.device,
    train_aux: torch.Tensor | None = None,
    val_aux: torch.Tensor | None = None,
    epochs: int = 12,
    batch_size: int = 256,
    seed: int = 42,
) -> dict[str, float]:
    """Train unified LightweightProbeTransformer on frozen representations and score VAL."""
    set_all_seeds(seed)
    x_tr, m_tr, y_tr = train_data
    x_va, m_va, y_va = val_data
    in_dim = int(x_tr.shape[2])
    aux_dim = int(train_aux.shape[1]) if train_aux is not None else 0

    if train_aux is not None and val_aux is not None:
        aux_mean = train_aux.mean(dim=0, keepdim=True)
        aux_std = train_aux.std(dim=0, keepdim=True).clamp(min=1e-6)
        train_aux = (train_aux - aux_mean) / aux_std
        val_aux = (val_aux - aux_mean) / aux_std

    if task == "type_cls":
        valid_tr = y_tr >= 0
        valid_va = y_va >= 0
        x_tr, m_tr, y_tr = x_tr[valid_tr], m_tr[valid_tr], y_tr[valid_tr]
        x_va, m_va, y_va = x_va[valid_va], m_va[valid_va], y_va[valid_va]
        if train_aux is not None and val_aux is not None:
            train_aux, val_aux = train_aux[valid_tr], val_aux[valid_va]
        classes = torch.unique(y_tr, sorted=True)
        class_map = {int(c.item()): i for i, c in enumerate(classes)}
        y_tr = torch.tensor([class_map[int(v.item())] for v in y_tr], dtype=torch.long)
        y_va = torch.tensor([class_map[int(v.item())] for v in y_va], dtype=torch.long)
        num_classes = len(classes)
        counts = torch.bincount(y_tr, minlength=num_classes).float().clamp(min=1.0)
        weights = (counts.sum() / (num_classes * counts)).to(device)
        probe = LightweightProbeTransformer(in_dim, num_classes, aux_dim=aux_dim).to(device)
    elif task == "eta_reg":
        valid_tr = y_tr > 0
        valid_va = y_va > 0
        x_tr, m_tr, y_tr = x_tr[valid_tr], m_tr[valid_tr], y_tr[valid_tr]
        x_va, m_va, y_va = x_va[valid_va], m_va[valid_va], y_va[valid_va]
        if train_aux is not None and val_aux is not None:
            train_aux, val_aux = train_aux[valid_tr], val_aux[valid_va]
        probe = LightweightProbeTransformer(in_dim, 1, aux_dim=aux_dim).to(device)
        weights = None
    else:
        raise ValueError(f"Unknown probe task: {task!r}")

    if train_aux is not None and val_aux is not None:
        tr_ds = TensorDataset(x_tr, m_tr, y_tr, train_aux)
        va_ds = TensorDataset(x_va, m_va, val_aux)
    else:
        tr_ds = TensorDataset(x_tr, m_tr, y_tr)
        va_ds = TensorDataset(x_va, m_va)

    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)

    probe.train()
    for _ in range(epochs):
        for tup in loader:
            xb, mb, yb = tup[0].to(device), tup[1].to(device), tup[2].to(device)
            ab = tup[3].to(device) if len(tup) == 4 else None
            opt.zero_grad(set_to_none=True)
            out = probe(xb, mb, ab)
            if task == "type_cls":
                loss = F.cross_entropy(out, yb, weight=weights)
            else:
                loss = F.smooth_l1_loss(out.squeeze(-1), torch.log1p(yb.float()))
            loss.backward()
            opt.step()

    probe.eval()
    preds_list: list[torch.Tensor] = []
    val_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for tup in val_loader:
            xb, mb = tup[0].to(device), tup[1].to(device)
            ab = tup[2].to(device) if len(tup) == 3 else None
            preds_list.append(probe(xb, mb, ab).cpu())
    preds = torch.cat(preds_list, dim=0)

    if task == "type_cls":
        pred_cls = preds.argmax(dim=-1).numpy()
        true_cls = y_va.numpy()
        return dict(
            macro_f1=float(f1_score(true_cls, pred_cls, average="macro")),
            accuracy=float(np.mean(pred_cls == true_cls)),
            samples=int(len(true_cls)),
        )
    pred_s = torch.expm1(preds.squeeze(-1).clamp(min=0.0, max=12.0)).numpy()
    true_s = y_va.float().numpy()
    abs_err = np.abs(pred_s - true_s)
    return dict(
        mae_s=float(np.mean(abs_err)),
        rmse_s=float(np.sqrt(np.mean(abs_err ** 2))),
        mape_pct=float(np.mean(abs_err / np.maximum(true_s, 1.0)) * 100.0),
        samples=int(len(true_s)),
    )


def _load_external_rq_split(
    npz_path: Path,
    cache_split_dir: Path,
    *,
    max_trips: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load pre-extracted HTP 4-layer RQ embeddings/codes aligned by traj_id."""
    with np.load(npz_path, allow_pickle=False) as data:
        rq_ids = np.asarray(data["traj_ids"], dtype=np.int64)
        rq_offsets = np.asarray(data["offsets"], dtype=np.int64)
        if "features" in data:
            raw = np.asarray(data["features"], dtype=np.float32)
        elif "codes" in data:
            raw = np.asarray(data["codes"], dtype=np.float32)
        else:
            raise ValueError(f"{npz_path} must contain 'features' or 'codes'")

    cache_ids = np.load(cache_split_dir / "traj_ids.npy")
    type_labels = np.load(cache_split_dir / "type_labels.npy")
    eta_rem_s = np.load(cache_split_dir / "eta_rem_s.npy")
    total_len_m = np.load(cache_split_dir / "total_len_m.npy")
    id_to_pos = {int(tid): i for i, tid in enumerate(rq_ids)}

    keep_cache = [i for i, tid in enumerate(cache_ids) if int(tid) in id_to_pos]
    if max_trips is not None:
        keep_cache = keep_cache[:max_trips]
    if not keep_cache:
        raise ValueError(f"No overlapping traj_ids between {npz_path} and {cache_split_dir}")

    seqs = []
    for ci in keep_cache:
        ri = id_to_pos[int(cache_ids[ci])]
        a, b = int(rq_offsets[ri]), int(rq_offsets[ri + 1])
        seqs.append(raw[a:b])
    max_w = max(len(s) for s in seqs)
    dim = raw.shape[1]
    x = torch.zeros((len(seqs), max_w, dim), dtype=torch.float32)
    m = torch.zeros((len(seqs), max_w), dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.from_numpy(s)
        m[i, : len(s)] = True
    idx = np.asarray(keep_cache, dtype=np.int64)
    return (
        x,
        m,
        torch.from_numpy(type_labels[idx].copy()).long(),
        torch.from_numpy(eta_rem_s[idx].copy()).float(),
        torch.log1p(torch.from_numpy(total_len_m[idx].copy()).float())[:, None],
    )


def evaluate_htp_rq_baseline(
    htp_rq_dir: Path,
    cache_dir: Path,
    device: torch.device,
    *,
    probe_epochs: int = 12,
    seed: int = 42,
    max_trips: int | None = None,
) -> dict[str, Any]:
    """Run the exact same Axis 3 LightweightProbeTransformer on pre-extracted HTP-RQ codes."""
    htp_rq_dir = Path(htp_rq_dir)
    x_tr, m_tr, y_tr_type, y_tr_eta, l_tr = _load_external_rq_split(
        htp_rq_dir / "train_full.npz", cache_dir / "train", max_trips=max_trips
    )
    x_va, m_va, y_va_type, y_va_eta, l_va = _load_external_rq_split(
        htp_rq_dir / "validation_full.npz", cache_dir / "validation", max_trips=max_trips
    )
    type_metrics = fit_and_eval_probes(
        (x_tr, m_tr, y_tr_type),
        (x_va, m_va, y_va_type),
        task="type_cls",
        device=device,
        epochs=probe_epochs,
        seed=seed,
    )
    prefix_tr = htp_rq_dir / "train_prefix30.npz"
    prefix_va = htp_rq_dir / "validation_prefix30.npz"
    if prefix_tr.exists() and prefix_va.exists():
        px_tr, pm_tr, _, py_tr_eta, pl_tr = _load_external_rq_split(
            prefix_tr, cache_dir / "train", max_trips=max_trips
        )
        px_va, pm_va, _, py_va_eta, pl_va = _load_external_rq_split(
            prefix_va, cache_dir / "validation", max_trips=max_trips
        )
        eta_metrics = fit_and_eval_probes(
            (px_tr, pm_tr, py_tr_eta),
            (px_va, pm_va, py_va_eta),
            task="eta_reg",
            device=device,
            train_aux=pl_tr,
            val_aux=pl_va,
            epochs=probe_epochs,
            seed=seed,
        )
    else:
        eta_metrics = dict(status="skipped_missing_prefix30_npz")
    return dict(
        baseline="HTP-RQ",
        source_dir=str(htp_rq_dir),
        type_cls=type_metrics,
        eta_reg=eta_metrics,
    )


def evaluate_checkpoint(
    ckpt_path: Path,
    cache_dir: Path,
    road_geometries: Sequence[np.ndarray],
    device: torch.device,
    *,
    ode_steps: int = 32,
    probe_epochs: int = 12,
    use_predicted_durations: bool = True,
    include_oracle_diagnostic: bool = False,
    calibrate_target_tokens: float | None = None,
    max_trips: int | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tokenizer, decoder = build_model_from_config(cfg)
    tokenizer.load_state_dict(ckpt["tokenizer"])
    decoder.load_state_dict(ckpt["decoder"])
    tokenizer.to(device).eval()
    decoder.to(device).eval()

    calibration = None
    if calibrate_target_tokens is not None and isinstance(tokenizer.segmenter, SimilarityMergeSegmenter):
        calibration = calibrate_gamma_for_target_budget(
            tokenizer,
            cache_dir / "validation",
            target_tokens_per_trip=float(calibrate_target_tokens),
            device=device,
            max_trips=max_trips,
        )

    axis1 = evaluate_axis1(tokenizer, cache_dir / "validation", device, max_trips=max_trips)
    axis2 = evaluate_axis2(
        tokenizer,
        decoder,
        cache_dir / "validation",
        road_geometries,
        device,
        ode_steps=ode_steps,
        use_predicted_durations=use_predicted_durations,
        max_trips=max_trips,
    )
    axis2_oracle = None
    if include_oracle_diagnostic and use_predicted_durations:
        axis2_oracle = evaluate_axis2(
            tokenizer,
            decoder,
            cache_dir / "validation",
            road_geometries,
            device,
            ode_steps=ode_steps,
            use_predicted_durations=False,
            max_trips=max_trips,
        )

    # Axis 3: Score BOTH discrete z_q AND same-checkpoint pre-quant continuous u_cont.
    def _run_probe_suite(*, use_continuous: bool) -> dict[str, Any]:
        x_tr_f, m_tr_f, y_tr_t, _, _ = extract_frozen_features(
            tokenizer, cache_dir / "train", device, prefix_for_eta=False, use_continuous=use_continuous, max_trips=max_trips
        )
        x_va_f, m_va_f, y_va_t, _, _ = extract_frozen_features(
            tokenizer, cache_dir / "validation", device, prefix_for_eta=False, use_continuous=use_continuous, max_trips=max_trips
        )
        t_res = fit_and_eval_probes(
            (x_tr_f, m_tr_f, y_tr_t),
            (x_va_f, m_va_f, y_va_t),
            task="type_cls",
            device=device,
            epochs=probe_epochs,
            seed=int(cfg["seed"]),
        )
        x_tr_p, m_tr_p, _, y_tr_e, l_tr_p = extract_frozen_features(
            tokenizer, cache_dir / "train", device, prefix_for_eta=True, use_continuous=use_continuous, max_trips=max_trips
        )
        x_va_p, m_va_p, _, y_va_e, l_va_p = extract_frozen_features(
            tokenizer, cache_dir / "validation", device, prefix_for_eta=True, use_continuous=use_continuous, max_trips=max_trips
        )
        e_res = fit_and_eval_probes(
            (x_tr_p, m_tr_p, y_tr_e),
            (x_va_p, m_va_p, y_va_e),
            task="eta_reg",
            device=device,
            train_aux=l_tr_p,
            val_aux=l_va_p,
            epochs=probe_epochs,
            seed=int(cfg["seed"]),
        )
        return dict(type_cls=t_res, eta_reg=e_res)

    probe_zq = _run_probe_suite(use_continuous=False)
    if cfg["bypass_quantizer"]:
        probe_ucont = probe_zq
    else:
        probe_ucont = _run_probe_suite(use_continuous=True)

    f1_ratio = probe_zq["type_cls"]["macro_f1"] / max(probe_ucont["type_cls"]["macro_f1"], 1e-8)
    eta_ratio = probe_ucont["eta_reg"]["mae_s"] / max(probe_zq["eta_reg"]["mae_s"], 1e-8)

    return dict(
        evaluated_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(ckpt_path),
        run_name=cfg["run_name"],
        segmenter=cfg["segmenter"],
        bypass_quantizer=bool(cfg["bypass_quantizer"]),
        gamma=float(tokenizer.segmenter.gamma) if isinstance(tokenizer.segmenter, SimilarityMergeSegmenter) else cfg["gamma"],
        calibration=calibration,
        window_s=cfg["window_s"],
        points_per_seg=cfg["points_per_seg"],
        seed=int(cfg["seed"]),
        use_predicted_durations=bool(use_predicted_durations),
        axis1=axis1,
        axis2=axis2,
        axis2_oracle_diagnostic=axis2_oracle,
        axis3=dict(
            type_cls=probe_zq["type_cls"],
            eta_reg=probe_zq["eta_reg"],
            prequant_u_cont=probe_ucont,
            quantization_retention=dict(type_f1_ratio=float(f1_ratio), eta_mae_ratio=float(eta_ratio)),
        ),
    )


def build_pareto_curves(reports: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group runs by segmenter family and sort by mean_tokens_per_trip for Rate-Performance plotting."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in reports:
        key = "cont_upper" if r["bypass_quantizer"] else str(r["segmenter"])
        s1 = r["axis1"]["per_stride"]["1"]
        c12 = r["axis1"]["cross_sampling"]["1x_vs_2x"]["time_aligned_cosine"]
        a2_1 = r["axis2"]["recon_1x"]
        a2_2 = r["axis2"]["complete_2x"]
        a3 = r["axis3"]
        grouped.setdefault(key, []).append(
            dict(
                run_name=r["run_name"],
                mean_tokens_per_trip=s1["mean_tokens_per_trip"],
                mean_tokens_per_min=s1["mean_tokens_per_min"],
                active_ratio=s1["active_ratio"],
                cos_1x_2x=c12,
                recon1x_ade_m=a2_1["ade_m"],
                complete2x_ade_m=a2_2["ade_m"],
                along_speed_w1_mps=a2_1["along_road_speed_w1_mps"],
                stop_duration_w1_s=a2_1["stop_duration_w1_s"],
                lateral_w1_m=a2_1["lateral_w1_m"],
                acf1_abs_err=a2_1["acf1_abs_err"],
                eta_mae_s=a3["eta_reg"]["mae_s"],
                type_macro_f1=a3["type_cls"]["macro_f1"],
                prequant_type_f1=a3["prequant_u_cont"]["type_cls"]["macro_f1"],
                prequant_eta_mae_s=a3["prequant_u_cont"]["eta_reg"]["mae_s"],
            )
        )
    for key in grouped:
        grouped[key].sort(key=lambda item: item["mean_tokens_per_trip"])
    return grouped


def format_pareto_markdown(reports: Sequence[dict[str, Any]]) -> str:
    header = (
        "| Run | Segmenter | Tok/Trip | Active | Cos(1x,2x) | Recon1x ADE(m) | Comp2x ADE(m) | "
        "AlongSpd W1 | StopDur W1(s) | Lat W1(m) | ACF1 Err | ETA MAE(s) | Type F1 | F1 Ret(%) |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    for r in reports:
        s1 = r["axis1"]["per_stride"]["1"]
        c12 = r["axis1"]["cross_sampling"]["1x_vs_2x"]["time_aligned_cosine"]
        a2_1 = r["axis2"]["recon_1x"]
        a2_2 = r["axis2"]["complete_2x"]
        a3 = r["axis3"]
        ret = a3["quantization_retention"]["type_f1_ratio"] * 100.0
        rows.append(
            f"| {r['run_name']} | {r['segmenter']} | {s1['mean_tokens_per_trip']:.2f} | "
            f"{s1['active_ratio']*100:.1f}% | {c12:.3f} | {a2_1['ade_m']:.2f} | {a2_2['ade_m']:.2f} | "
            f"{a2_1['along_road_speed_w1_mps']:.2f} | {a2_1['stop_duration_w1_s']:.1f} | "
            f"{a2_1['lateral_w1_m']:.2f} | {a2_1['acf1_abs_err']:.3f} | "
            f"{a3['eta_reg']['mae_s']:.1f} | {a3['type_cls']['macro_f1']:.4f} | {ret:.1f}% |"
        )
    return "\n".join(rows) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("porto", "chengdu"), required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--road-csv", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--htp-rq-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--probe-epochs", type=int, default=12)
    parser.add_argument("--oracle-bounds", action="store_true", help="Use oracle true segment bounds instead of predicted durations")
    parser.add_argument("--include-oracle-diagnostic", action="store_true")
    parser.add_argument("--calibrate-target-tokens", type=float, default=None)
    parser.add_argument("--max-trips", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    cache_dir = args.cache_dir or (ROOT / "artifacts/adaptive_cache" / args.city)
    road_csv = args.road_csv or (ROOT / "artifacts/data_v2" / args.city / "rn/edge_info.csv")
    road_geoms = load_road_geometries(road_csv)
    device = torch.device(args.device)

    ckpts: list[Path] = []
    if args.checkpoint is not None:
        ckpts.append(args.checkpoint)
    if args.runs_dir is not None:
        ckpts.extend(sorted(args.runs_dir.glob("*/best.pt")))
    if not ckpts and args.htp_rq_dir is None:
        raise ValueError("Provide --checkpoint, --runs-dir, or --htp-rq-dir")

    args.output.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for ckpt in ckpts:
        rep = evaluate_checkpoint(
            ckpt,
            cache_dir,
            road_geoms,
            device,
            ode_steps=args.ode_steps,
            probe_epochs=args.probe_epochs,
            use_predicted_durations=(not args.oracle_bounds),
            include_oracle_diagnostic=args.include_oracle_diagnostic,
            calibrate_target_tokens=args.calibrate_target_tokens,
            max_trips=args.max_trips,
        )
        reports.append(rep)
        dump_json(args.output / f"{rep['run_name']}_eval.json", rep)

    htp_rq_report = None
    if args.htp_rq_dir is not None:
        htp_rq_report = evaluate_htp_rq_baseline(
            args.htp_rq_dir, cache_dir, device, probe_epochs=args.probe_epochs, max_trips=args.max_trips
        )
        dump_json(args.output / "htp_rq_baseline_eval.json", htp_rq_report)

    pareto = build_pareto_curves(reports)
    dump_json(
        args.output / "summary_pareto.json",
        dict(city=args.city, reports=reports, pareto_curves=pareto, htp_rq_baseline=htp_rq_report),
    )
    md = format_pareto_markdown(reports)
    (args.output / "summary_pareto.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
