"""Three-axis evaluation suite for Adaptive FSQ-Flow Tokenizers.

Axis 1: Intrinsic codebook health, token compression rate, cross-sampling stability (1x vs 2x/3x).
Axis 2: Physical reconstruction & sparse/masked completion fidelity via Flow Matching ODE.
Axis 3: Understanding representation probes (ETA regression + trip type Macro-F1) over frozen
        discrete tokens vs continuous upper bound (and optional HTP-RQ lower bound).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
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


def _mask_middle_30_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop the middle 30% of observed points in rates_in/times_in for masked completion."""
    bsz, max_in, _ = batch["rates_in"].shape
    out = {k: v.clone() for k, v in batch.items()}
    new_rates = torch.zeros_like(batch["rates_in"])
    new_times = torch.zeros_like(batch["times_in"])
    new_roads = torch.full_like(batch["road_ids_in"], -1)
    new_mask = torch.zeros_like(batch["mask_in"])
    for b in range(bsz):
        n = int(batch["mask_in"][b].sum().item())
        if n <= 4:
            keep = torch.arange(n, device=batch["rates_in"].device)
        else:
            drop_start = int(math.floor(0.35 * n))
            drop_end = max(drop_start + 1, int(math.ceil(0.65 * n)))
            drop_end = min(drop_end, n - 1)
            keep = torch.cat([
                torch.arange(0, drop_start, device=batch["rates_in"].device),
                torch.arange(drop_end, n, device=batch["rates_in"].device),
            ])
        k = len(keep)
        new_rates[b, :k] = batch["rates_in"][b, keep]
        new_times[b, :k] = batch["times_in"][b, keep]
        new_roads[b, :k] = batch["road_ids_in"][b, keep]
        new_mask[b, :k] = True
    out["rates_in"] = new_rates
    out["times_in"] = new_times
    out["road_ids_in"] = new_roads
    out["mask_in"] = new_mask
    return out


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
            pred_dur = torch.expm1(tok_out.pred_log_dur[:keep].clamp(min=0.0, max=10.0)).masked_fill(~seg_m, 0.0).sum(dim=1)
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
    use_predicted_durations: bool = False,
    max_trips: int | None = None,
) -> dict[str, Any]:
    """Axis 2: Physical fidelity on 1x recon, 2x/3x sparse completion, and 30% masked infill."""
    tokenizer.eval()
    decoder.eval()
    meta = json.loads((val_cache / "meta.json").read_text())
    scale = np.asarray(meta["scale"], dtype=np.float64)
    route_paths = np.load(val_cache / "route_paths.npy", mmap_mode="r")
    path_offsets = np.load(val_cache / "path_offsets.npy", mmap_mode="r")
    gps_all = np.load(val_cache / "gps_lonlat.npy", mmap_mode="r")
    offsets = np.load(val_cache / "offsets.npy", mmap_mode="r")

    regimes = [
        ("recon_1x", 1, False),
        ("complete_2x", 2, False),
        ("complete_3x", 3, False),
        ("infill_mask30", 1, True),
    ]
    results: dict[str, Any] = {}

    for name, stride, do_mask in regimes:
        ds = AdaptiveTrajectoryDataset(val_cache, fixed_stride=stride)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_adaptive_batch)
        gen = torch.Generator(device=device).manual_seed(202612 + stride + (100 if do_mask else 0))

        ades: list[float] = []
        fdes: list[float] = []
        ref_speeds: list[np.ndarray] = []
        gen_speeds: list[np.ndarray] = []
        ref_stops: list[float] = []
        gen_stops: list[float] = []
        ref_lat_all: list[np.ndarray] = []
        gen_lat_all: list[np.ndarray] = []

        cursor = 0
        for raw in loader:
            if max_trips is not None and cursor >= max_trips:
                break
            batch = {k: v.to(device) for k, v in raw.items()}
            if do_mask:
                batch = _mask_middle_30_batch(batch)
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

                dt = np.diff(t_b)
                r_spd = np.linalg.norm(np.diff(ref_gps, axis=0) * scale[None, :], axis=1) / np.maximum(dt, 1e-3)
                g_spd = np.linalg.norm(np.diff(pred_gps, axis=0) * scale[None, :], axis=1) / np.maximum(dt, 1e-3)
                ref_speeds.append(r_spd)
                gen_speeds.append(g_spd)

                tot_t = float(dt.sum())
                ref_stops.append(float(dt[r_spd <= 0.5].sum()) / max(tot_t, 1e-3))
                gen_stops.append(float(dt[g_spd <= 0.5].sum()) / max(tot_t, 1e-3))

                ref_lat_all.append(r_f[:, 1] * OFFSET_SCALE_M)
                gen_lat_all.append(p_f[:, 1] * OFFSET_SCALE_M)
            cursor += bsz

        r_spd_cat = np.concatenate(ref_speeds)
        g_spd_cat = np.concatenate(gen_speeds)
        r_lat_cat = np.concatenate(ref_lat_all)
        g_lat_cat = np.concatenate(gen_lat_all)
        acf_ref = _lag1_acf(ref_lat_all)
        acf_gen = _lag1_acf(gen_lat_all)

        results[name] = dict(
            trips=len(ades),
            ade_m=float(np.mean(ades)),
            fde_m=float(np.mean(fdes)),
            speed_w1_mps=float(wasserstein_distance(r_spd_cat, g_spd_cat)),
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

    def __init__(self, in_dim: int, out_dim: int, d_model: int = 128, n_heads: int = 4) -> None:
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
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).masked_fill(~mask[:, :, None], 0.0)
        h = self.encoder(h, src_key_padding_mask=~mask)
        denom = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = h.masked_fill(~mask[:, :, None], 0.0).sum(dim=1) / denom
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract padded frozen [N, W_max, D] features, masks, type_labels, and eta_rem_s."""
    tokenizer.eval()
    ds = AdaptiveTrajectoryDataset(cache_dir, fixed_stride=1, prefix_for_eta=prefix_for_eta)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_adaptive_batch)

    feats: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    types: list[torch.Tensor] = []
    etas: list[torch.Tensor] = []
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
    return x_all, m_all, torch.cat(types), torch.cat(etas)


def fit_and_eval_probes(
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    task: str,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
    seed: int = 42,
) -> dict[str, float]:
    """Train unified LightweightProbeTransformer on frozen representations and score VAL."""
    set_all_seeds(seed)
    x_tr, m_tr, y_tr = train_data
    x_va, m_va, y_va = val_data
    in_dim = int(x_tr.shape[2])

    if task == "type_cls":
        valid_tr = y_tr >= 0
        valid_va = y_va >= 0
        x_tr, m_tr, y_tr = x_tr[valid_tr], m_tr[valid_tr], y_tr[valid_tr]
        x_va, m_va, y_va = x_va[valid_va], m_va[valid_va], y_va[valid_va]
        classes = torch.unique(y_tr, sorted=True)
        class_map = {int(c.item()): i for i, c in enumerate(classes)}
        y_tr = torch.tensor([class_map[int(v.item())] for v in y_tr], dtype=torch.long)
        y_va = torch.tensor([class_map[int(v.item())] for v in y_va], dtype=torch.long)
        num_classes = len(classes)
        counts = torch.bincount(y_tr, minlength=num_classes).float().clamp(min=1.0)
        weights = (counts.sum() / (num_classes * counts)).to(device)
        probe = LightweightProbeTransformer(in_dim, num_classes).to(device)
    elif task == "eta_reg":
        valid_tr = y_tr > 0
        valid_va = y_va > 0
        x_tr, m_tr, y_tr = x_tr[valid_tr], m_tr[valid_tr], y_tr[valid_tr]
        x_va, m_va, y_va = x_va[valid_va], m_va[valid_va], y_va[valid_va]
        probe = LightweightProbeTransformer(in_dim, 1).to(device)
        weights = None
    else:
        raise ValueError(f"Unknown probe task: {task!r}")

    loader = DataLoader(TensorDataset(x_tr, m_tr, y_tr), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)

    probe.train()
    for _ in range(epochs):
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = probe(xb, mb)
            if task == "type_cls":
                loss = F.cross_entropy(out, yb, weight=weights)
            else:
                loss = F.smooth_l1_loss(out.squeeze(-1), torch.log1p(yb.float()))
            loss.backward()
            opt.step()

    probe.eval()
    preds_list: list[torch.Tensor] = []
    val_loader = DataLoader(TensorDataset(x_va, m_va), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for xb, mb in val_loader:
            preds_list.append(probe(xb.to(device), mb.to(device)).cpu())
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


def evaluate_checkpoint(
    ckpt_path: Path,
    cache_dir: Path,
    road_geometries: Sequence[np.ndarray],
    device: torch.device,
    *,
    ode_steps: int = 32,
    probe_epochs: int = 12,
    use_predicted_durations: bool = False,
    max_trips: int | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tokenizer, decoder = build_model_from_config(cfg)
    tokenizer.load_state_dict(ckpt["tokenizer"])
    decoder.load_state_dict(ckpt["decoder"])
    tokenizer.to(device).eval()
    decoder.to(device).eval()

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

    # Axis 3: Full-trip type classification + leak-free prefix-30% ETA regression
    x_tr_full, m_tr_full, y_tr_type, _ = extract_frozen_features(
        tokenizer, cache_dir / "train", device, prefix_for_eta=False, max_trips=max_trips
    )
    x_va_full, m_va_full, y_va_type, _ = extract_frozen_features(
        tokenizer, cache_dir / "validation", device, prefix_for_eta=False, max_trips=max_trips
    )
    type_metrics = fit_and_eval_probes(
        (x_tr_full, m_tr_full, y_tr_type),
        (x_va_full, m_va_full, y_va_type),
        task="type_cls",
        device=device,
        epochs=probe_epochs,
        seed=int(cfg["seed"]),
    )

    x_tr_pre, m_tr_pre, _, y_tr_eta = extract_frozen_features(
        tokenizer, cache_dir / "train", device, prefix_for_eta=True, max_trips=max_trips
    )
    x_va_pre, m_va_pre, _, y_va_eta = extract_frozen_features(
        tokenizer, cache_dir / "validation", device, prefix_for_eta=True, max_trips=max_trips
    )
    eta_metrics = fit_and_eval_probes(
        (x_tr_pre, m_tr_pre, y_tr_eta),
        (x_va_pre, m_va_pre, y_va_eta),
        task="eta_reg",
        device=device,
        epochs=probe_epochs,
        seed=int(cfg["seed"]),
    )

    return dict(
        evaluated_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(ckpt_path),
        run_name=cfg["run_name"],
        segmenter=cfg["segmenter"],
        bypass_quantizer=bool(cfg["bypass_quantizer"]),
        gamma=cfg["gamma"],
        window_s=cfg["window_s"],
        points_per_seg=cfg["points_per_seg"],
        seed=int(cfg["seed"]),
        use_predicted_durations=bool(use_predicted_durations),
        axis1=axis1,
        axis2=axis2,
        axis3=dict(type_cls=type_metrics, eta_reg=eta_metrics),
    )


def format_pareto_markdown(reports: Sequence[dict[str, Any]]) -> str:
    header = (
        "| Run | Segmenter | Tok/Trip | Active | Cos(1x,2x) | Recon1x ADE(m) | Comp2x ADE(m) | "
        "Lat W1(m) | ACF1 Err | ETA MAE(s) | Type F1 |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    for r in reports:
        s1 = r["axis1"]["per_stride"]["1"]
        c12 = r["axis1"]["cross_sampling"]["1x_vs_2x"]["time_aligned_cosine"]
        a2_1 = r["axis2"]["recon_1x"]
        a2_2 = r["axis2"]["complete_2x"]
        a3 = r["axis3"]
        rows.append(
            f"| {r['run_name']} | {r['segmenter']} | {s1['mean_tokens_per_trip']:.2f} | "
            f"{s1['active_ratio']*100:.1f}% | {c12:.3f} | {a2_1['ade_m']:.2f} | {a2_2['ade_m']:.2f} | "
            f"{a2_1['lateral_w1_m']:.2f} | {a2_1['acf1_abs_err']:.3f} | "
            f"{a3['eta_reg']['mae_s']:.1f} | {a3['type_cls']['macro_f1']:.4f} |"
        )
    return "\n".join(rows) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("porto", "chengdu"), required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--road-csv", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--probe-epochs", type=int, default=12)
    parser.add_argument("--use-predicted-durations", action="store_true")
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
    if not ckpts:
        raise ValueError("Provide --checkpoint or --runs-dir containing */best.pt")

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
            use_predicted_durations=args.use_predicted_durations,
            max_trips=args.max_trips,
        )
        reports.append(rep)
        dump_json(args.output / f"{rep['run_name']}_eval.json", rep)

    dump_json(args.output / "summary_pareto.json", dict(city=args.city, reports=reports))
    md = format_pareto_markdown(reports)
    (args.output / "summary_pareto.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
