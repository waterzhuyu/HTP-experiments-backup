"""H20 single-GPU training entry point for End-to-End Adaptive FSQ-Flow Tokenizer.

Trains encoder + pluggable segmenter + FSQ + conditional Flow Matching decoder
with 1x/2x/3x dynamic sparse inputs and 1x dense Frenet supervision.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adaptive_dataset import AdaptiveTrajectoryDataset, OFFSET_SCALE_M, collate_adaptive_batch
from .adaptive_flow_decoder import ContinuousTimeFlowDecoder, compute_end_to_end_loss
from .adaptive_tokenizer import AdaptiveMotionTokenizer, make_segmenter
from .common import ROOT, dump_json, revision


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_fsq_levels(text: str) -> tuple[int, ...]:
    levels = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not levels or any(v < 2 for v in levels):
        raise ValueError(f"Invalid --fsq-levels={text!r}")
    return levels


def codebook_health(code_counts: np.ndarray) -> dict[str, float | int]:
    total = int(code_counts.sum())
    size = len(code_counts)
    active = int(np.count_nonzero(code_counts))
    if total == 0 or size == 0:
        return dict(active_codes=0, codebook_size=size, active_ratio=0.0, norm_perplexity=0.0)
    probs = code_counts[code_counts > 0].astype(np.float64) / float(total)
    entropy = -float(np.sum(probs * np.log(probs)))
    perplexity = math.exp(entropy)
    return dict(
        active_codes=active,
        codebook_size=size,
        active_ratio=active / float(size),
        norm_perplexity=perplexity / float(size),
    )


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_validation_epoch(
    tokenizer: AdaptiveMotionTokenizer,
    decoder: ContinuousTimeFlowDecoder,
    val_loader: DataLoader,
    device: torch.device,
    *,
    k_tau: int = 2,
    duration_weight: float = 0.2,
    total_duration_weight: float = 0.0,
    aux_progress_weight: float = 0.0,
    anti_shortcut_batches: int = 2,
    ode_steps: int = 16,
    use_bf16: bool = False,
) -> dict[str, Any]:
    tokenizer.eval()
    decoder.eval()
    code_counts = np.zeros(tokenizer.codebook_size, dtype=np.int64)
    total_flow = 0.0
    total_dur = 0.0
    total_loss = 0.0
    total_trips = 0
    total_tokens = 0
    total_minutes = 0.0
    real_err_sum = 0.0
    zero_err_sum = 0.0
    real_ade_m_sum = 0.0
    zero_ade_m_sum = 0.0
    err_points = 0
    ade_points = 0

    eval_gen = torch.Generator(device=device).manual_seed(42042)
    for b_idx, raw_batch in enumerate(val_loader):
        batch = _to_device(raw_batch, device)
        bsz = int(batch["rates_in"].shape[0])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            tok_out = tokenizer(
                batch["rates_in"],
                batch["times_in"],
                batch["mask_in"],
                batch["road_ids_in"] if tokenizer.segmenter.name == "road_bound" else None,
            )
            losses = compute_end_to_end_loss(
                tok_out,
                decoder,
                batch["times_dense"],
                batch["frenet_dense"],
                batch["mask_dense"],
                batch["static_geom"],
                k_tau=k_tau,
                duration_weight=duration_weight,
                total_duration_weight=total_duration_weight,
                aux_progress_weight=aux_progress_weight,
                generator=eval_gen,
            )
        total_loss += float(losses["total"].item()) * bsz
        total_flow += float(losses["flow_loss"].item()) * bsz
        total_dur += float(losses["dur_loss"].item()) * bsz
        total_trips += bsz
        total_tokens += int(tok_out.seg_mask.sum().item())
        trip_sec = tok_out.seg_durations.masked_fill(~tok_out.seg_mask, 0.0).sum(dim=1)
        total_minutes += float(trip_sec.sum().item()) / 60.0

        if not tokenizer.bypass_quantizer:
            ids = tok_out.code_ids[tok_out.seg_mask].detach().cpu().numpy()
            np.add.at(code_counts, ids, 1)

        if b_idx < anti_shortcut_batches:
            # Pure discrete decoding using predicted segment durations (no true segment timing leakage).
            cond_real = decoder.build_condition(
                tok_out.z_q,
                tok_out.pred_starts,
                tok_out.pred_ends,
                tok_out.seg_mask,
                batch["times_dense"],
                batch["mask_dense"],
                batch["static_geom"],
            )
            # Zero-z_q anti-shortcut baseline uses a single uniform [0, T_trip] segment (no true boundaries).
            zero_zq = torch.zeros((bsz, 1, tok_out.z_q.shape[2]), device=device, dtype=tok_out.z_q.dtype)
            zero_starts = torch.zeros((bsz, 1), device=device, dtype=tok_out.seg_starts.dtype)
            zero_ends = trip_sec.clamp(min=1.0)[:, None].to(tok_out.seg_ends.dtype)
            zero_mask = torch.ones((bsz, 1), device=device, dtype=torch.bool)
            cond_zero = decoder.build_condition(
                zero_zq,
                zero_starts,
                zero_ends,
                zero_mask,
                batch["times_dense"],
                batch["mask_dense"],
                batch["static_geom"],
            )
            g1 = torch.Generator(device=device).manual_seed(1000 + b_idx)
            g2 = torch.Generator(device=device).manual_seed(1000 + b_idx)
            pred_real = decoder.sample(cond_real, batch["mask_dense"], steps=ode_steps, solver="heun", generator=g1)
            pred_zero = decoder.sample(cond_zero, batch["mask_dense"], steps=ode_steps, solver="heun", generator=g2)
            m = batch["mask_dense"]
            real_diff = pred_real - batch["frenet_dense"]
            zero_diff = pred_zero - batch["frenet_dense"]
            real_err_sum += float(real_diff[m].abs().sum().item())
            zero_err_sum += float(zero_diff[m].abs().sum().item())
            err_points += int(m.sum().item()) * 2

            len_m = batch["total_len_m"][:, None]
            real_m = torch.hypot(real_diff[..., 0] * len_m, real_diff[..., 1] * OFFSET_SCALE_M)
            zero_m = torch.hypot(zero_diff[..., 0] * len_m, zero_diff[..., 1] * OFFSET_SCALE_M)
            real_ade_m_sum += float(real_m[m].sum().item())
            zero_ade_m_sum += float(zero_m[m].sum().item())
            ade_points += int(m.sum().item())

    health = (
        dict(active_codes=0, codebook_size=tokenizer.codebook_size, active_ratio=1.0, norm_perplexity=1.0)
        if tokenizer.bypass_quantizer
        else codebook_health(code_counts)
    )
    real_mae = real_err_sum / max(err_points, 1)
    zero_mae = zero_err_sum / max(err_points, 1)
    real_ade_m = real_ade_m_sum / max(ade_points, 1)
    zero_ade_m = zero_ade_m_sum / max(ade_points, 1)
    mean_tok = total_tokens / max(total_trips, 1)
    tok_per_min = total_tokens / max(total_minutes, 1e-6)
    return dict(
        val_total_loss=total_loss / max(total_trips, 1),
        val_flow_loss=total_flow / max(total_trips, 1),
        val_dur_loss=total_dur / max(total_trips, 1),
        mean_tokens_per_trip=mean_tok,
        mean_tokens_per_min=tok_per_min,
        frenet_l1_real=real_mae,
        frenet_l1_zero_zq=zero_mae,
        val_ade_m_real=real_ade_m,
        val_ade_m_zero_zq=zero_ade_m,
        anti_shortcut_ratio=real_ade_m / max(zero_ade_m, 1e-8),
        **health,
    )


def build_model_from_config(cfg: dict[str, Any]) -> tuple[AdaptiveMotionTokenizer, ContinuousTimeFlowDecoder]:
    seg = make_segmenter(
        cfg["segmenter"],
        points_per_seg=int(cfg["points_per_seg"]),
        window_s=float(cfg["window_s"]),
        gamma=float(cfg["gamma"]),
        max_seg_points=int(cfg["max_seg_points"]),
    )
    tokenizer = AdaptiveMotionTokenizer(
        seg,
        in_dim=6,
        d_model=int(cfg["d_model"]),
        latent_dim=int(cfg["latent_dim"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        dropout=float(cfg["dropout"]),
        fsq_levels=tuple(int(x) for x in cfg["fsq_levels"]),
        bypass_quantizer=bool(cfg["bypass_quantizer"]),
        enable_aux_progress=float(cfg["aux_progress_weight"]) > 0.0,
    )
    decoder = ContinuousTimeFlowDecoder(
        latent_dim=int(cfg["latent_dim"]),
        hidden_dim=int(cfg["decoder_hidden_dim"]),
        sigma_min=float(cfg["sigma_min"]),
        dropout=float(cfg["decoder_dropout"]),
    )
    return tokenizer, decoder


def train_run(cfg: dict[str, Any]) -> dict[str, Any]:
    set_all_seeds(int(cfg["seed"]))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg["device"])
    use_bf16 = bool(cfg["bf16"]) and device.type == "cuda"

    cache_root = Path(cfg["cache_dir"])
    train_ds = AdaptiveTrajectoryDataset(
        cache_root / "train",
        stride_probs=(0.5, 0.25, 0.25),
        fixed_stride=cfg.get("fixed_train_stride"),
        seed=int(cfg["seed"]),
    )
    val_ds = AdaptiveTrajectoryDataset(
        cache_root / "validation",
        fixed_stride=1,
        seed=int(cfg["seed"]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_adaptive_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_adaptive_batch,
    )

    tokenizer, decoder = build_model_from_config(cfg)
    tokenizer.to(device)
    decoder.to(device)

    params = list(tokenizer.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    total_steps = max(len(train_loader) * int(cfg["epochs"]), 1)
    warmup_steps = max(int(math.ceil(0.05 * total_steps)), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    try:
        git_rev = revision(require_clean=False)
    except Exception:
        git_rev = "unknown"

    started = time.monotonic()
    best_val_flow = float("inf")
    best_metrics: dict[str, Any] = {}
    ade_history: list[float] = []
    all_grad_norms: list[float] = []
    metrics_path = out_dir / "metrics.jsonl"
    train_gen = torch.Generator(device=device).manual_seed(int(cfg["seed"]) + 17)
    global_step = 0

    for epoch in range(int(cfg["epochs"])):
        train_ds.set_epoch(epoch)
        tokenizer.train()
        decoder.train()
        ep_loss = 0.0
        ep_flow = 0.0
        ep_dur = 0.0
        ep_trips = 0
        grad_norms: list[float] = []

        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            bsz = int(batch["rates_in"].shape[0])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                tok_out = tokenizer(
                    batch["rates_in"],
                    batch["times_in"],
                    batch["mask_in"],
                    batch["road_ids_in"] if tokenizer.segmenter.name == "road_bound" else None,
                )
                losses = compute_end_to_end_loss(
                    tok_out,
                    decoder,
                    batch["times_dense"],
                    batch["frenet_dense"],
                    batch["mask_dense"],
                    batch["static_geom"],
                    k_tau=int(cfg["k_tau"]),
                    duration_weight=float(cfg["duration_weight"]),
                    total_duration_weight=float(cfg["total_duration_weight"]),
                    aux_progress_weight=float(cfg["aux_progress_weight"]),
                    generator=train_gen,
                )
            loss = losses["total"]
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, step={global_step}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(cfg["max_grad_norm"])).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at epoch={epoch}, step={global_step}")
            optimizer.step()
            scheduler.step()
            global_step += 1

            ep_loss += float(loss.detach().item()) * bsz
            ep_flow += float(losses["flow_loss"].item()) * bsz
            ep_dur += float(losses["dur_loss"].item()) * bsz
            ep_trips += bsz
            grad_norms.append(grad_norm)
            all_grad_norms.append(grad_norm)

        val_metrics = evaluate_validation_epoch(
            tokenizer,
            decoder,
            val_loader,
            device,
            k_tau=min(2, int(cfg["k_tau"])),
            duration_weight=float(cfg["duration_weight"]),
            total_duration_weight=float(cfg["total_duration_weight"]),
            aux_progress_weight=float(cfg["aux_progress_weight"]),
            anti_shortcut_batches=int(cfg["anti_shortcut_batches"]),
            ode_steps=int(cfg["val_ode_steps"]),
            use_bf16=use_bf16,
        )
        ade_history.append(float(val_metrics["val_ade_m_real"]))
        row = dict(
            epoch=epoch,
            global_step=global_step,
            lr=float(optimizer.param_groups[0]["lr"]),
            train_total_loss=ep_loss / max(ep_trips, 1),
            train_flow_loss=ep_flow / max(ep_trips, 1),
            train_dur_loss=ep_dur / max(ep_trips, 1),
            grad_norm_mean=float(np.mean(grad_norms)) if grad_norms else 0.0,
            grad_norm_max=float(np.max(grad_norms)) if grad_norms else 0.0,
            elapsed_s=time.monotonic() - started,
            **val_metrics,
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)

        ckpt = dict(
            config=cfg,
            epoch=epoch,
            global_step=global_step,
            tokenizer=tokenizer.state_dict(),
            decoder=decoder.state_dict(),
            val_metrics=val_metrics,
        )
        torch.save(ckpt, out_dir / "last.pt")
        if val_metrics["val_flow_loss"] < best_val_flow:
            best_val_flow = float(val_metrics["val_flow_loss"])
            best_metrics = dict(epoch=epoch, **val_metrics)
            torch.save(ckpt, out_dir / "best.pt")

    post_warmup = all_grad_norms[warmup_steps:] if len(all_grad_norms) > warmup_steps else all_grad_norms
    grad_med = float(np.median(post_warmup)) if post_warmup else 0.0
    grad_max = float(np.max(post_warmup)) if post_warmup else 0.0
    grad_spike_ratio = grad_max / max(grad_med, 1e-6)
    ade_improved = (
        True
        if len(ade_history) < 2
        else bool(min(ade_history[1:]) < ade_history[0])
    )
    smoke_gate = dict(
        active_ratio_ok=bool(best_metrics.get("active_ratio", 0.0) >= 0.80 or cfg["bypass_quantizer"]),
        anti_shortcut_ok=bool(best_metrics.get("anti_shortcut_ratio", 1.0) < 0.85),
        ade_decreasing_ok=ade_improved,
        ste_grad_stable_ok=bool(math.isfinite(grad_spike_ratio) and grad_spike_ratio < 20.0),
        non_collapsed_tokens_ok=bool(best_metrics.get("mean_tokens_per_trip", 0.0) > 1.2),
        ade_m_epoch0=ade_history[0] if ade_history else None,
        ade_m_min=min(ade_history) if ade_history else None,
        grad_spike_ratio=grad_spike_ratio,
    )
    smoke_gate["passed"] = all(
        smoke_gate[k]
        for k in (
            "active_ratio_ok",
            "anti_shortcut_ok",
            "ade_decreasing_ok",
            "ste_grad_stable_ok",
            "non_collapsed_tokens_ok",
        )
    )

    run_summary = dict(
        kind="adaptive_fsq_flow_tokenizer_train",
        status="completed",
        git_revision=git_rev,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_s=time.monotonic() - started,
        config=cfg,
        best_val=best_metrics,
        smoke_gate=smoke_gate,
    )
    dump_json(out_dir / "run.json", run_summary)
    return run_summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("porto", "chengdu"), required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--segmenter", choices=("fixed_pt", "fixed_time", "road_bound", "adaptive"), required=True)
    parser.add_argument("--points-per-seg", type=int, default=8)
    parser.add_argument("--window-s", type=float, default=60.0)
    parser.add_argument("--gamma", type=float, default=0.80)
    parser.add_argument("--max-seg-points", type=int, default=32)
    parser.add_argument("--fsq-levels", type=str, default="8,8,8")
    parser.add_argument("--bypass-quantizer", action="store_true")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--decoder-hidden-dim", type=int, default=128)
    parser.add_argument("--decoder-dropout", type=float, default=0.05)
    parser.add_argument("--sigma-min", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--k-tau", type=int, default=4)
    parser.add_argument("--duration-weight", type=float, default=0.2)
    parser.add_argument("--total-duration-weight", type=float, default=0.0)
    parser.add_argument("--aux-progress-weight", type=float, default=0.0)
    parser.add_argument("--anti-shortcut-batches", type=int, default=2)
    parser.add_argument("--val-ode-steps", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args(argv)

    cache_dir = args.cache_dir or (ROOT / "artifacts/adaptive_cache" / args.city)
    output_dir = args.output_dir or (ROOT / "artifacts/adaptive_runs" / args.city / args.run_name)
    cfg = dict(
        city=args.city,
        run_name=args.run_name,
        cache_dir=str(cache_dir),
        output_dir=str(output_dir),
        segmenter=args.segmenter,
        points_per_seg=args.points_per_seg,
        window_s=args.window_s,
        gamma=args.gamma,
        max_seg_points=args.max_seg_points,
        fsq_levels=list(parse_fsq_levels(args.fsq_levels)),
        bypass_quantizer=bool(args.bypass_quantizer),
        d_model=args.d_model,
        latent_dim=args.latent_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        decoder_hidden_dim=args.decoder_hidden_dim,
        decoder_dropout=args.decoder_dropout,
        sigma_min=args.sigma_min,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        k_tau=args.k_tau,
        duration_weight=args.duration_weight,
        total_duration_weight=args.total_duration_weight,
        aux_progress_weight=args.aux_progress_weight,
        anti_shortcut_batches=args.anti_shortcut_batches,
        val_ode_steps=args.val_ode_steps,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        bf16=(not args.no_bf16),
    )
    train_run(cfg)


if __name__ == "__main__":
    main()
