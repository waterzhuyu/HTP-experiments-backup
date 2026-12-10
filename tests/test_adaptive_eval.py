"""End-to-end CPU integration test: cache -> train (2 epochs) -> 3-axis eval & Pareto table."""
from __future__ import annotations

import numpy as np
import torch

from htp_reproduction.adaptive_dataset import build_split_cache, city_metric_scale
from htp_reproduction.eval_adaptive_tokenizer import (
    build_pareto_curves,
    evaluate_checkpoint,
    evaluate_htp_rq_baseline,
    format_pareto_markdown,
)
from htp_reproduction.train_adaptive_tokenizer import train_run


def _synthetic_roads() -> list[np.ndarray]:
    return [
        np.array([[-8.620, 41.150], [-8.612, 41.150]], dtype=np.float64),
        np.array([[-8.612, 41.150], [-8.612, 41.158]], dtype=np.float64),
    ]


def _make_trips(n_trips: int, offset_id: int) -> tuple[list[dict], list[np.ndarray]]:
    rng = np.random.default_rng(offset_id + 123)
    trips, occs = [], []
    for i in range(n_trips):
        n_pts = 16
        t = np.arange(n_pts, dtype=np.float64) * 15.0 + 1_700_000_000.0
        half = n_pts // 2
        if i % 2 == 0:
            lon0 = np.linspace(-8.620, -8.612, half, endpoint=False)
            lat0 = np.full(half, 41.150) + rng.normal(0.0, 1e-5, half)
            lon1 = np.full(n_pts - half, -8.612) + rng.normal(0.0, 1e-5, n_pts - half)
            lat1 = np.linspace(41.150, 41.158, n_pts - half)
        else:
            # Slower start (stop) then faster finish
            lon0 = np.concatenate([np.full(4, -8.620), np.linspace(-8.620, -8.612, half - 4, endpoint=False)])
            lat0 = np.full(half, 41.150) + rng.normal(0.0, 1e-5, half)
            lon1 = np.full(n_pts - half, -8.612) + rng.normal(0.0, 1e-5, n_pts - half)
            lat1 = np.linspace(41.150, 41.158, n_pts - half)
        gps = np.column_stack((np.concatenate([lon0, lon1]), np.concatenate([lat0, lat1])))
        trips.append(dict(traj_id=offset_id + i, gps_seq=gps, time_seq=t, path=[0, 1], flag=i % 2))
        occs.append(np.array([0] * half + [1] * (n_pts - half), dtype=np.int64))
    return trips, occs


def test_end_to_end_train_and_three_axis_eval(tmp_path) -> None:
    roads = _synthetic_roads()
    scale = city_metric_scale(41.15)
    tr_trips, tr_occs = _make_trips(16, offset_id=0)
    va_trips, va_occs = _make_trips(8, offset_id=100)

    cache = tmp_path / "cache"
    tr_meta = build_split_cache(tr_trips, roads, scale, cache / "train", occurrences=tr_occs)
    build_split_cache(
        va_trips, roads, scale, cache / "validation", occurrences=va_occs, fit_stats=tr_meta["rate_stats"]
    )

    run_dir = tmp_path / "runs" / "smoke_adaptive"
    cfg = dict(
        city="porto",
        run_name="smoke_adaptive",
        cache_dir=str(cache),
        output_dir=str(run_dir),
        segmenter="adaptive",
        points_per_seg=8,
        window_s=60.0,
        gamma=0.80,
        max_seg_points=32,
        fsq_levels=[4, 4, 4],
        bypass_quantizer=False,
        d_model=32,
        latent_dim=16,
        n_heads=2,
        n_layers=1,
        dropout=0.05,
        decoder_hidden_dim=32,
        decoder_dropout=0.05,
        sigma_min=0.01,
        batch_size=8,
        eval_batch_size=8,
        epochs=2,
        lr=2e-3,
        weight_decay=1e-4,
        max_grad_norm=1.0,
        k_tau=2,
        duration_weight=0.2,
        total_duration_weight=0.0,
        aux_progress_weight=0.0,
        anti_shortcut_batches=1,
        val_ode_steps=4,
        num_workers=0,
        seed=42,
        device="cpu",
        bf16=False,
    )
    summary = train_run(cfg)
    assert summary["status"] == "completed"
    assert (run_dir / "best.pt").exists()
    assert "ade_decreasing_ok" in summary["smoke_gate"]
    assert "ste_grad_stable_ok" in summary["smoke_gate"]

    report = evaluate_checkpoint(
        run_dir / "best.pt",
        cache,
        roads,
        torch.device("cpu"),
        ode_steps=4,
        probe_epochs=2,
        use_predicted_durations=True,
        include_oracle_diagnostic=True,
        calibrate_target_tokens=3.0,
    )
    assert report["calibration"] is not None
    assert "1x_vs_2x" in report["axis1"]["cross_sampling"]
    assert set(report["axis2"].keys()) == {"recon_1x", "complete_2x", "complete_3x", "infill_mask30"}
    assert report["axis2"]["recon_1x"]["ade_m"] >= 0.0
    assert report["axis2"]["recon_1x"]["along_road_speed_w1_mps"] >= 0.0
    assert report["axis2"]["recon_1x"]["stop_duration_w1_s"] >= 0.0
    assert report["axis2_oracle_diagnostic"] is not None
    assert report["axis3"]["eta_reg"]["mae_s"] >= 0.0
    assert 0.0 <= report["axis3"]["type_cls"]["macro_f1"] <= 1.0
    assert "prequant_u_cont" in report["axis3"]
    assert "quantization_retention" in report["axis3"]

    # Verify external HTP-RQ lower-bound probe loader works identically
    rq_dir = tmp_path / "htp_rq"
    rq_dir.mkdir()
    for split, trips_src in (("train", tr_trips), ("validation", va_trips)):
        tids = np.array([t["traj_id"] for t in trips_src], dtype=np.int64)
        offs = np.arange(len(tids) + 1, dtype=np.int64) * 3
        feats = np.random.default_rng(7).normal(size=(len(tids) * 3, 4)).astype(np.float32)
        np.savez(rq_dir / f"{split}_full.npz", traj_ids=tids, offsets=offs, features=feats)
        np.savez(rq_dir / f"{split}_prefix30.npz", traj_ids=tids, offsets=offs, features=feats)
    rq_rep = evaluate_htp_rq_baseline(rq_dir, cache, torch.device("cpu"), probe_epochs=2)
    assert rq_rep["baseline"] == "HTP-RQ"
    assert rq_rep["eta_reg"]["mae_s"] >= 0.0

    pareto = build_pareto_curves([report])
    assert "adaptive" in pareto and len(pareto["adaptive"]) == 1
    md = format_pareto_markdown([report])
    assert "smoke_adaptive" in md
