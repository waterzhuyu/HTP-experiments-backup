"""Unit tests for AdaptiveMotionTokenizer, 4 segmenters, gamma monotonicity, and STE gradients."""
from __future__ import annotations

import pytest
import torch

from htp_reproduction.adaptive_tokenizer import (
    AdaptiveMotionTokenizer,
    SimilarityMergeSegmenter,
    make_segmenter,
    spans_to_physical_bounds,
)


def _dummy_batch(bsz: int = 3, length: int = 20, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    rates = torch.randn((bsz, length, 6), generator=g)
    times = torch.arange(length, dtype=torch.float32)[None, :].repeat(bsz, 1) * 15.0
    mask = torch.ones((bsz, length), dtype=torch.bool)
    if bsz > 1:
        mask[1, 14:] = False
    if bsz > 2:
        mask[2, 10:] = False
    roads = torch.zeros((bsz, length), dtype=torch.long)
    roads[:, 7:14] = 1
    roads[:, 14:] = 2
    return dict(rates=rates, times=times, mask=mask, roads=roads)


@pytest.mark.parametrize("kind", ["fixed_pt", "fixed_time", "road_bound", "adaptive"])
def test_all_four_segmenters_contract_and_ste_grad(kind: str) -> None:
    batch = _dummy_batch()
    seg = make_segmenter(kind, points_per_seg=4, window_s=60.0, gamma=0.5)
    tok = AdaptiveMotionTokenizer(seg, d_model=32, latent_dim=16, n_heads=2, n_layers=1)

    out = tok(batch["rates"], batch["times"], batch["mask"], batch["roads"])
    assert out.z_q.shape[:2] == out.code_ids.shape == out.seg_mask.shape
    assert torch.all(out.code_ids[out.seg_mask] >= 0)
    assert torch.all(out.code_ids[out.seg_mask] < tok.codebook_size)

    # Exact total duration conservation across segments
    for b in range(batch["rates"].shape[0]):
        n_valid = int(batch["mask"][b].sum().item())
        expected_dur = float(batch["times"][b, n_valid - 1] - batch["times"][b, 0])
        got_dur = float(out.seg_durations[b, out.seg_mask[b]].sum().item())
        assert abs(got_dur - expected_dur) < 1e-3

    # Verify gradients pass through FSQ STE all the way back to encoder input projection
    loss = out.z_q[out.seg_mask].pow(2).mean() + out.pred_log_dur[out.seg_mask].pow(2).mean()
    loss.backward()
    grad = tok.encoder.in_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0

    # Pure discrete lookup matches forward z_q
    looked_up = tok.lookup_codes(out.code_ids, out.seg_mask)
    assert torch.allclose(looked_up[out.seg_mask], out.z_q[out.seg_mask], atol=1e-5)


def test_similarity_merge_gamma_monotonicity() -> None:
    # Two steady regimes with an abrupt transition at index 10
    h = torch.zeros((20, 16))
    h[:10, 0] = 1.0
    h[10:, 1] = 1.0
    h = h + 0.15 * torch.randn_like(h)
    times = torch.arange(20, dtype=torch.float32) * 10.0

    counts = []
    for gamma in (0.50, 0.80, 0.98):
        spans = SimilarityMergeSegmenter(gamma=gamma).spans(h, times)
        starts, ends, durs = spans_to_physical_bounds(spans, times)
        assert abs(float(durs.sum().item()) - 190.0) < 1e-4
        assert float(starts[0]) == 0.0 and float(ends[-1]) == 190.0
        counts.append(len(spans))
    assert counts[0] <= counts[1] <= counts[2]
    assert counts[0] < counts[2]


def test_bypass_quantizer_for_continuous_upper_bound() -> None:
    batch = _dummy_batch(bsz=2, length=12)
    tok = AdaptiveMotionTokenizer(
        make_segmenter("adaptive", gamma=0.8),
        d_model=32,
        latent_dim=16,
        n_heads=2,
        n_layers=1,
        bypass_quantizer=True,
    )
    out = tok(batch["rates"], batch["times"], batch["mask"])
    assert torch.allclose(out.z_q, out.u_cont)
    assert torch.all(out.code_ids == -1)
