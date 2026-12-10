"""Unit tests for ContinuousTimeFlowDecoder, multi-tau STE backprop, and anti-shortcut check."""
from __future__ import annotations

import torch

from htp_reproduction.adaptive_dataset import STATIC_GEOM_DIM, STATIC_ROUTE_BINS
from htp_reproduction.adaptive_flow_decoder import (
    ContinuousTimeFlowDecoder,
    align_segments_to_queries,
    compute_end_to_end_loss,
)
from htp_reproduction.adaptive_tokenizer import AdaptiveMotionTokenizer, make_segmenter


def _make_synthetic_batch(bsz: int = 4, n_dense: int = 16, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    times_dense = torch.arange(n_dense, dtype=torch.float32)[None, :].repeat(bsz, 1) * 10.0
    mask_dense = torch.ones((bsz, n_dense), dtype=torch.bool)
    mask_dense[-1, 12:] = False

    # Construct two clearly distinct speed profiles (fast vs stop-and-go) sharing identical static route
    frenet_dense = torch.zeros((bsz, n_dense, 2), dtype=torch.float32)
    rates_in = torch.zeros((bsz, n_dense, 6), dtype=torch.float32)
    for b in range(bsz):
        if b % 2 == 0:
            s = torch.linspace(0.0, 1.0, n_dense)
            rates_in[b, :, 0] = 1.0
        else:
            s = torch.cat([torch.zeros(n_dense // 2), torch.linspace(0.0, 1.0, n_dense - n_dense // 2)])
            rates_in[b, n_dense // 2 :, 0] = 2.0
        frenet_dense[b, :, 0] = s
        frenet_dense[b, :, 1] = 0.05 * torch.randn(n_dense, generator=g)
        rates_in[b, :, 4] = 10.0
        rates_in[b, :, 5] = times_dense[b]

    static_geom = torch.ones((bsz, STATIC_ROUTE_BINS, STATIC_GEOM_DIM), dtype=torch.float32)
    return dict(
        rates_in=rates_in,
        times_in=times_dense,
        mask_in=mask_dense,
        times_dense=times_dense,
        frenet_dense=frenet_dense,
        mask_dense=mask_dense,
        static_geom=static_geom,
    )


def test_align_segments_covers_sparse_to_dense_queries() -> None:
    z_q = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    starts = torch.tensor([[0.0, 40.0]])
    ends = torch.tensor([[40.0, 100.0]])
    seg_mask = torch.tensor([[True, True]])
    t_query = torch.tensor([[0.0, 20.0, 40.0, 70.0, 100.0]])
    q_mask = torch.ones_like(t_query, dtype=torch.bool)

    aligned, phi, idx = align_segments_to_queries(z_q, starts, ends, seg_mask, t_query, q_mask)
    assert idx[0].tolist() == [0, 0, 1, 1, 1]
    assert torch.allclose(phi[0, :, 0], torch.tensor([0.0, 0.5, 0.0, 0.5, 1.0]), atol=1e-5)
    assert torch.allclose(aligned[0, 1], torch.tensor([1.0, 0.0]))
    assert torch.allclose(aligned[0, 3], torch.tensor([0.0, 1.0]))


def test_end_to_end_fsq_flow_backprop_and_anti_shortcut() -> None:
    torch.manual_seed(42)
    batch = _make_synthetic_batch()
    tok = AdaptiveMotionTokenizer(
        make_segmenter("adaptive", gamma=0.8),
        d_model=32,
        latent_dim=16,
        n_heads=2,
        n_layers=1,
        fsq_levels=(4, 4, 4),
    )
    dec = ContinuousTimeFlowDecoder(latent_dim=16, hidden_dim=32, dilations=(1, 2))
    opt = torch.optim.AdamW(list(tok.parameters()) + list(dec.parameters()), lr=3e-3)

    # Train briefly on the two distinct motion profiles sharing identical static_geom
    for step in range(25):
        opt.zero_grad(set_to_none=True)
        tok_out = tok(batch["rates_in"], batch["times_in"], batch["mask_in"])
        losses = compute_end_to_end_loss(
            tok_out,
            dec,
            batch["times_dense"],
            batch["frenet_dense"],
            batch["mask_dense"],
            batch["static_geom"],
            k_tau=2,
        )
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        if step == 0:
            enc_grad = tok.encoder.in_proj.weight.grad
            assert enc_grad is not None and float(enc_grad.abs().sum().item()) > 0.0
        opt.step()

    # Anti-shortcut check: sampling with real z_q must beat zeroed z_q
    tok.eval()
    dec.eval()
    with torch.no_grad():
        tok_out = tok(batch["rates_in"], batch["times_in"], batch["mask_in"])
        cond_real = dec.build_condition(
            tok_out.z_q,
            tok_out.seg_starts,
            tok_out.seg_ends,
            tok_out.seg_mask,
            batch["times_dense"],
            batch["mask_dense"],
            batch["static_geom"],
        )
        cond_zero = dec.build_condition(
            torch.zeros_like(tok_out.z_q),
            tok_out.seg_starts,
            tok_out.seg_ends,
            tok_out.seg_mask,
            batch["times_dense"],
            batch["mask_dense"],
            batch["static_geom"],
        )
        gen = torch.Generator().manual_seed(123)
        pred_real = dec.sample(cond_real, batch["mask_dense"], steps=8, solver="heun", generator=gen)
        gen = torch.Generator().manual_seed(123)
        pred_zero = dec.sample(cond_zero, batch["mask_dense"], steps=8, solver="heun", generator=gen)

        err_real = (pred_real - batch["frenet_dense"])[batch["mask_dense"]].abs().mean().item()
        err_zero = (pred_zero - batch["frenet_dense"])[batch["mask_dense"]].abs().mean().item()
        assert err_real < err_zero
