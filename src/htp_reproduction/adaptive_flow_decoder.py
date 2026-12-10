"""End-to-end Continuous-Time Conditional Flow Matching Decoder over Frenet coordinates.

Conditioned strictly on:
  1. Discrete FSQ motion representations z_q aligned by physical time intervals;
  2. Arbitrary continuous query timestamps t_query;
  3. Purely STATIC road-route geometry summary (never true pointwise progress s(t)).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_dataset import STATIC_GEOM_DIM, STATIC_ROUTE_BINS
from .adaptive_tokenizer import ContinuousTimePE, TokenizerOutput


def align_segments_to_queries(
    z_q: torch.Tensor,
    seg_starts: torch.Tensor,
    seg_ends: torch.Tensor,
    seg_mask: torch.Tensor,
    t_query: torch.Tensor,
    query_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized physical-time lookup mapping each query time t_q to its segment z_q.

    Returns (z_aligned[B, T_q, D], phi_q[B, T_q, 1], seg_idx[B, T_q]).
    """
    bsz, max_w, dim = z_q.shape
    max_q = t_query.shape[1]
    valid_counts = seg_mask.long().sum(dim=1).clamp(min=1)  # [B]

    # Count how many valid segments end strictly at or before t_query.
    passed = (t_query[:, :, None] >= seg_ends[:, None, :]) & seg_mask[:, None, :]
    seg_idx = passed.long().sum(dim=-1)
    seg_idx = torch.minimum(seg_idx, (valid_counts - 1)[:, None])
    seg_idx = seg_idx.masked_fill(~query_mask, 0)

    gather_idx = seg_idx[:, :, None].expand(bsz, max_q, dim)
    z_aligned = torch.gather(z_q, dim=1, index=gather_idx)
    z_aligned = z_aligned.masked_fill(~query_mask[:, :, None], 0.0)

    start_q = torch.gather(seg_starts, dim=1, index=seg_idx)
    end_q = torch.gather(seg_ends, dim=1, index=seg_idx)
    dur_q = (end_q - start_q).clamp(min=1e-3)
    phi_q = ((t_query - start_q) / dur_q).clamp(0.0, 1.0)
    phi_q = phi_q.masked_fill(~query_mask, 0.0).unsqueeze(-1)
    return z_aligned, phi_q, seg_idx


class SinusoidalFlowTime(nn.Module):
    """Sinusoidal embedding for flow-matching time tau in [0, 1]."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalFlowTime requires even dim")
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        angles = tau[:, None].float() * self.freqs.to(tau.device, dtype=torch.float32)[None, :]
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).to(tau.dtype)


class DilatedResConvBlock(nn.Module):
    """Noncausal masked dilated 1D residual block with flow-time FiLM modulation."""

    def __init__(self, hidden_dim: int, tau_dim: int, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.tau_proj = nn.Linear(tau_dim, hidden_dim * 2)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, tau_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        keep = mask[:, None, :]
        scale, shift = self.tau_proj(tau_emb).chunk(2, dim=-1)
        h = x * (1.0 + scale[:, None, :]) + shift[:, None, :]
        h = h.transpose(1, 2).masked_fill(~keep, 0.0)
        h = F.silu(self.conv1(h)).masked_fill(~keep, 0.0)
        h = self.drop(h)
        h = self.conv2(h).masked_fill(~keep, 0.0).transpose(1, 2)
        return self.norm(x + h).masked_fill(~mask[:, :, None], 0.0)


class ContinuousTimeFlowDecoder(nn.Module):
    """Conditional OT Flow Matching decoder predicting Frenet [s/L_total, n/30m]."""

    def __init__(
        self,
        latent_dim: int = 64,
        *,
        static_geom_bins: int = STATIC_ROUTE_BINS,
        static_geom_dim: int = STATIC_GEOM_DIM,
        route_ctx_dim: int = 32,
        query_pe_dim: int = 32,
        tau_dim: int = 16,
        hidden_dim: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 1),
        sigma_min: float = 0.01,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.static_geom_bins = static_geom_bins
        self.route_encoder = nn.Sequential(
            nn.Linear(static_geom_dim, route_ctx_dim),
            nn.SiLU(),
            nn.Linear(route_ctx_dim, route_ctx_dim),
        )
        self.query_pe = ContinuousTimePE(query_pe_dim)
        self.tau_pe = SinusoidalFlowTime(tau_dim)
        self.tau_mlp = nn.Sequential(nn.Linear(tau_dim, tau_dim), nn.SiLU(), nn.Linear(tau_dim, tau_dim))

        cond_dim = latent_dim + 1 + query_pe_dim + route_ctx_dim
        self.in_proj = nn.Linear(cond_dim + 2, hidden_dim)
        self.blocks = nn.ModuleList(
            [DilatedResConvBlock(hidden_dim, tau_dim, dilation=d, dropout=dropout) for d in dilations]
        )
        self.out_proj = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def build_condition(
        self,
        z_q: torch.Tensor,
        seg_starts: torch.Tensor,
        seg_ends: torch.Tensor,
        seg_mask: torch.Tensor,
        t_query: torch.Tensor,
        query_mask: torch.Tensor,
        static_geom: torch.Tensor,
    ) -> torch.Tensor:
        z_aligned, phi_q, _ = align_segments_to_queries(
            z_q, seg_starts, seg_ends, seg_mask, t_query, query_mask
        )
        t_pe = self.query_pe(t_query)
        route_feat = self.route_encoder(static_geom).mean(dim=1)  # [B, route_ctx_dim]
        route_rep = route_feat[:, None, :].expand(-1, t_query.shape[1], -1)
        cond = torch.cat((z_aligned, phi_q, t_pe, route_rep), dim=-1)
        return cond.masked_fill(~query_mask[:, :, None], 0.0)

    def velocity(
        self,
        cond: torch.Tensor,
        state: torch.Tensor,
        tau: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        tau_emb = self.tau_mlp(self.tau_pe(tau))
        h = self.in_proj(torch.cat((cond, state), dim=-1))
        h = h.masked_fill(~query_mask[:, :, None], 0.0)
        for block in self.blocks:
            h = block(h, tau_emb, query_mask)
        return self.out_proj(h).masked_fill(~query_mask[:, :, None], 0.0)

    def flow_matching_loss(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        query_mask: torch.Tensor,
        *,
        k_tau: int = 4,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Parallel stratified multi-tau OT conditional flow matching loss to smooth STE gradients."""
        k = int(k_tau)
        if k < 1:
            raise ValueError("k_tau must be >= 1")
        bsz, max_q, _ = cond.shape
        device, dtype = cond.device, cond.dtype

        if k == 1:
            tau = torch.rand(bsz, device=device, dtype=torch.float32, generator=generator).to(dtype)
            noise = torch.randn(target.shape, device=device, dtype=torch.float32, generator=generator).to(dtype)
            tangent = target - (1.0 - self.sigma_min) * noise
            state = noise + tau[:, None, None] * tangent
            pred = self.velocity(cond, state, tau, query_mask)
            return F.mse_loss(pred[query_mask].float(), tangent[query_mask].float())

        # Parallelize all k_tau stratified flow times along batch dimension [B * k_tau, T_q, ...].
        strata = torch.arange(k, device=device, dtype=torch.float32)[None, :].expand(bsz, k)
        u = torch.rand((bsz, k), device=device, dtype=torch.float32, generator=generator)
        tau = ((strata + u) / float(k)).reshape(bsz * k).to(dtype)

        cond_rep = cond.repeat_interleave(k, dim=0)
        target_rep = target.repeat_interleave(k, dim=0)
        mask_rep = query_mask.repeat_interleave(k, dim=0)

        noise = torch.randn((bsz * k, max_q, 2), device=device, dtype=torch.float32, generator=generator).to(dtype)
        tangent = target_rep - (1.0 - self.sigma_min) * noise
        state = noise + tau[:, None, None] * tangent
        pred = self.velocity(cond_rep, state, tau, mask_rep)
        return F.mse_loss(pred[mask_rep].float(), tangent[mask_rep].float())

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        query_mask: torch.Tensor,
        *,
        steps: int = 32,
        solver: str = "heun",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate ODE from Gaussian noise (tau=0) to Frenet trajectory (tau=1)."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unsupported ODE solver: {solver!r}")
        bsz, max_q, _ = cond.shape
        device, dtype = cond.device, cond.dtype
        state = torch.randn((bsz, max_q, 2), device=device, dtype=torch.float32, generator=generator).to(dtype)
        state = state.masked_fill(~query_mask[:, :, None], 0.0)
        dt = 1.0 / float(steps)

        for i in range(steps):
            t0 = torch.full((bsz,), i * dt, device=device, dtype=dtype)
            v0 = self.velocity(cond, state, t0, query_mask)
            if solver == "euler" or i == steps - 1:
                state = state + dt * v0
            else:
                pred = (state + dt * v0).masked_fill(~query_mask[:, :, None], 0.0)
                t1 = torch.full((bsz,), (i + 1) * dt, device=device, dtype=dtype)
                v1 = self.velocity(cond, pred, t1, query_mask)
                state = state + 0.5 * dt * (v0 + v1)
            state = state.masked_fill(~query_mask[:, :, None], 0.0)

        out = state.clone()
        out[..., 0] = out[..., 0].clamp(0.0, 1.0)
        return out.masked_fill(~query_mask[:, :, None], 0.0)


def compute_end_to_end_loss(
    tok_out: TokenizerOutput,
    decoder: ContinuousTimeFlowDecoder,
    times_dense: torch.Tensor,
    frenet_dense: torch.Tensor,
    mask_dense: torch.Tensor,
    static_geom: torch.Tensor,
    *,
    k_tau: int = 4,
    duration_weight: float = 0.2,
    total_duration_weight: float = 0.0,
    aux_progress_weight: float = 0.0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Compute end-to-end FSQ-Flow loss (Spec §3.4: Flow Matching + implicit duration)."""
    cond = decoder.build_condition(
        tok_out.z_q,
        tok_out.seg_starts,
        tok_out.seg_ends,
        tok_out.seg_mask,
        times_dense,
        mask_dense,
        static_geom,
    )
    flow_loss = decoder.flow_matching_loss(cond, frenet_dense, mask_dense, k_tau=k_tau, generator=generator)

    seg_mask = tok_out.seg_mask
    true_log_dur = torch.log1p(tok_out.seg_durations)
    dur_loss = F.smooth_l1_loss(tok_out.pred_log_dur[seg_mask].float(), true_log_dur[seg_mask].float())

    total = flow_loss + float(duration_weight) * dur_loss
    total_dur_loss = flow_loss.new_zeros(())
    if float(total_duration_weight) > 0.0:
        pred_dur = torch.expm1(tok_out.pred_log_dur.clamp(min=0.0, max=10.0)).masked_fill(~seg_mask, 0.0)
        true_dur = tok_out.seg_durations.masked_fill(~seg_mask, 0.0)
        total_dur_loss = F.smooth_l1_loss(
            torch.log1p(pred_dur.sum(dim=1)).float(),
            torch.log1p(true_dur.sum(dim=1)).float(),
        )
        total = total + float(total_duration_weight) * total_dur_loss

    aux_loss = flow_loss.new_zeros(())
    if aux_progress_weight > 0.0 and tok_out.aux_progress_delta is not None:
        # Estimate target progress increment per segment from dense Frenet s(t).
        _, _, seg_idx = align_segments_to_queries(
            tok_out.z_q, tok_out.seg_starts, tok_out.seg_ends, seg_mask, times_dense, mask_dense
        )
        bsz, max_w = seg_mask.shape
        target_delta = torch.zeros((bsz, max_w), device=flow_loss.device, dtype=torch.float32)
        for b in range(bsz):
            valid_q = mask_dense[b]
            s_vals = frenet_dense[b, valid_q, 0].float()
            q_seg = seg_idx[b, valid_q]
            n_w = int(seg_mask[b].sum().item())
            prev_end = 0.0
            for w in range(n_w):
                hit = q_seg == w
                cur_end = float(s_vals[hit][-1].item()) if bool(hit.any()) else prev_end
                target_delta[b, w] = max(cur_end - prev_end, 0.0)
                prev_end = cur_end
        aux_loss = F.smooth_l1_loss(tok_out.aux_progress_delta[seg_mask].float(), target_delta[seg_mask])
        total = total + float(aux_progress_weight) * aux_loss

    return dict(
        total=total,
        flow_loss=flow_loss.detach(),
        dur_loss=dur_loss.detach(),
        total_dur_loss=total_dur_loss.detach(),
        aux_loss=aux_loss.detach(),
    )
