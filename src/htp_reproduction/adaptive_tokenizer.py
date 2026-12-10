"""End-to-end Adaptive Discrete Motion Tokenizer (Continuous-Time Encoder + 4 Segmenters + FSQ).

All four segmentation paradigms share the exact same continuous-time encoder,
segment pooling, implicit duration encoding, and FiniteScalarQuantizer bottleneck
so segmentation is the sole controlled variable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .stage3_equant_quantizer import FiniteScalarQuantizer


class ContinuousTimePE(nn.Module):
    """Sinusoidal positional encoding over continuous physical seconds."""

    def __init__(self, d_model: int, min_period_s: float = 2.0, max_period_s: float = 10000.0) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("ContinuousTimePE requires even d_model")
        half = d_model // 2
        freqs = torch.exp(
            torch.linspace(math.log(2.0 * math.pi / max_period_s), math.log(2.0 * math.pi / min_period_s), half)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, times_s: torch.Tensor) -> torch.Tensor:
        phases = times_s[..., None].float() * self.freqs.to(times_s.device, dtype=torch.float32)
        return torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1).to(times_s.dtype)


class MaskedResidualConv1d(nn.Module):
    """Masked residual 1D convolution block preserving zero padding."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        keep = mask[:, None, :]
        h = x.transpose(1, 2).masked_fill(~keep, 0.0)
        h = F.silu(self.conv1(h)).masked_fill(~keep, 0.0)
        h = self.drop(h)
        h = self.conv2(h).masked_fill(~keep, 0.0).transpose(1, 2)
        out = self.norm(x + h)
        return out.masked_fill(~mask[:, :, None], 0.0)


class ContinuousTimeEncoder(nn.Module):
    """Whole-trajectory contextual encoder over 6-dim physical rate streams."""

    def __init__(
        self,
        in_dim: int = 6,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.time_pe = ContinuousTimePE(d_model)
        self.conv1 = MaskedResidualConv1d(d_model, kernel_size=3, dropout=dropout)
        self.conv2 = MaskedResidualConv1d(d_model, kernel_size=3, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, rates: torch.Tensor, times_s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(rates) + self.time_pe(times_s)
        h = h.masked_fill(~mask[:, :, None], 0.0)
        h = self.conv1(h, mask)
        h = self.conv2(h, mask)
        h = self.transformer(h, src_key_padding_mask=~mask)
        h = self.out_norm(h)
        return h.masked_fill(~mask[:, :, None], 0.0)


class BaseSegmenter:
    """Computes contiguous, non-overlapping index spans [start, end) covering [0, L)."""

    name: str = "base"

    def spans(
        self,
        h: torch.Tensor,
        times_s: torch.Tensor,
        road_ids: torch.Tensor | None = None,
    ) -> list[tuple[int, int]]:
        raise NotImplementedError


class FixedPointSegmenter(BaseSegmenter):
    """V1: Fixed number of observed points per token (HTP-style)."""

    name = "fixed_pt"

    def __init__(self, points_per_seg: int = 8) -> None:
        if int(points_per_seg) < 1:
            raise ValueError("points_per_seg must be >= 1")
        self.points_per_seg = int(points_per_seg)

    def spans(self, h: torch.Tensor, times_s: torch.Tensor, road_ids: torch.Tensor | None = None) -> list[tuple[int, int]]:
        n = int(h.shape[0])
        return [(s, min(s + self.points_per_seg, n)) for s in range(0, n, self.points_per_seg)]


class FixedTimeSegmenter(BaseSegmenter):
    """V2: Fixed physical time window partitioning (e.g. 30s / 60s / 120s)."""

    name = "fixed_time"

    def __init__(self, window_s: float = 60.0) -> None:
        if float(window_s) <= 0.0:
            raise ValueError("window_s must be positive")
        self.window_s = float(window_s)

    def spans(self, h: torch.Tensor, times_s: torch.Tensor, road_ids: torch.Tensor | None = None) -> list[tuple[int, int]]:
        t = times_s.detach().cpu().tolist()
        n = len(t)
        if n == 0:
            return []
        t0 = t[0]
        result: list[tuple[int, int]] = []
        start = 0
        cur_bucket = 0
        for i in range(1, n):
            bucket = int(math.floor((t[i] - t0) / self.window_s))
            if bucket != cur_bucket:
                result.append((start, i))
                start = i
                cur_bucket = bucket
        result.append((start, n))
        return result


class RoadBoundarySegmenter(BaseSegmenter):
    """V3: Road-segment boundary grouping (reference baseline; no Road ID vocabulary)."""

    name = "road_bound"

    def spans(self, h: torch.Tensor, times_s: torch.Tensor, road_ids: torch.Tensor | None = None) -> list[tuple[int, int]]:
        if road_ids is None:
            raise ValueError("RoadBoundarySegmenter requires valid per-point road_ids")
        r = road_ids.detach().cpu().tolist()
        if any(x < 0 for x in r):
            raise ValueError("RoadBoundarySegmenter received missing (-1) road_ids; build cache with --alignment-cache")
        n = len(r)
        result: list[tuple[int, int]] = []
        start = 0
        for i in range(1, n):
            if r[i] != r[i - 1]:
                result.append((start, i))
                start = i
        result.append((start, n))
        return result


class SimilarityMergeSegmenter(BaseSegmenter):
    """V4 (Proposed): FlexiCodec-style adaptive adjacent-frame cosine similarity merging."""

    name = "adaptive"

    def __init__(self, gamma: float = 0.80, max_seg_points: int = 32) -> None:
        if not (-1.0 <= float(gamma) <= 1.0):
            raise ValueError("gamma must lie in [-1, 1]")
        if int(max_seg_points) < 1:
            raise ValueError("max_seg_points must be >= 1")
        self.gamma = float(gamma)
        self.max_seg_points = int(max_seg_points)

    def spans(self, h: torch.Tensor, times_s: torch.Tensor, road_ids: torch.Tensor | None = None) -> list[tuple[int, int]]:
        n = int(h.shape[0])
        if n <= 1:
            return [(0, n)]
        # Detach only for discrete boundary selection; gradients still flow through pooled h[start:end].
        hn = F.normalize(h.detach().float(), dim=-1, eps=1e-6).cpu()
        result: list[tuple[int, int]] = []
        start = 0
        running_sum = hn[0].clone()
        count = 1
        for i in range(1, n):
            cur_mean = F.normalize(running_sum, dim=-1, eps=1e-6)
            sim = float(torch.dot(hn[i], cur_mean).item())
            if count < self.max_seg_points and sim > self.gamma:
                running_sum = running_sum + hn[i]
                count += 1
            else:
                result.append((start, i))
                start = i
                running_sum = hn[i].clone()
                count = 1
        result.append((start, n))
        return result


def make_segmenter(
    kind: str,
    *,
    points_per_seg: int = 8,
    window_s: float = 60.0,
    gamma: float = 0.80,
    max_seg_points: int = 32,
) -> BaseSegmenter:
    if kind == "fixed_pt":
        return FixedPointSegmenter(points_per_seg=points_per_seg)
    if kind == "fixed_time":
        return FixedTimeSegmenter(window_s=window_s)
    if kind == "road_bound":
        return RoadBoundarySegmenter()
    if kind == "adaptive":
        return SimilarityMergeSegmenter(gamma=gamma, max_seg_points=max_seg_points)
    raise ValueError(f"Unknown segmenter kind: {kind!r}")


def spans_to_physical_bounds(
    spans: Sequence[tuple[int, int]],
    times_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert contiguous index spans into gapless physical time intervals [start, end].

    Interior boundaries use physical midpoints 0.5*(t[e-1] + t[e]) so
    sum(durations) == t[-1] - t[0] exactly across any sampling rate.
    """
    n_seg = len(spans)
    device, dtype = times_s.device, times_s.dtype
    starts = torch.empty(n_seg, device=device, dtype=dtype)
    ends = torch.empty(n_seg, device=device, dtype=dtype)
    for w, (a, b) in enumerate(spans):
        starts[w] = times_s[0] if w == 0 else 0.5 * (times_s[a - 1] + times_s[a])
        ends[w] = times_s[-1] if w == n_seg - 1 else 0.5 * (times_s[b - 1] + times_s[b])
    durations = (ends - starts).clamp(min=1e-3)
    return starts, ends, durations


@dataclass
class TokenizerOutput:
    z_q: torch.Tensor              # [B, W, latent_dim] quantized (or continuous if bypassed)
    u_cont: torch.Tensor           # [B, W, latent_dim] pre-quant continuous segment latents
    code_ids: torch.Tensor         # [B, W] long discrete FSQ IDs (-1 on pad or bypass)
    seg_mask: torch.Tensor         # [B, W] bool
    seg_starts: torch.Tensor       # [B, W] float physical start seconds (ground-truth)
    seg_ends: torch.Tensor         # [B, W] float physical end seconds (ground-truth)
    seg_durations: torch.Tensor    # [B, W] float physical durations > 0
    pred_log_dur: torch.Tensor     # [B, W] float predicted log1p(duration)
    pred_starts: torch.Tensor      # [B, W] float cumulative starts reconstructed from discrete codes
    pred_ends: torch.Tensor        # [B, W] float cumulative ends reconstructed from discrete codes
    aux_progress_delta: torch.Tensor | None = None  # [B, W] optional fallback head


def reconstruct_time_bounds_from_log_dur(
    pred_log_dur: torch.Tensor,
    seg_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct cumulative [start, end] timeline purely from discrete-predicted durations."""
    pred_dur = torch.expm1(pred_log_dur.clamp(min=0.0, max=10.0)).clamp(min=1e-3)
    pred_dur = pred_dur.masked_fill(~seg_mask, 0.0)
    pred_ends = torch.cumsum(pred_dur, dim=1)
    pred_starts = pred_ends - pred_dur
    return pred_starts, pred_ends


class AdaptiveMotionTokenizer(nn.Module):
    """Shared encoder + pluggable segmenter + implicit-duration FSQ bottleneck."""

    def __init__(
        self,
        segmenter: BaseSegmenter,
        *,
        in_dim: int = 6,
        d_model: int = 128,
        latent_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        fsq_levels: tuple[int, ...] = (8, 8, 8),
        bypass_quantizer: bool = False,
        enable_aux_progress: bool = False,
    ) -> None:
        super().__init__()
        self.segmenter = segmenter
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.bypass_quantizer = bool(bypass_quantizer)
        self.fsq_levels = tuple(fsq_levels)

        self.encoder = ContinuousTimeEncoder(
            in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        self.pool_score = nn.Linear(d_model, 1)
        self.seg_proj = nn.Sequential(
            nn.Linear(d_model + 1, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.quantizer = FiniteScalarQuantizer(dim=latent_dim, levels=self.fsq_levels)
        self.duration_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 1),
        )
        self.aux_progress_head = (
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, 1))
            if enable_aux_progress
            else None
        )

    @property
    def codebook_size(self) -> int:
        return int(self.quantizer.n_embed[0])

    def _pool_segment(self, h_seg: torch.Tensor) -> torch.Tensor:
        if h_seg.shape[0] == 1:
            return h_seg[0]
        logits = self.pool_score(h_seg).squeeze(-1)
        weights = torch.softmax(logits, dim=0)
        return torch.sum(h_seg * weights[:, None], dim=0)

    def encode_segments(
        self,
        rates_in: torch.Tensor,
        times_in: torch.Tensor,
        mask_in: torch.Tensor,
        road_ids_in: torch.Tensor | None = None,
    ) -> TokenizerOutput:
        h_all = self.encoder(rates_in, times_in, mask_in)
        bsz = h_all.shape[0]
        device, dtype = h_all.device, h_all.dtype

        seg_vecs_list: list[torch.Tensor] = []
        starts_list: list[torch.Tensor] = []
        ends_list: list[torch.Tensor] = []
        durs_list: list[torch.Tensor] = []

        for b in range(bsz):
            n_valid = int(mask_in[b].sum().item())
            if n_valid < 1:
                raise ValueError("Empty input sequence in batch")
            hb = h_all[b, :n_valid]
            tb = times_in[b, :n_valid]
            rb = road_ids_in[b, :n_valid] if road_ids_in is not None else None
            spans = self.segmenter.spans(hb, tb, rb)
            if not spans or spans[0][0] != 0 or spans[-1][1] != n_valid:
                raise ValueError(f"Segmenter {self.segmenter.name} returned invalid spans for length {n_valid}")
            s_t, e_t, d_t = spans_to_physical_bounds(spans, tb)
            pooled = torch.stack([self._pool_segment(hb[a:c]) for a, c in spans], dim=0)
            log_dur = torch.log1p(d_t)[:, None]
            u_b = self.seg_proj(torch.cat((pooled, log_dur), dim=-1))
            seg_vecs_list.append(u_b)
            starts_list.append(s_t)
            ends_list.append(e_t)
            durs_list.append(d_t)

        max_w = max(v.shape[0] for v in seg_vecs_list)
        u_cont = torch.zeros((bsz, max_w, self.latent_dim), device=device, dtype=dtype)
        seg_mask = torch.zeros((bsz, max_w), device=device, dtype=torch.bool)
        seg_starts = torch.zeros((bsz, max_w), device=device, dtype=dtype)
        seg_ends = torch.zeros((bsz, max_w), device=device, dtype=dtype)
        seg_durations = torch.ones((bsz, max_w), device=device, dtype=dtype)

        for b, (u_b, s_t, e_t, d_t) in enumerate(zip(seg_vecs_list, starts_list, ends_list, durs_list, strict=True)):
            w = u_b.shape[0]
            u_cont[b, :w] = u_b
            seg_mask[b, :w] = True
            seg_starts[b, :w] = s_t
            seg_ends[b, :w] = e_t
            seg_durations[b, :w] = d_t

        if self.bypass_quantizer:
            z_q = u_cont
            code_ids = torch.full((bsz, max_w), -1, device=device, dtype=torch.long)
        else:
            flat_u = u_cont[seg_mask]
            # Keep FSQ rounding/lattice indexing strictly in FP32 under BF16 autocast on H20.
            with torch.autocast(device_type=device.type, enabled=False):
                flat_zq, flat_ids, _, _ = self.quantizer(flat_u.float())
            z_q = torch.zeros_like(u_cont)
            z_q[seg_mask] = flat_zq.to(dtype)
            code_ids = torch.full((bsz, max_w), -1, device=device, dtype=torch.long)
            code_ids[seg_mask] = flat_ids[:, 0]

        pred_log_dur = self.duration_head(z_q).squeeze(-1).masked_fill(~seg_mask, 0.0)
        pred_starts, pred_ends = reconstruct_time_bounds_from_log_dur(pred_log_dur, seg_mask)
        aux_prog = (
            self.aux_progress_head(z_q).squeeze(-1).masked_fill(~seg_mask, 0.0)
            if self.aux_progress_head is not None
            else None
        )
        return TokenizerOutput(
            z_q=z_q,
            u_cont=u_cont,
            code_ids=code_ids,
            seg_mask=seg_mask,
            seg_starts=seg_starts,
            seg_ends=seg_ends,
            seg_durations=seg_durations,
            pred_log_dur=pred_log_dur,
            pred_starts=pred_starts,
            pred_ends=pred_ends,
            aux_progress_delta=aux_prog,
        )

    def lookup_codes(self, code_ids: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        """Pure discrete lookup: map integer FSQ code IDs back to z_q vectors."""
        bsz, max_w = code_ids.shape
        device = code_ids.device
        dtype = self.quantizer.project_out.weight.dtype
        z_q = torch.zeros((bsz, max_w, self.latent_dim), device=device, dtype=dtype)
        flat_ids = code_ids[seg_mask]
        if len(flat_ids):
            z_q[seg_mask] = self.quantizer.encode(flat_ids[None, :])
        return z_q

    def forward(
        self,
        rates_in: torch.Tensor,
        times_in: torch.Tensor,
        mask_in: torch.Tensor,
        road_ids_in: torch.Tensor | None = None,
    ) -> TokenizerOutput:
        return self.encode_segments(rates_in, times_in, mask_in, road_ids_in)
