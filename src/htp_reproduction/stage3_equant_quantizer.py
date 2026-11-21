"""PyTorch FSQ adapter, with an implicit Cartesian codebook and mixed-radix IDs.

Bounding/normalization follow the authors' Apache-2.0 JAX reference:
https://github.com/google-research/google-research/blob/master/fsq/fsq.ipynb
Reference copyright 2023 Google LLC. The adapter/projections are local additions.
"""
import math

import torch
from torch import nn


class FiniteScalarQuantizer(nn.Module):
    def __init__(self, dim=64, levels=(8, 8, 8), eps=1e-3):
        super().__init__()
        if not levels or any(int(n) != n or n < 2 for n in levels):
            raise ValueError('FSQ levels must be integers >=2')
        self.n_embed = [math.prod(levels)]
        self.eps = eps
        self.register_buffer('levels', torch.tensor(levels, dtype=torch.long))
        self.register_buffer('basis', torch.tensor([math.prod(levels[:i]) for i in range(len(levels))]))
        self.project_in = nn.Linear(dim, len(levels))
        self.project_out = nn.Linear(len(levels), dim)

    def bound(self, z):
        span = (self.levels.to(z) - 1) * (1 - self.eps) / 2
        offset = (self.levels.remainder(2) == 0).to(z) / 2
        # tan, as in the official JAX listing; not an atanh substitution.
        return torch.tanh(z + torch.tan(offset / span)) * span - offset

    def quantize_scalars(self, z):
        bounded = self.bound(z)
        rounded = bounded + (bounded.round() - bounded).detach()
        return rounded / self.levels.div(2, rounding_mode='floor')

    def scalars_to_indices(self, values):
        half = self.levels.div(2, rounding_mode='floor')
        digits = (values * half + half).round().long()
        if torch.any(digits < 0) or torch.any(digits >= self.levels):
            raise ValueError('FSQ scalar outside code lattice')
        return (digits * self.basis).sum(-1)

    def indices_to_scalars(self, ids):
        if torch.any(ids < 0) or torch.any(ids >= self.n_embed[0]):
            raise ValueError('FSQ index out of range')
        digits = ids[..., None].div(self.basis, rounding_mode='floor').remainder(self.levels)
        half = self.levels.div(2, rounding_mode='floor')
        return (digits - half).to(self.project_out.weight.dtype) / half

    def reset_codebook_hit(self):
        pass

    def encode(self, codes):
        if codes.ndim != 2 or codes.shape[0] != 1:
            raise ValueError('Expected one packed FSQ index per block')
        return self.project_out(self.indices_to_scalars(codes[0]))

    def forward(self, latent):
        scalars = self.quantize_scalars(self.project_in(latent))
        ids = self.scalars_to_indices(scalars.detach())
        quant = self.project_out(scalars)
        zero = latent.sum() * 0
        return quant, ids[:, None], zero, [dict(loss=0., quant_loss=0., commitment_loss=0.)]


def make_single_quantizer(method, dim):
    """Common HTP quantizer return contract; both emit one code with 512 choices."""
    if method == 'fsq512':
        return FiniteScalarQuantizer(dim=dim)
    if method == 'vq512':
        from .common import load_upstream
        load_upstream()
        from model.rq_quant import RQBottleneck
        return RQBottleneck(base_n_embed=512, codebook_dim=dim, rq_layer=1, rq_multi=[1], beta=.25)
    raise ValueError('Expected vq512 or fsq512')
