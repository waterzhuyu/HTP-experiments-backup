"""E-detail heads for normalized tangent and left-normal offsets."""
import math

import torch
from torch import nn
from torch.nn import functional as F

OFFSET_SCALE_M = 30.


class LocalHead(nn.Module):
    """Pointwise mean, heteroscedastic Gaussian, or time-aware Gaussian AR(1)."""

    def __init__(self, kind, trunk_state):
        super().__init__()
        if kind not in ('regression', 'gaussian', 'ar1'):
            raise ValueError('Unknown local detail head')
        self.kind = kind
        width, inputs = trunk_state['weight'].shape
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.trunk = nn.Linear(inputs, width)
            self.trunk.load_state_dict(trunk_state)
            self.mean = nn.Linear(width, 2)
            nn.init.zeros_(self.mean.weight)
            nn.init.zeros_(self.mean.bias)
            if kind != 'regression':
                self.scale = nn.Linear(width, 2)
                nn.init.zeros_(self.scale.weight)
                nn.init.constant_(self.scale.bias, math.log(math.expm1(5 / OFFSET_SCALE_M - .01)))
            if kind == 'ar1':
                self.raw_rho = nn.Parameter(torch.full((2,), math.log(.1 / (.99 - .1))))

    def forward(self, features):
        hidden = F.relu(self.trunk(features))
        mean = self.mean(hidden)
        sigma = None
        if self.kind != 'regression':
            sigma = (F.softplus(self.scale(hidden)) + .01).clamp(max=100 / OFFSET_SCALE_M)
        return mean, sigma

    def correlation(self):
        if self.kind == 'ar1':
            return .99 * torch.sigmoid(self.raw_rho)
        return self.mean.weight.new_zeros(2)

    def coefficients(self, gap_ratio, reset):
        alpha = self.correlation()[None] ** gap_ratio[:, None]
        return alpha.masked_fill(reset[:, None], 0.)

    def loss(self, features, target, gap_ratio, reset):
        mean, sigma = self(features)
        if sigma is None:
            return F.mse_loss(mean, target)
        alpha = self.coefficients(gap_ratio, reset)
        residual = (target - mean) / sigma
        previous = torch.cat((torch.zeros_like(residual[:1]), residual[:-1]))
        variance = 1 - alpha.square()
        nll = (.5 * (residual - alpha * previous).square() / variance
               + sigma.log() + .5 * variance.log() + .5 * math.log(2 * math.pi))
        return nll.mean()

    @torch.no_grad()
    def sample(self, mean, sigma, gap_ratio, reset, generator):
        if sigma is None:
            return mean
        alpha = self.coefficients(gap_ratio, reset).numpy()
        innovation = torch.randn(mean.shape, generator=generator).numpy()
        noise = ((1 - alpha ** 2) ** .5) * innovation
        if self.kind == 'ar1':
            for i in range(1, len(noise)):
                noise[i] += alpha[i] * noise[i - 1]
        return mean + sigma * torch.from_numpy(noise)


def flow_batch(features, target, reset):
    """Pad independent time/road segments, retaining the flat order via mask."""
    starts = torch.nonzero(reset, as_tuple=True)[0].tolist()
    if not starts or starts[0] != 0:
        raise ValueError('First point must start a segment')
    ends = starts[1:] + [len(features)]
    lengths = [end - start for start, end in zip(starts, ends, strict=True)]
    def pad(values):
        return nn.utils.rnn.pad_sequence(values.split(lengths), batch_first=True)
    mask = torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]
    return pad(features), pad(target), mask


class FlowHead(nn.Module):
    """Noncausal conditional flow matching within each reset-delimited segment."""

    steps = 32
    sigma_min = .01

    def __init__(self, inputs):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.first = nn.Conv1d(inputs + 3, 64, 3, padding=1)
            self.second = nn.Conv1d(64, 64, 3, padding=1)
            self.output = nn.Conv1d(64, 2, 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def velocity(self, features, state, t, mask):
        time = t[:, None, None].expand(-1, features.shape[1], 1)
        keep = mask[:, None]
        values = torch.cat((features, state, time), dim=-1).transpose(1, 2)
        values = F.silu(self.first(values.masked_fill(~keep, 0))).masked_fill(~keep, 0)
        values = F.silu(self.second(values)).masked_fill(~keep, 0)
        return self.output(values).masked_fill(~keep, 0).transpose(1, 2)

    def loss(self, features, target, mask, generator):
        t = torch.rand(len(features), generator=generator)
        noise = torch.randn(target.shape, generator=generator)
        tangent = target - (1 - self.sigma_min) * noise
        state = noise + t[:, None, None] * tangent
        return F.mse_loss(self.velocity(features, state, t, mask)[mask], tangent[mask])

    @torch.no_grad()
    def integrate(self, features, noise, mask):
        state = noise.masked_fill(~mask[:, :, None], 0)
        for i in range(self.steps):
            t = features.new_full((len(features),), i / self.steps)
            state = state + self.velocity(features, state, t, mask) / self.steps
        return state

    def draw(self, features, mask, generator, mean_generator):
        shape = (*mask.shape, 2)
        sample_noise = torch.randn(shape, generator=generator)
        draw = self.integrate(features, sample_noise, mask)
        mean = torch.zeros_like(draw)
        for _ in range(4):
            noise = torch.randn(shape, generator=mean_generator)
            mean += self.integrate(features, noise, mask) + self.integrate(features, -noise, mask)
        return mean[mask] / 8, draw[mask]
