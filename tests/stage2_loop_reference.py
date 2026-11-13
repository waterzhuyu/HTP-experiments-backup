# Frozen engineering reference from Git d63ba00b37fe06996a35935fa17ffd59b68a37d6.
# Do not update to mirror optimized code: protects numerical/gradient equivalence.
"""Original HTP encoder weights with block-local convolutions and causal context.

No new attention layers or trainable parameters. Upstream files are untouched.
This is the E3-b/c encoding component, not a complete trained tokenizer/runner.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class BlockEncoding:
    pooled: torch.Tensor
    local_latents: torch.Tensor
    latent_lengths: torch.Tensor
    length_bits: tuple
    owners: torch.Tensor
    slots: torch.Tensor
    point_starts: torch.Tensor
    point_lengths: torch.Tensor


def _mask(lengths, width):
    return torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]


def _pack(x, lengths, block_ids):
    if (x.ndim != 3 or x.shape[-1] != 2 or not x.is_floating_point()
            or lengths.ndim != 1 or lengths.shape[0] != x.shape[0]
            or lengths.dtype != torch.long or block_ids.dtype != torch.long
            or block_ids.shape != x.shape[:2] or not x.shape[0]
            or lengths.device != x.device or block_ids.device != x.device):
        raise ValueError('Expected x[B,T,2], int64 lengths[B], block_ids[B,T] on one device')
    if torch.any(lengths < 1) or torch.any(lengths > x.shape[1]):
        raise ValueError('Invalid valid point lengths')
    pieces, owners, slots, starts, sizes = [], [], [], [], []
    for owner, size in enumerate(lengths.tolist()):
        valid = x[owner, :size]
        ids = block_ids[owner, :size]
        if not torch.isfinite(valid).all():
            raise ValueError('Nonfinite observed coordinates')
        change = ids[1:] - ids[:-1]
        if ids[0] != 0 or torch.any((change != 0) & (change != 1)):
            raise ValueError('Block IDs must start at zero and increase by zero or one')
        cuts = [0] + (torch.nonzero(change, as_tuple=False).flatten() + 1).tolist() + [size]
        for slot, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            pieces.append(valid[a:b])
            owners.append(owner)
            slots.append(slot)
            starts.append(a)
            sizes.append(b - a)
    packed = nn.utils.rnn.pad_sequence(pieces, batch_first=True)
    tensors = [torch.tensor(v, dtype=torch.long, device=x.device) for v in (sizes, owners, slots, starts)]
    return packed, *tensors


def _causal_attention(layer, h, lengths, owners, slots):
    """Use the exact original TransformerSA weights and both residual additions.

    Attention is bidirectional within a block and causal across blocks. Packing
    each trip independently prevents cross-trip information flow. Padded queries
    have a valid key to avoid all-masked softmax, then are discarded.
    """
    sequences, block_labels, groups = [], [], []
    for owner in range(int(owners[-1]) + 1):
        group = torch.nonzero(owners == owner, as_tuple=False).flatten().tolist()
        groups.append(group)
        sequences.append(torch.cat([h[j, :, :int(lengths[j])].T for j in group]))
        block_labels.append(torch.cat([slots[j].expand(int(lengths[j])) for j in group]))
    seq = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    labels = nn.utils.rnn.pad_sequence(block_labels, batch_first=True, padding_value=-1)
    valid = labels >= 0
    allowed = (labels[:, None, :] <= labels[:, :, None]) & valid[:, None, :]
    allowed = allowed | (~valid[:, :, None] & valid[:, None, :])
    attn = layer.self_attn(seq, seq, seq, allowed[:, None])
    out = layer.norm1(seq + layer.dropout1(attn))
    out = layer.norm2(out + layer.dropout2(layer.feed_forward(out))) + seq
    restored = torch.zeros_like(h)
    for owner, group in enumerate(groups):
        cursor = 0
        for j in group:
            size = int(lengths[j])
            restored[j, :, :size] = out[owner, cursor:cursor + size].T
            cursor += size
    return restored


class BlockCausalEncoder(nn.Module):
    """Own an HTP Encoder; callers may strict-load original encoder.state_dict().

    For E3-c, mean-pool the ceil(n/8) local latents into one vector per road
    occurrence. E3-b blocks have <=8 points and therefore one local latent.
    Shared RQ preprojection/quantization is performed by the caller.
    """
    def __init__(self, encoder):
        super().__init__()
        self.backbone = encoder

    def forward(self, x, lengths, block_ids):
        return encode_blocks(self.backbone, x, lengths, block_ids)


def encode_blocks(base, x, lengths, block_ids):
    """Functional form for an RQVAE adapter without duplicate registered weights."""
    x, lens, owners, slots, starts = _pack(x, lengths, block_ids)
    point_lengths = lens.clone()
    padding = _mask(lens, x.shape[1]).unsqueeze(1)
    h = base.conv_in(x).transpose(1, 2).contiguous() * padding
    bits = [(lens % 2).bool()]
    for level in range(base.num_resolution):
        for i in range(base.num_res_blocks):
            h = base.down[level].block[i](h, padding)
            h = _causal_attention(base.down[level].attn[i], h, lens, owners, slots)
        h, lens, padding = base.down[level].downsample(h, lens)
        if level != base.num_resolution - 1:
            bits.append((lens % 2).bool())
    h = base.mid.block1(h, padding)
    h = _causal_attention(base.mid.block2, h, lens, owners, slots)
    h = base.mid.block3(h, padding)
    h = F.silu(base.norm_out(h)) * padding
    h = (base.conv_out(h) * padding).transpose(1, 2).contiguous()
    pooled = h.sum(1) / lens[:, None]
    return BlockEncoding(pooled, h, lens, tuple(bits), owners, slots, starts, point_lengths)
