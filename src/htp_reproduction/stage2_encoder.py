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
    valid = _mask(lengths, x.shape[1])
    if not torch.isfinite(x[valid]).all():
        raise ValueError('Nonfinite observed coordinates')
    change = block_ids[:, 1:] - block_ids[:, :-1]
    if (torch.any(block_ids[:, 0] != 0)
            or torch.any(valid[:, 1:] & (change != 0) & (change != 1))):
        raise ValueError('Block IDs must start at zero and increase by zero or one')

    # Row-major nonzero preserves trip order and each trip's block order. Never
    # visit padding: callers may store arbitrary IDs and NaNs beyond lengths.
    starts_mask = valid & torch.cat((torch.ones_like(valid[:, :1]), change != 0), dim=1)
    owners, starts = torch.nonzero(starts_mask, as_tuple=True)
    slots = block_ids[owners, starts]
    next_start = torch.cat((starts[1:], lengths[-1:]))
    same_owner = torch.cat((owners[1:] == owners[:-1], owners.new_zeros(1, dtype=torch.bool)))
    sizes = torch.where(same_owner, next_start, lengths[owners]) - starts
    block_counts = block_ids.gather(1, (lengths - 1)[:, None]).squeeze(1) + 1
    block_offsets = block_counts.cumsum(0) - block_counts
    point_owners, point_columns = torch.nonzero(valid, as_tuple=True)
    block_rows = block_offsets[point_owners] + block_ids[point_owners, point_columns]
    packed = x.new_zeros((owners.numel(), int(sizes.max()), x.shape[-1]))
    packed[block_rows, point_columns - starts[block_rows]] = x[point_owners, point_columns]
    return packed, sizes, owners, slots, starts


@dataclass
class AttentionLayout:
    block_rows: torch.Tensor
    block_columns: torch.Tensor
    trip_rows: torch.Tensor
    trip_columns: torch.Tensor
    allowed: torch.Tensor


def _attention_layout(lengths, owners, slots, width):
    """Pack valid block positions into trips once per encoder resolution.

    Input metadata is produced by _pack: owners are consecutive trip indices,
    grouped in trip order; slots are consecutive block indices within each trip.
    Only a constant number of scalar shape reads is required, not one per block.
    """
    trip_lengths = lengths.new_zeros(int(owners[-1]) + 1)
    trip_lengths.index_add_(0, owners, lengths)
    trip_offsets = trip_lengths.cumsum(0) - trip_lengths
    block_offsets = lengths.cumsum(0) - lengths - trip_offsets[owners]
    block_rows, block_columns = torch.nonzero(_mask(lengths, width), as_tuple=True)
    trip_rows = owners[block_rows]
    trip_columns = block_offsets[block_rows] + block_columns
    labels = lengths.new_full((trip_lengths.numel(), int(trip_lengths.max())), -1)
    labels[trip_rows, trip_columns] = slots[block_rows]
    valid = labels >= 0
    allowed = (labels[:, None, :] <= labels[:, :, None]) & valid[:, None, :]
    # Padded queries still need a valid key to avoid all-masked softmax. They
    # are discarded when gathering valid block positions back from out.
    allowed = allowed | (~valid[:, :, None] & valid[:, None, :])
    return AttentionLayout(block_rows, block_columns, trip_rows, trip_columns, allowed)


def _causal_attention(layer, h, lengths, owners, slots, layout=None):
    """Exact original TransformerSA weights and residuals, batched copy indices.

    Attention is bidirectional within a block and causal across blocks, with
    independent trips. Reuse the layout for layers at the same resolution.
    """
    if layout is None:
        layout = _attention_layout(lengths, owners, slots, h.shape[-1])
    br, bc, tr, tc = (layout.block_rows, layout.block_columns,
                      layout.trip_rows, layout.trip_columns)
    seq = h.new_zeros((*layout.allowed.shape[:2], h.shape[1]))
    seq[tr, tc] = h[br, :, bc]
    attn = layer.self_attn(seq, seq, seq, layout.allowed[:, None])
    out = layer.norm1(seq + layer.dropout1(attn))
    out = layer.norm2(out + layer.dropout2(layer.feed_forward(out))) + seq
    restored = torch.zeros_like(h)
    # CUDA autocast promotes LayerNorm outputs to FP32. The old slice-copy
    # cast them back to h.dtype; advanced index_put needs that cast explicitly.
    restored[br, :, bc] = out[tr, tc].to(h.dtype)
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
        attention_layout = _attention_layout(lens, owners, slots, h.shape[-1])
        for i in range(base.num_res_blocks):
            h = base.down[level].block[i](h, padding)
            h = _causal_attention(base.down[level].attn[i], h, lens, owners, slots, attention_layout)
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
