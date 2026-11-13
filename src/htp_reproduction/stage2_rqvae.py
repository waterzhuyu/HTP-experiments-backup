"""Road-block adapter using every original HTP trainable module unchanged.

Only the forward computation changes: block-aware causal encoder, one RQ tuple
per nonempty block, repeat expansion and block-local decoder. Coordinates remain
original MBR-normalized lon/lat; targets remain normalized increments of the
full-route cumulative progress and dx/dy in degrees, NOT local-road fractions.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .stage2_encoder import _mask, encode_blocks


def road_context(model, road_seq, road_gps, road_gps_len):
    """Same road encoder/weights as RQVAE; road IDs are padded +1 indices."""
    if (road_seq.ndim != 2 or road_seq.dtype != torch.long or torch.any(road_seq < 0)
            or torch.any(road_seq >= model.road_emb.num_embeddings)):
        raise ValueError('Road sequence must contain padded +1 road indices')
    lengths = (road_seq != 0).sum(-1)
    mask = _mask(lengths, road_seq.shape[1])
    if (torch.any(lengths < 1) or not torch.equal(mask, road_seq != 0)
            or road_seq.shape[1] > model.pos_emb.pe.shape[1]):
        raise ValueError('Road sequences must be nonempty and right padded within capacity')
    if (road_gps.ndim != 3 or road_gps.shape[-1] != 2 or road_gps_len.dtype != torch.long
            or road_gps_len.shape != (road_gps.shape[0],) or int(lengths.sum()) != road_gps.shape[0]
            or torch.any(road_gps_len < 1) or torch.any(road_gps_len > road_gps.shape[1])):
        raise ValueError('Invalid flattened road geometry lengths')
    gps_mask = _mask(road_gps_len, road_gps.shape[1])
    if not torch.isfinite(road_gps[gps_mask]).all():
        raise ValueError('Road geometry must be finite')
    clean = torch.where(gps_mask[:, :, None], road_gps, 0.0)
    geo = (model.road_gps_lin(clean) * gps_mask[:, :, None]).sum(1) / road_gps_len[:, None]
    geo = nn.utils.rnn.pad_sequence(torch.split(geo, lengths.tolist()), batch_first=True)
    # Match the padded width of road_seq even if the caller keeps extra padding.
    geo = F.pad(geo, (0, 0, 0, road_seq.shape[1] - geo.shape[1]))
    road = model.road_emb(road_seq) + geo + model.pos_emb(geo)
    return model.road_trm(road, src_key_padding_mask=~mask), mask[:, None]


def _decode_local(decoder, z, lengths, bits, roads, road_mask):
    """Original decoder with padded states zeroed before subsequent convolutions.

    TransformerCA's biases otherwise populate padded queries, which can affect
    a neighboring valid point when the next upsampling convolution runs.
    """
    padding = _mask(lengths, z.shape[1])[:, None]
    h = decoder.conv_in(z.transpose(1, 2).contiguous()) * padding
    h = decoder.mid.block3(h, padding)
    h = decoder.mid.block2(roads, road_mask, h, padding) * padding
    h = decoder.mid.block1(h, padding)
    for level in reversed(range(decoder.num_resolution)):
        # Per-row odd lengths must be cropped BEFORE the convolution. Upstream
        # only crops when the batch maximum is odd; shorter rows can otherwise
        # contribute a duplicated invalid endpoint to a valid convolution.
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        lengths = 2 * lengths - bits[level].long()
        h = h[:, :, :int(lengths.max())]
        padding = _mask(lengths, h.shape[-1])[:, None]
        h = decoder.up[level].upsample.conv(F.pad(h * padding, (1, 1))) * padding
        for i in range(decoder.num_res_blocks + 1):
            h = decoder.up[level].block[i](h, padding)
            h = decoder.up[level].attn[i](roads, road_mask, h, padding) * padding
    h = F.silu(decoder.norm_out(h.transpose(1, 2).contiguous()))
    return h, padding.squeeze(1)


class Stage2BlockRQVAE(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def encode(self, x, lengths, block_ids):
        layout = encode_blocks(self.backbone.encoder, x, lengths, block_ids)
        latent = self.backbone.rq_pre_quant_linear(layout.pooled)
        quant, codes, loss, info = self.backbone.rq_quant(latent)
        return dict(layout=layout, latent=latent, quant=quant, codes=codes,
                    quant_loss=loss, quant_info=info)

    def decode_blocks(self, quant, point_lengths, owners, road_seq, road_gps, road_gps_len):
        """Counts are explicit: true counts for reconstruction; generated counts
        must be supplied by a separate generation adapter (not implemented here).
        Never interprets reconstruction with true lengths as LLM generation.
        """
        if (quant.ndim != 2 or quant.shape[1] != self.backbone.rq_post_quant_linear.in_features
                or not quant.is_floating_point() or not torch.isfinite(quant).all()
                or point_lengths.dtype != torch.long or owners.dtype != torch.long
                or point_lengths.shape != (len(quant),) or owners.shape != (len(quant),)
                or not len(quant) or torch.any(point_lengths < 1)
                or torch.any(owners < 0) or torch.any(owners >= len(road_seq))):
            raise ValueError('Invalid block vectors, point lengths or trip owners')
        lengths = point_lengths.clone()
        bits = []
        for _ in range(self.backbone.encoder.num_resolution):
            bits.append((lengths % 2).bool())
            lengths = (lengths + 1) // 2
        mask = _mask(lengths, int(lengths.max()))
        z = self.backbone.rq_post_quant_linear(quant)[:, None] * mask[:, :, None]
        road, road_mask = road_context(self.backbone, road_seq, road_gps, road_gps_len)
        hidden, point_mask = _decode_local(self.backbone.decoder, z, lengths, bits,
                                          road[owners], road_mask[owners])
        percent = self.backbone.percent_head(hidden).squeeze(-1)
        dxy = self.backbone.dxy_head(hidden)
        return percent, dxy, point_mask

    def forward(self, x, lengths, block_ids, road_seq, road_gps, road_gps_len,
                target_percent, target_dxy):
        if target_percent.shape != x.shape[:2] or target_dxy.shape != x.shape:
            raise ValueError('Targets must align with original selected point positions')
        encoded = self.encode(x, lengths, block_ids)
        layout = encoded['layout']
        percent, dxy, mask = self.decode_blocks(encoded['quant'], layout.point_lengths,
            layout.owners, road_seq, road_gps, road_gps_len)
        offset = torch.arange(mask.shape[1], device=x.device)[None]
        positions = layout.point_starts[:, None] + offset
        owners = layout.owners[:, None].expand_as(positions)
        target_p = target_percent[owners[mask], positions[mask]]
        target_xy = target_dxy[owners[mask], positions[mask]]
        if not torch.isfinite(target_p).all() or not torch.isfinite(target_xy).all():
            raise ValueError('Nonfinite observed decoder targets')
        percent_loss = F.mse_loss(percent[mask], target_p)
        dxy_loss = F.mse_loss(dxy[mask], target_xy)
        recon = percent_loss + dxy_loss
        return dict(**encoded, loss=recon + encoded['quant_loss'], recon_loss=recon,
                    percent_loss=percent_loss, dxy_loss=dxy_loss,
                    percent=percent, dxy=dxy, point_mask=mask)
