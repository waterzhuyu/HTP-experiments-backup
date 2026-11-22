"""E3′ absolute/relative speed arms for the three frozen E3 layouts."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from .stage2_encoder import _mask, _pack, encode_blocks
from .stage2_native_data import collate_native
from .stage2_rqvae import Stage2BlockRQVAE, road_context
from .stage3_e3prime_pilot10_pair import matched_motion_inputs


LAYOUTS = ('E3-a', 'E3-b', 'E3-c')
ARMS = ('absolute', 'relative')


def collate_pair(rows, *, table, city, variant, **native_kwargs):
    """Both encoder columns share one copy of the original observation and targets."""
    if variant not in LAYOUTS:
        raise ValueError('Expected one frozen E3 layout')
    native_variant = 'E3-c' if variant == 'E3-a' else variant
    batch = collate_native(rows, variant=native_variant, **native_kwargs)['model_inputs']
    features = [matched_motion_inputs(row, table, city, variant) for row in rows]
    ids = nn.utils.rnn.pad_sequence(
        [torch.from_numpy(item['block_ids']) for item in features],
        batch_first=True, padding_value=-1,
    )
    if variant != 'E3-a' and not torch.equal(ids, batch['block_ids']):
        raise ValueError('Matched speed features and native block targets differ in support')
    batch['block_ids'] = ids
    speeds = {
        arm: nn.utils.rnn.pad_sequence(
            [torch.from_numpy(item[arm + '_speed']) for item in features], batch_first=True,
        )
        for arm in ARMS
    }
    batch['decoder_typical'] = nn.utils.rnn.pad_sequence(
        [torch.from_numpy(item['decoder_typical']) for item in features], batch_first=True,
    )
    return batch, speeds


class SpeedConditionedRQVAE(Stage2BlockRQVAE):
    """Append one learned speed input column and one shared decoder condition.

    The projection of the point feature is equivalent to extending the first
    planar input linear layer by one column. Its original weights and checkpoint
    shape remain intact. Quantization sees the point feature only. The scalar
    prior is projected into the RQ vector after code selection.
    """

    def __init__(self, backbone, variant):
        if variant not in LAYOUTS or backbone.encoder.num_resolution != 3:
            raise ValueError('Expected a frozen E3 layout with three downsamplers')
        super().__init__(backbone)
        self.variant = variant
        point = backbone.encoder.conv_in
        self.speed_in = nn.Linear(1, point.out_features, bias=False)
        self.prior_in = nn.Linear(1, backbone.rq_post_quant_linear.in_features, bias=False)
        nn.init.zeros_(self.speed_in.weight)
        nn.init.zeros_(self.prior_in.weight)

    def _packed_encoder(self, speed, lengths, block_ids):
        # Reuse the original block packer and order. The input adapter is local
        # to this call, with no mutation to the reused Stage 2 encoder.
        packed, _, _, _, _ = _pack(speed[..., None].expand(-1, -1, 2), lengths, block_ids)
        encoder = self.backbone.encoder
        projected = self.speed_in(packed[..., :1])
        return SimpleNamespace(
            conv_in=lambda xy: encoder.conv_in(xy) + projected,
            num_resolution=encoder.num_resolution, num_res_blocks=encoder.num_res_blocks,
            down=encoder.down, mid=encoder.mid, norm_out=encoder.norm_out, conv_out=encoder.conv_out,
        )

    def encode(self, x, lengths, block_ids, speed):
        if x.ndim != 3 or x.shape[-1] != 2 or speed.shape != x.shape[:2] or speed.dtype != x.dtype:
            raise ValueError('Expected normalized GPS [trip, point, 2] and one speed per point')
        valid = _mask(lengths, x.shape[1])
        if not torch.isfinite(speed[valid]).all() or torch.any(speed[valid] < 0):
            raise ValueError('Observed speed must be finite and nonnegative')
        if self.variant == 'E3-a':
            expected = torch.arange(x.shape[1], device=x.device) // 8
            if block_ids.shape != speed.shape or torch.any(valid & (block_ids != expected)):
                raise ValueError('Original E3-a support must remain one fixed eight-point block')
            point = self.backbone.encoder.conv_in
            inputs = torch.cat((x, torch.where(valid, speed, 0.)[..., None]), dim=-1)
            weight = torch.cat((point.weight, self.speed_in.weight), dim=-1)
            local, latent_lengths, bits, mask = functional_call(
                self.backbone.encoder, {'conv_in.weight': weight}, (inputs, lengths),
            )
            if not torch.equal(mask, _mask((lengths + 7) // 8, local.shape[1])):
                raise ValueError('E3-a downsampling changed the original fixed-point support')
            layout = dict(latent_lengths=latent_lengths, bits=bits, mask=mask)
            pooled = local[mask]
        else:
            layout = encode_blocks(self._packed_encoder(speed, lengths, block_ids), x, lengths, block_ids)
            pooled = layout.pooled
        latent = self.backbone.rq_pre_quant_linear(pooled)
        quant, codes, loss, info = self.backbone.rq_quant(latent)
        return dict(layout=layout, latent=latent, quant=quant, codes=codes,
                    quant_loss=loss, quant_info=info)

    def decode_conditioned(self, quant, layout, typical, road_seq, road_gps, road_gps_len):
        if typical.ndim != 2 or typical.shape[0] != len(road_seq):
            raise ValueError('Expected a prior matrix [trip, block]')
        if self.variant == 'E3-a':
            mask = layout['mask']
            if typical.shape != mask.shape:
                raise ValueError('Prior differs from the full-trip latent support')
            prior = typical[mask]
        else:
            if typical.shape[1] <= int(layout.slots.max()):
                raise ValueError('Prior is missing an active road block')
            prior = typical[layout.owners, layout.slots]
        if (not torch.isfinite(prior).all() or torch.any(prior < (1 / 15 - 1e-7))
                or torch.any(prior > 4 + 1e-7)):
            raise ValueError('Active block prior must lie within the fitted physical bounds')

        conditioned = quant + self.prior_in(prior[:, None])
        if self.variant != 'E3-a':
            return self.decode_blocks(conditioned, layout.point_lengths, layout.owners,
                                      road_seq, road_gps, road_gps_len)
        vectors = self.backbone.rq_post_quant_linear(conditioned)
        expanded = vectors.new_zeros((*mask.shape, vectors.shape[-1]))
        expanded[mask] = vectors
        roads, road_mask = road_context(self.backbone, road_seq, road_gps, road_gps_len)
        hidden, point_mask = self.backbone.decoder(
            expanded, layout['latent_lengths'], layout['bits'], roads, road_mask,
        )
        return (self.backbone.percent_head(hidden).squeeze(-1),
                self.backbone.dxy_head(hidden), point_mask)

    def forward(self, x, lengths, block_ids, road_seq, road_gps, road_gps_len,
                target_percent, target_dxy, speed, decoder_typical):
        if target_percent.shape != x.shape[:2] or target_dxy.shape != x.shape:
            raise ValueError('Reconstruction targets must align with the original GPS points')
        encoded = self.encode(x, lengths, block_ids, speed)
        layout = encoded['layout']
        percent, dxy, mask = self.decode_conditioned(encoded['quant'], layout, decoder_typical,
                                                     road_seq, road_gps, road_gps_len)
        owner, offset = torch.nonzero(mask, as_tuple=True)
        if self.variant != 'E3-a':
            offset = layout.point_starts[owner] + offset
            owner = layout.owners[owner]
        target_p = target_percent[owner, offset]
        target_xy = target_dxy[owner, offset]
        if not torch.isfinite(target_p).all() or not torch.isfinite(target_xy).all():
            raise ValueError('Nonfinite observed reconstruction targets')
        percent_loss = F.mse_loss(percent[mask], target_p)
        dxy_loss = F.mse_loss(dxy[mask], target_xy)
        recon = percent_loss + dxy_loss
        return dict(**encoded, loss=recon + encoded['quant_loss'], recon_loss=recon,
                    percent_loss=percent_loss, dxy_loss=dxy_loss, percent=percent,
                    dxy=dxy, point_mask=mask, point_owner=owner, point_position=offset)
