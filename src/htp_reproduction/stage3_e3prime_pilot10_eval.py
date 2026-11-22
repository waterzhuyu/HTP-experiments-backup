"""Evaluate matched E3′ arms on the same frozen native TRAIN and VAL populations."""
import numpy as np
import torch

from .stage2_generation_decode import inverse_gps
from .stage3_e3prime_pilot10_model import ARMS, LAYOUTS, collate_pair
from .stage3_e3prime_pilot10_pair import CODEBOOK_SIZES, codebook_metrics, frozen_ridge, paired_gate
from .stage3_e3prime_pilot10_prior import CONTROL_FIELDS, PROBE_TARGETS
from .stage3_e5_pilot10_reconstruction import error_summary, point_errors


FEATURES = sum(CODEBOOK_SIZES)


def rq_frequencies(codes):
    """Represent a trip by four ordered histograms, each with unit mass."""
    if (codes.ndim != 2 or not len(codes) or codes.shape[1] != len(CODEBOOK_SIZES)
            or codes.dtype.kind not in 'iu' or (codes < 0).any()
            or (codes >= np.asarray(CODEBOOK_SIZES)).any()):
        raise ValueError('One valid residual-code tuple per supported block')
    counts = [np.bincount(column, minlength=n)
              for n, column in zip(CODEBOOK_SIZES, codes.T, strict=True)]
    return (np.concatenate(counts) / len(codes)).astype(np.float32)


def decoded_errors(model, batch, encoded, codes, row, norm, roads):
    """Measure native point reconstruction using only the emitted RQ tuples and known support."""
    vectors = model.backbone.rq_quant.encode(codes.T)
    percent, dxy, mask = model.decode_conditioned(
        vectors, encoded['layout'], batch['decoder_typical'], batch['road_seq'],
        batch['road_gps'], batch['road_gps_len'],
    )
    block_row, point_column = torch.nonzero(mask, as_tuple=True)
    if model.variant != 'E3-a':
        point_column = encoded['layout'].point_starts[block_row] + point_column
    wanted = torch.arange(len(row['gps_seq']), device=point_column.device)
    if not torch.equal(point_column, wanted):
        raise ValueError('Decoder point indices differ from original trip alignment')
    raw = dict(traj_id=int(row['traj_id']), gen_road_seq=np.asarray(row['path']),
               real_road_seq=[], pred_percent=percent[mask].cpu().numpy(),
               pred_dxy=dxy[mask].cpu().numpy())
    gps = inverse_gps([raw], norm, roads)[0]['gps_traj']
    return point_errors(row['gps_seq'], gps)


@torch.inference_mode()
def collect_split(models, rows, labels, *, city, variant, table, native, roads, validation,
                  progress=None):
    """Keep singleton batches for the native stride path and both comparison arms."""
    ids, targets, controls = (labels[key] for key in ('traj_ids', 'labels', 'controls'))
    count = len(rows)
    if (not count or ids.shape != (count,) or targets.shape != (count, len(PROBE_TARGETS))
            or controls.shape != (count, len(CONTROL_FIELDS)) or np.any(np.diff(ids) <= 0)):
        raise ValueError('Expected one canonical frozen label and control row per native trip')
    if (set(models) != set(ARMS) or len({id(model) for model in models.values()}) != len(ARMS)
            or variant not in LAYOUTS
            or any(model.variant != variant or model.training for model in models.values())):
        raise ValueError('Two distinct frozen evaluation arms on the same E3 layout required')
    devices = {next(model.parameters()).device for model in models.values()}
    if len(devices) != 1:
        raise ValueError('Compare both arms on the same device')
    device = next(iter(devices))
    features = {arm: np.empty((count, FEATURES), dtype=np.float32) for arm in ARMS}
    val_codes = {arm: [] for arm in ARMS}
    val_errors = {arm: [] for arm in ARMS}
    supports = points = 0
    for i, item in enumerate(rows):
        row = item['record']
        if int(row['traj_id']) != ids[i]:
            raise ValueError('Native trip order differs from the authenticated label order')
        batch, speeds = collate_pair([item], table=table, city=city, variant=variant, **native)
        batch = {key: value.to(device) for key, value in batch.items()}
        support = int(batch['block_ids'][0, -1]) + 1
        supports += support
        points += len(row['gps_seq'])
        for arm in ARMS:
            model = models[arm]
            encoded = model.encode(batch['x'], batch['lengths'], batch['block_ids'],
                                   speeds[arm].to(device))
            codes = encoded['codes']
            if codes.shape != (support, len(CODEBOOK_SIZES)):
                raise ValueError('Observed code support differs from the common block layout')
            tokens = codes.cpu().numpy()
            features[arm][i] = rq_frequencies(tokens)
            if validation:
                val_codes[arm].append(tokens)
                val_errors[arm].append(decoded_errors(model, batch, encoded, codes, row,
                                                      native['z_score'], roads))
        if progress is not None and ((i + 1) % 256 == 0 or i + 1 == count):
            progress(i + 1, count)
    scores = {}
    for arm in ARMS:
        if validation:
            scores[arm] = dict(codebook=codebook_metrics(np.concatenate(val_codes[arm])),
                               gps=error_summary(val_errors[arm]))
            if (scores[arm]['codebook']['nonempty_supports'] != supports
                    or scores[arm]['gps']['points'] != points):
                raise ValueError('Endpoint scores must cover the common point and token populations')
    return dict(features=features, labels=targets[:, :2], controls=controls, scores=scores,
                trips=count, points=points, nonempty_supports=supports)


def compare_splits(train, validation):
    """Fit all Ridge coefficients and scales on TRAIN; score two targets on VAL."""
    train_y, val_y = train['labels'], validation['labels']
    train_controls, val_controls = train['controls'], validation['controls']
    prior_only = frozen_ridge(train_controls, train_y, val_controls, val_y)
    scores = {}
    for arm in ARMS:
        x = np.column_stack((train['features'][arm], train_controls))
        vx = np.column_stack((validation['features'][arm], val_controls))
        scores[arm] = dict(**validation['scores'][arm], probe=frozen_ridge(x, train_y, vx, val_y))
    a, r = (scores[name] for name in ARMS)
    gate = paired_gate(a['codebook'], r['codebook'], a['gps']['rmse_m'], r['gps']['rmse_m'],
                       a['probe'], r['probe'])
    return dict(scores=scores, prior_only_probe=prior_only, gate=gate,
                probe_targets=list(PROBE_TARGETS[:2]), probe_prior_controls=list(CONTROL_FIELDS),
                probe_feature='concatenated unit-normalized per-layer RQ histograms',
                population={name: {key: payload[key] for key in ('trips', 'points', 'nonempty_supports')}
                            for name, payload in [('train', train), ('validation', validation)]})
