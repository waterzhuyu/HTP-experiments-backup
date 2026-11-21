"""Score original and new detail heads on the same oracle native VAL support."""
import math

import numpy as np
from scipy.stats import wasserstein_distance
import shapely
import torch

from .official_metrics import official
from .stage2_generation_metrics import PhysicalPopulation, compare_physical, spatial_scores
from .stage3_e_detail_pilot10_cache import TRAIN_FIELDS, collect_trips
from .stage3_e_detail_pilot10_features import tangent_frame
from .stage3_e_detail_pilot10_heads import FlowHead, OFFSET_SCALE_M, flow_batch

BATCH_TRIPS = 32


def batches(indices):
    for start in range(0, len(indices), BATCH_TRIPS):
        yield indices[start:start + BATCH_TRIPS]


def projected_lateral(gps, ids, geometry, scale):
    result = np.empty(len(gps), dtype=np.float64)
    order = np.argsort(ids, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1, len(order)]
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        loc = order[start:end]
        road = ids[loc[0]]
        vertices = geometry[road]
        origin = vertices[0]
        line = shapely.LineString((vertices - origin) * scale)
        points = (gps[loc] - origin) * scale
        distance = shapely.line_locate_point(line, shapely.points(points))
        projected = shapely.get_coordinates(shapely.line_interpolate_point(line, distance))
        basis = tangent_frame(projected / scale + origin, ids[loc], geometry, scale)
        result[loc] = np.einsum('pi,pi->p', points - projected, basis[:, 1])
    return result


def lateral_acf(values, reset):
    segments = np.cumsum(reset)
    result = {}
    for lag in range(1, 6):
        valid = segments[lag:] == segments[:-lag]
        a, b = values[:-lag][valid], values[lag:][valid]
        rho = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and min(np.std(a), np.std(b)) > 1e-10 else None
        result[str(lag)] = dict(pairs=len(a), correlation=rho)
    return result


def paired_distribution(ref, sample, road_ids, pred_road_ids, times, offsets, reset, roads, city, scale):
    ref_rows, out_rows = [], []
    observed, predicted = PhysicalPopulation(city), PhysicalPopulation(city)
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        sl = slice(a, b)
        ref_rows.append((ref[sl], road_ids[sl], times[sl]))
        out_rows.append((sample[sl], pred_road_ids[sl], times[sl]))
        observed.add(ref[sl], times[sl])
        predicted.add(sample[sl], times[sl])
    spatial = spatial_scores(ref_rows, out_rows, roads, city)
    actual_pr = official.eval_gps2road_distance([x[0] for x in ref_rows], [x[1] for x in ref_rows], roads)
    sampled_pr = official.eval_gps2road_distance([x[0] for x in out_rows], [x[1] for x in out_rows], roads)
    geometry = [np.asarray(shapely.from_wkt(wkt).coords) for wkt in roads.geometry]
    lateral_ref = projected_lateral(ref, road_ids, geometry, scale)
    lateral_out = projected_lateral(sample, pred_road_ids, geometry, scale)
    acf_ref, acf_out = lateral_acf(lateral_ref, reset), lateral_acf(lateral_out, reset)
    error = {}
    for k, item in acf_ref.items():
        a, b = item['correlation'], acf_out[k]['correlation']
        error[k] = None if a is None or b is None else abs(a - b)

    column = 'road_type' if city == 'chengdu' else 'highway_type'
    classes = roads[column].fillna('unknown').astype(str).to_numpy()
    ref_class, out_class = classes[road_ids], classes[pred_road_ids]
    groups = {}
    for level in sorted(set(ref_class) | set(out_class)):
        a, b = lateral_ref[ref_class == level], lateral_out[out_class == level]
        groups[level] = dict(real_points=len(a), generated_points=len(b), sparse=min(len(a), len(b)) < 30,
            real_mean_m=float(a.mean()) if len(a) else None, generated_mean_m=float(b.mean()) if len(b) else None,
            real_variance_m2=float(a.var()) if len(a) else None, generated_variance_m2=float(b.var()) if len(b) else None,
            wasserstein_m=float(wasserstein_distance(a, b)) if len(a) and len(b) else None)
    return dict(spatial=spatial, physical=compare_physical(observed, predicted),
        signed_lateral_wasserstein_m=float(wasserstein_distance(lateral_ref, lateral_out)),
        lateral_real_mean_m=float(lateral_ref.mean()), lateral_generated_mean_m=float(lateral_out.mean()),
        lateral_real_variance_m2=float(lateral_ref.var()), lateral_generated_variance_m2=float(lateral_out.var()),
        pr_wasserstein_unrounded_m=float(wasserstein_distance(actual_pr, sampled_pr) * 1000),
        acf_reference=acf_ref, acf_generated=acf_out, acf_absolute_error=error, road_class=groups,
        assigned_road_agreement=float(np.mean(road_ids == pred_road_ids)),
        alignment='Full original VAL IDs and point times; reference and decoded GPS use their assigned roads. '
                  'ACF pairs within reset-delimited segments at observation-index lag, not equal temporal lag. '
                  'Local lateral uses city-metre projection; PR uses upstream geodesic distance. '
                  'HTP8 rounds predicted GPS to 6 decimals only.')


@torch.no_grad()
def evaluate(model, data, roads, city, scale):
    arrays, offsets = data
    center, ref, basis = (arrays[k] for k in ('center_lonlat', 'reference_lonlat', 'pred_basis'))
    model.eval()
    sample_generator = torch.Generator().manual_seed(42042)
    mean_generator = torch.Generator().manual_seed(42044)
    draws, means, sigmas = [], [], []
    nll = 0.
    for ids in batches(np.arange(len(offsets) - 1)):
        x, target, gap, reset = collect_trips(arrays, offsets, ids, TRAIN_FIELDS)
        target = target / OFFSET_SCALE_M
        if isinstance(model, FlowHead):
            features, _, mask = flow_batch(x, target, reset)
            mean, draw = model.draw(features, mask, sample_generator, mean_generator)
        else:
            mean, sigma = model(x)
            draw = model.sample(mean, sigma, gap, reset, sample_generator)
            if sigma is not None:
                sigmas.append(sigma.numpy() * OFFSET_SCALE_M)
                nll += float(model.loss(x, target, gap, reset)) * len(x)
        means.append(mean.numpy() * OFFSET_SCALE_M)
        draws.append(draw.numpy() * OFFSET_SCALE_M)
    mean, draws = np.concatenate(means), np.concatenate(draws)
    def reconstruct(local):
        return center + np.einsum('pij,pi->pj', basis, local) / scale
    gps_sample = reconstruct(draws)
    gps_mean = reconstruct(mean)
    gps_baseline = center + arrays['baseline_offset_m'] / scale
    def score(gps):
        return paired_distribution(ref, gps, arrays['ref_road_id'], arrays['pred_road_id'],
                                   arrays['timestamps_s'], offsets, arrays['reset'], roads, city, scale)
    def rmse(gps):
        return float(np.sqrt(np.square((gps - ref) * scale).sum(axis=1).mean()))
    sigma = np.concatenate(sigmas) if sigmas else None
    return dict(proposed=score(gps_sample), frozen_cartesian_baseline=score(gps_baseline),
        mean_gps_rmse_m=rmse(gps_mean), sample_gps_rmse_m=rmse(gps_sample),
        frozen_cartesian_gps_rmse_m=rmse(gps_baseline),
        local_mean_offset_rmse_m=float(np.sqrt(np.square(mean - arrays['target_local_m']).sum(axis=1).mean())),
        points=len(ref), trips=len(offsets) - 1, sample_seed=42042,
        mean_method='antithetic Monte Carlo 8, seed42044' if isinstance(model, FlowHead) else 'analytic conditional mean',
        meter_nll_per_coordinate=nll / len(ref) + math.log(OFFSET_SCALE_M) if sigmas else None,
        normalized_nll_per_coordinate=nll / len(ref) if sigmas else None,
        sigma_quantiles_m=np.quantile(sigma, [0, .01, .5, .99, 1]).tolist() if sigmas else None,
        sigma_lower_bound_fraction=float(np.mean(sigma <= .30001)) if sigmas else None,
        sigma_upper_bound_fraction=float(np.mean(sigma >= 99.999)) if sigmas else None,
        rho=model.correlation().tolist() if sigmas else None), gps_sample, gps_mean
