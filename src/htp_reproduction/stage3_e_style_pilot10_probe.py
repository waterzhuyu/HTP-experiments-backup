"""Fit a 32-code trip style vocabulary and test endpoint leakage on pilot10 VAL."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage3_e3prime_pilot10_prior import TIMEZONES, observations, point_prior
from .stage3_e3prime_pilot10_source import load_prior
from .stage3_e5_pilot10_training import code_paths

SEED, CODES, BOOTSTRAPS = 42, 32, 2000
ACCURACY_MARGIN, LOG_SCORE_MARGIN = .01, .02
UPPER_QUANTILE = 1 - .05 / 4
DIRICHLET_STRENGTH = 100.
ZONE_QUANTILES = (.25, .50, .75)
FEATURES = (
    'log_relative_speed_mean', 'log_relative_speed_std', 'relative_stop_fraction',
    'log_absolute_acceleration_mean', 'log_absolute_acceleration_std',
)


def moments(values, weights):
    mean = np.average(values, weights=weights)
    return mean, np.sqrt(np.average(np.square(values - mean), weights=weights))


def style_features(seconds, speed, typical):
    """Pool a single trip with right-point road/time alignment and duration weights."""
    valid = (seconds > 0) & np.isfinite(speed) & (speed >= 0.) & (speed <= 60.)
    if not valid.any():
        return np.full(len(FEATURES), np.nan)
    ratio = speed[valid] / typical[1:][valid]
    weights = seconds[valid]
    ratio_mean, ratio_std = moments(np.log1p(ratio), weights)
    stop = np.average(ratio < .25, weights=weights)
    # Never compare across a rejected interval or a duplicate timestamp.
    adjacent = valid[:-1] & valid[1:]
    if not adjacent.any():
        return np.array([ratio_mean, ratio_std, stop, 0., 0.])
    midpoint_s = ((seconds[:-1] + seconds[1:]) * .5)[adjacent]
    accel = np.abs(np.diff(speed)[adjacent]) / midpoint_s
    accel_mean, accel_std = moments(np.log1p(accel), midpoint_s)
    return np.array([ratio_mean, ratio_std, stop, accel_mean, accel_std])


def collect(city, manifest, split, prior, expected_ids):
    dataset = PilotNativeDataset(city, manifest, split)
    features = np.empty((len(dataset), len(FEATURES)))
    endpoint = np.empty(len(dataset), dtype=np.int64)
    endpoint_xy = np.empty((len(dataset), 2))
    ids = np.empty(len(dataset), dtype=np.int64)
    for i, row in enumerate(observations(dataset)):
        roads, _, seconds, speed, typical = point_prior(row, prior, city)
        features[i] = style_features(seconds, speed, typical)
        ids[i], endpoint[i], endpoint_xy[i] = row['traj_id'], roads[-1], row['geometry'][-1]
    if not np.array_equal(ids, expected_ids):
        raise ValueError('Style features differ from the authenticated trajectory order')
    users = dataset.source['raw'].iloc[dataset.indices].user_id.to_numpy()
    evidence = dataset.source['evidence']
    evidence.recheck()
    return dict(ids=ids, features=features, endpoint=endpoint, endpoint_xy=endpoint_xy,
                user_index=np.unique(users, return_inverse=True)[1]), evidence.hashes.copy()


def assign(features, center, scale, codebook, fallback):
    valid = np.isfinite(features).all(axis=1)
    z = (features[valid] - center) / scale
    ids = np.full(len(features), fallback, dtype=np.int64)
    distances = np.square(z[:, None, :] - codebook[None, :, :]).sum(axis=2)
    ids[valid] = distances.argmin(axis=1)
    return ids, valid, distances.min(axis=1).mean()


def fit(features):
    usable = features[np.isfinite(features).all(axis=1)]
    center = usable.mean(axis=0)
    std = usable.std(axis=0)
    scale = np.where(std > 0, std, 1.)
    model = KMeans(n_clusters=CODES, n_init=10, max_iter=300, tol=1e-4,
                   algorithm='lloyd', random_state=SEED).fit((usable - center) / scale)
    # Sort semantic IDs lexicographically by center, with the first feature primary.
    codebook = model.cluster_centers_[np.lexsort(model.cluster_centers_.T[::-1])]
    ids, valid, _ = assign(features, center, scale, codebook, fallback=0)
    counts = np.bincount(ids[valid], minlength=CODES)
    if counts.min() == 0:
        raise ValueError('TRAIN fitting produced an empty style code')
    return center, scale, codebook, int(counts.argmax())


def zones(xy, cuts):
    return 4 * np.searchsorted(cuts[:, 0], xy[:, 0], side='right') + np.searchsorted(
        cuts[:, 1], xy[:, 1], side='right')


def upper_bound(delta, groups, rng):
    sums = np.bincount(groups, weights=delta)
    counts = np.bincount(groups)
    samples = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        sampled = rng.integers(len(counts), size=len(counts))
        samples[i] = sums[sampled].sum() / counts[sampled].sum()
    return float(np.quantile(samples, UPPER_QUANTILE))


def endpoint_probe(train_codes, train_y, val_codes, val_y, groups, classes):
    counts = np.zeros((CODES, classes), dtype=np.int64)
    np.add.at(counts, (train_codes, train_y), 1)
    marginal = counts.sum(axis=0)
    prior = (marginal + 1.) / (marginal.sum() + classes)
    probabilities = (counts + DIRICHLET_STRENGTH * prior) / (
        counts.sum(axis=1, keepdims=True) + DIRICHLET_STRENGTH)
    predictions = probabilities.argmax(axis=1)
    # Analytical expectation over uniform permutations of the actual VAL codes.
    # The observed priors, endpoints, predictions and denominator are fixed.
    code_frequencies = np.bincount(val_codes, minlength=CODES) / len(val_codes)
    correct = predictions[val_codes] == val_y
    null_correct = code_frequencies @ (predictions[:, None] == val_y)
    log_scores = np.log(probabilities[:, val_y])
    log_score = log_scores[val_codes, np.arange(len(val_y))]
    null_log_score = code_frequencies @ log_scores
    rng = np.random.default_rng(SEED)
    acc_bound = upper_bound(correct - null_correct, groups, rng)
    log_bound = upper_bound(log_score - null_log_score, groups, rng)
    return dict(validation_trips=len(val_y), validation_users=int(groups.max() + 1),
                train_endpoint_labels_observed=int(np.count_nonzero(marginal)),
                validation_unseen_endpoint_trips=int(np.count_nonzero(marginal[val_y] == 0)),
                accuracy=float(correct.mean()), permutation_accuracy=float(null_correct.mean()),
                marginal_majority_accuracy=float(np.mean(val_y == marginal.argmax())),
                accuracy_lift_ub=acc_bound, accuracy_lift=float(np.mean(correct - null_correct)),
                conditional_nll_nats=float(-log_score.mean()),
                permutation_nll_nats=float(-null_log_score.mean()),
                log_score_lift_nats=float(np.mean(log_score - null_log_score)), log_score_lift_ub=log_bound,
                passed=acc_bound <= ACCURACY_MARGIN and log_bound <= LOG_SCORE_MARGIN)


def execute(a, report, out):
    prior, labels, _, hashes = load_prior(a.prior, city=a.city, sha256=a.prior_report_sha256,
                                          manifest=a.manifest)
    table = prior['typical_mps']
    train, train_hashes = collect(a.city, a.manifest, 'train', table, labels['train']['traj_ids'])
    center, scale, codebook, fallback = fit(train['features'])
    cuts = np.quantile(train['endpoint_xy'], ZONE_QUANTILES, axis=0)
    codebook_path = out / 'train_codebook.npz'
    with codebook_path.open('xb') as handle:
        np.savez(handle, center=center, scale=scale, codebook=codebook, fallback=fallback,
                 endpoint_zone_cuts=cuts, feature_names=np.asarray(FEATURES))
    report.update(phase='evaluate_frozen_validation', codebook_sha256=sha256(codebook_path))
    dump_json(out / 'run.json', report)
    validation, val_hashes = collect(a.city, a.manifest, 'validation', table,
                                    labels['validation']['traj_ids'])
    for inputs in (train_hashes, val_hashes):
        for path, digest in inputs.items():
            if hashes.setdefault(path, digest) != digest:
                raise ValueError('Split or prior source changed: ' + path)
    table_outputs = {'train_codebook.npz': report['codebook_sha256']}
    code_arrays = {}
    for name, data in [('train', train), ('validation', validation)]:
        codes, valid, mse = assign(data['features'], center, scale, codebook, fallback)
        code_arrays[name] = codes
        count = np.bincount(codes, minlength=CODES)
        p = count[count > 0] / len(codes)
        report[name] = dict(trips=len(codes), unsupported_features=int((~valid).sum()),
                            code_counts=count.tolist(), active_codes=int(len(p)),
                            effective_codes=float(np.exp(-np.dot(p, np.log(p)))),
                            mean_squared_euclidean_error=float(mse))
        name_out = name + '_codes.npz'
        with (out / name_out).open('xb') as handle:
            np.savez(handle, traj_ids=data['ids'], style_codes=codes, supported=valid)
        table_outputs[name_out] = sha256(out / name_out)
    metrics = {}
    for name, train_y, val_y, classes in (
        ('road', train['endpoint'], validation['endpoint'], len(table)),
        ('zone', zones(train['endpoint_xy'], cuts), zones(validation['endpoint_xy'], cuts), 16),
    ):
        metrics[name] = endpoint_probe(code_arrays['train'], train_y, code_arrays['validation'],
                                       val_y, validation['user_index'], classes)
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError('Data or prior changed during the run')
    if sha256(codebook_path) != report['codebook_sha256']:
        raise ValueError('Frozen codebook changed during validation')
    report.update(endpoint_probe=metrics, endpoint_gate_passed=all(m['passed'] for m in metrics.values()),
                  source_sha256=hashes, output_sha256=table_outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=TIMEZONES, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--prior-report-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('This run requires empty CUDA visibility')
    torch.set_num_threads(1)
    commit = revision()
    code = set(code_paths(__file__)) | {'third_party/htp/stage4_evaluation.py',
        'src/htp_reproduction/stage3_e3prime_pilot10_prior.py',
        'src/htp_reproduction/stage3_e3prime_pilot10_source.py'}
    code_hashes = {p: sha256(ROOT / p) for p in sorted(code)}
    out = owned(a.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(kind='stage3_e_style_pilot10_endpoint_probe', status='running', phase='fit_train',
                  city=a.city, seed=SEED, data_fraction=.1, policy=POLICY,
                  test_dispatch_allowed=False, generation_evaluated=False, style_codes=CODES,
                  device='cpu', gpu_hours=0, git_revision=commit, features=FEATURES,
                  source_code_sha256=code_hashes, population_manifest=str(owned(a.manifest)),
                  prior=str(owned(a.prior)), prior_report_sha256=a.prior_report_sha256,
                  endpoint_gate=dict(accuracy_lift_margin=ACCURACY_MARGIN, log_score_lift_margin=LOG_SCORE_MARGIN,
                                     upper_quantile=UPPER_QUANTILE, user_cluster_bootstraps=BOOTSTRAPS),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out / 'run.json', report)
    try:
        with threadpool_limits(limits=1):
            execute(a, report, out)
        if any(sha256(ROOT / p) != digest for p, digest in code_hashes.items()):
            raise ValueError('Source code changed during the run')
        report.update(status='completed', phase='completed')
    except BaseException:
        report.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        report.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        dump_json(out / 'run.json', report)


if __name__ == '__main__':
    main()
