"""Compare the three E-quant arms on paired, frozen pilot10 validation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from . import stage3_equant_pilot10_eval as native_producer
from . import stage3_equant_pilot10_generate as generation_producer
from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import required
from .stage3_e2_pilot10_route_sft import utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_equant_pilot10_sft import (
    CORPUS_RECONSTRUCTION_SHA256, CURRENT_RECONSTRUCTION_SHA256, RECONSTRUCTION_SOURCE, bound_corpus,
)


BOOKS = {'rq': (32, 64, 128, 256), 'vq512': (512,), 'fsq512': (512,)}
SCOPE = dict(status='completed', seed=42, split='validation', data_fraction=.1, test_dispatch_allowed=False)


def receipt(path, digest, evidence):
    evidence.check(path, digest)
    return json.loads(path.read_bytes())


def validate_value(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f'{label} does not agree with the underlying observations')


def native_metrics(folder, run, arm, ids, evidence):
    journal = folder / 'per_trip.jsonl'
    evidence.check(journal, run['per_trip_sha256'])
    books = BOOKS[arm]
    bits = sum((size - 1).bit_length() for size in books)
    errors = ('gps_mse_m2', 's_mse_m2', 'l_mse_m2')
    with journal.open() as file:
        rows = [json.loads(line) for line in file]
    if [row['traj_id'] for row in rows] != ids:
        raise ValueError('Native observations must exactly cover canonical VAL in order')
    for row in rows:
        if (type(row['points']) is not int or type(row['supports']) is not int
                or not 1 <= row['supports'] <= row['points']
                or row['code_symbols'] != len(books) * row['supports']
                or row['nominal_code_bits'] != bits * row['supports']
                or any(not math.isfinite(row[key]) or row[key] < 0 for key in errors)):
            raise ValueError('Invalid native support, bit allocation or squared error')
    layout = [(row['points'], row['supports']) for row in rows]
    points = sum(x[0] for x in layout)
    supports = sum(x[1] for x in layout)
    m = run['metrics']
    required(m, dict(supports=supports, nominal_bits_per_support=bits))
    required(m['gps'], dict(points=points))
    expected_rmses = (m['gps']['rmse_m'], m['s_rmse_m'], m['l_rmse_m'])
    for key, rmse in zip(errors, expected_rmses, strict=True):
        validate_value(rmse, math.sqrt(math.fsum(row['points'] * row[key] for row in rows) / points), key)
    validate_value(m['nominal_bits_per_trip'], bits * supports / len(ids), 'bits per trip')
    validate_value(m['code_symbols_per_trip'], len(books) * supports / len(ids), 'code symbols per trip')
    for size, book in zip(books, m['codebooks'], strict=True):
        hist = book['histogram']
        if len(hist) != size or sum(hist) != supports or any(type(x) is not int or x < 0 for x in hist):
            raise ValueError('Native histogram must count each support once per codebook')
        shares = [count / supports for count in hist if count]
        required(book, dict(book_size=size, used_codes=len(shares)))
        entropy = -math.fsum(p * math.log2(p) for p in shares)
        validate_value(book['entropy_bits'], entropy, 'codebook entropy')
        validate_value(book['max_share'], max(shares), 'codebook maximum share')
        validate_value(book['perplexity'], 2. ** entropy, 'codebook perplexity')
    return layout, m


def verify_native_code(run, evidence, paths):
    hashes = run['source_code_sha256']
    source = ROOT / RECONSTRUCTION_SOURCE
    if (RECONSTRUCTION_SOURCE not in paths
            or hashes.get(RECONSTRUCTION_SOURCE) != CORPUS_RECONSTRUCTION_SHA256
            or sha256(source) != CURRENT_RECONSTRUCTION_SHA256):
        return verify_code(run, evidence, paths=paths)

    # E-quant imports reconstruction helpers whose implementation is unchanged.
    # The pinned source revisions differ only in the standalone CPU CLI.
    if set(hashes) != set(paths):
        raise ValueError('Complete source inventory required')
    archived = subprocess.check_output(
        ['git', 'show', f'{run["git_revision"]}:{RECONSTRUCTION_SOURCE}'], cwd=ROOT,
    )
    if hashlib.sha256(archived).hexdigest() != CORPUS_RECONSTRUCTION_SHA256:
        raise ValueError('Reconstruction dependency differs from the native score producer Git')
    remaining = [name for name in paths if name != RECONSTRUCTION_SOURCE]
    verify_code({**run, 'source_code_sha256': {name: hashes[name] for name in remaining}},
                evidence, paths=remaining)
    evidence.check(source, CURRENT_RECONSTRUCTION_SHA256)


def audit_native(spec, arm, scope, manifest, manifest_sha, ids, ids_sha, evidence):
    folder, digest = owned(spec[0]), spec[1]
    run = receipt(folder / 'run.json', digest, evidence)
    required(run, dict(**SCOPE, **scope, kind='stage3_equant_pilot10_rate_distortion',
                       method=arm, population_policy=POLICY, processed_trips=len(ids), gpu_hours=0))
    source_paths = sorted(set(code_paths(native_producer.__file__)) | {'third_party/htp/stage3_traj_generation.py'})
    verify_native_code(run, evidence, source_paths)
    required(run['source_sha256'], {str(manifest / 'validation_traj_ids.npy'): ids_sha})
    key = 'population_manifest' if arm == 'rq' else 'manifest'
    required(run['model_provenance'], {key: str(manifest), key + '_sha256': manifest_sha})
    layout, metrics = native_metrics(folder, run, arm, ids, evidence)
    return run['model_provenance'], layout, metrics


def audit_generation(spec, arm, scope, control_sha, model, count, cap, evidence):
    folder, digest = owned(spec[0]), spec[1]
    scored = receipt(folder / 'run.json', digest, evidence)
    required(scored, dict(**SCOPE, **scope, kind=generation_producer.EVALUATION_KIND,
                          operation='score', task='given_route', quantizer=arm, requested=count))
    paths = sorted(set(code_paths(generation_producer.__file__)) | set(generation_producer.EXTRAS))
    verify_code(scored, evidence, paths=paths)
    input_path = owned(scored['command'][scored['command'].index('--inference') + 1])
    inference = receipt(input_path / 'run.json', scored['source_inference_sha256'], evidence)
    required(scored['source_sha256'], {str(input_path / 'run.json'): scored['source_inference_sha256']})
    required(inference, dict(**SCOPE, **scope, kind=generation_producer.INFERENCE_KIND,
                             operation='infer', task='given_route', quantizer=arm, max_new_tokens=cap,
                             requested_unique_samples=count, completed_samples=count, selected_unique_coverage=True,
                             control_corpus_sha256=control_sha))
    if inference['gpu_hours'] <= 0:
        raise ValueError('Completed GPU inference required')
    verify_code(inference, evidence, paths=paths)
    options = SimpleNamespace(sft_run=owned(inference['sft_run']), sft_sha256=inference['sft_sha256'],
                              terminal=owned(inference['terminal']), terminal_sha256=inference['terminal_sha256'])
    trained, _ = generation_producer.trained_inputs(options, evidence)
    required(trained, dict(**scope, quantizer=arm, corpus_sha256=inference['corpus_sha256'],
                           control_corpus_sha256=control_sha))
    corpus = bound_corpus(owned(trained['corpus']), trained['corpus_sha256'], evidence)
    if arm == 'rq':
        required(corpus['model_provenance'], {'checkpoint_sha256': model['checkpoint_sha256']})
    else:
        proof = corpus['model_provenance']
        producer = receipt(owned(proof['producer']) / 'run.json', proof['run_sha256'], evidence)
        if producer != model:
            raise ValueError('Native reconstruction and generated GPS must use the same trained quantizer')
    metrics = receipt(folder / 'metrics.json', scored['metrics_sha256'], evidence)
    if metrics != scored['metrics']:
        raise ValueError('Standalone generation metrics differ from the score receipt')
    required(metrics, dict(requested_samples=count, predicted_rows=count))
    return trained, corpus, metrics, inference['gpu_hours']


def calculate(args, evidence):
    scope = dict(city=args.city, variant=args.variant)
    control_path, control_sha = owned(args.rq_corpus[0]), args.rq_corpus[1]
    control = bound_corpus(control_path, control_sha, evidence)
    required(control, dict(**scope, quantizer='rq'))
    manifest = owned(control['population_manifest'])
    manifest_sha = control['model_provenance']['population_manifest_sha256']
    ids_path = manifest / 'validation_traj_ids.npy'
    ids_sha = evidence.check(ids_path, control['source_sha256'][str(ids_path)])
    ids = np.load(ids_path, allow_pickle=False)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) != control['counts']['validation']
            or not np.all(np.diff(ids) > 0)):
        raise ValueError('Expected the canonical frozen VAL sequence')
    ids = ids.tolist()
    maximum = control['splits']['train']['token_lengths']['target']['max']
    cap = 256 * math.ceil(maximum / 256)
    if cap < 1 or cap + control['splits']['validation']['token_lengths']['prefix']['max'] > control['context_capacity']:
        raise ValueError('Shared RQ generation cap exceeds the frozen VAL context budget')
    report = dict(validation_trips=len(ids), validation_ids_sha256=ids_sha, shared_generation_cap=cap, arms={})
    training_contract = None
    paired_layout = None
    native_arms = [arm for arm in BOOKS if getattr(args, arm + '_native')]
    for arm in native_arms:
        model, layout, metrics = audit_native(getattr(args, arm + '_native'), arm, scope, manifest, manifest_sha,
                                               ids, ids_sha, evidence)
        if arm == 'rq':
            paired_layout = layout
            required(control['model_provenance'], {'checkpoint_sha256': model['checkpoint_sha256']})
        elif layout != paired_layout:
            raise ValueError('Native point counts and support counts differ on individual VAL trips')
        arm_result = report['arms'][arm] = dict(native=metrics, generation=None,
                                               train_answer_lengths=control['splits']['train']['token_lengths']['target'])
        if args.mode == 'compare':
            trained, corpus, generated, gpu_hours = audit_generation(
                getattr(args, arm + '_generation'), arm, scope, control_sha, model, len(ids), cap, evidence)
            match = {k: trained[k] for k in ('budget', 'shared_vocabulary_sha256', 'training_config',
                                             'base_model_files_sha256')}
            match['data_order'] = {k: v for k, v in trained['data_order'].items() if k != 'target_tokens_sha256'}
            if arm == 'rq':
                training_contract = match
            elif match != training_contract:
                raise ValueError('Qwen data order, update budget, vocabulary, initialization or hyperparameters differ')
            required(corpus, {k: control[k] for k in ('population_manifest', 'counts')})
            for split in ('train', 'validation'):
                required(corpus['splits'][split], {'public_prefix_sha256': control['splits'][split]['public_prefix_sha256']})
            arm_result.update(generation=generated, inference_gpu_hours=gpu_hours,
                              train_answer_lengths=corpus['splits']['train']['token_lengths']['target'],
                              validation_answer_lengths=corpus['splits']['validation']['token_lengths']['target'],
                              per_epoch_target_tokens=trained['per_epoch_target_tokens'],
                              per_epoch_unpadded_context_tokens=trained['per_epoch_unpadded_context_tokens'])
    report['training_contract'] = training_contract
    if args.mode == 'compare':
        report['deltas'] = [
            paired_delta(report['arms'], arm, reference)
            for arm, reference in (('vq512', 'rq'), ('fsq512', 'rq'), ('fsq512', 'vq512'))
        ]
    elif args.mode == 'native-pair':
        report['deltas'] = [native_delta(report['arms'], arm, 'rq') for arm in native_arms[1:]]
    return report


def native_delta(arms, arm, reference):
    native, baseline = arms[arm]['native'], arms[reference]['native']
    return dict(
        arm=arm, reference=reference,
        nominal_bits_per_support=native['nominal_bits_per_support'] - baseline['nominal_bits_per_support'],
        gps_rmse_m=native['gps']['rmse_m'] - baseline['gps']['rmse_m'],
        s_rmse_m=native['s_rmse_m'] - baseline['s_rmse_m'],
        l_rmse_m=native['l_rmse_m'] - baseline['l_rmse_m'],
    )


def paired_delta(arms, arm, reference):
    generation, baseline = arms[arm]['generation'], arms[reference]['generation']
    return dict(
        **native_delta(arms, arm, reference),
        valid_generation_coverage=generation['valid_generation_coverage'] - baseline['valid_generation_coverage'],
        mean_generated_tokens=generation['mean_generated_tokens'] - baseline['mean_generated_tokens'],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'native-pair', 'compare'), required=True)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--variant', choices=native_producer.VARIANTS, required=True)
    parser.add_argument('--output', type=owned, required=True)
    for flag in ('rq-corpus', *(f'{arm}-native' for arm in BOOKS), *(f'{arm}-generation' for arm in BOOKS)):
        parser.add_argument('--' + flag, nargs=2, metavar=('PATH', 'SHA256'), required=flag in ('rq-corpus', 'rq-native'))
    args = parser.parse_args()
    extra_native = [args.vq512_native, args.fsq512_native]
    generations = [getattr(args, arm + '_generation') for arm in BOOKS]
    if args.mode == 'compare':
        if not all(extra_native + generations):
            parser.error('Compare mode requires all three generation receipts and both additional native receipts')
    elif any(generations) or any(extra_native) != (args.mode == 'native-pair'):
        parser.error('Native-pair mode requires an additional native receipt; baseline requires RQ only')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('CPU only')
    args.output.mkdir(parents=True, exist_ok=False)
    code = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    evidence = Evidence()
    record = dict(kind='stage3_equant_pilot10_paired_comparison', mode=args.mode, city=args.city, variant=args.variant,
                  git_revision=revision(), seed=42, gpu_hours=0, split='validation', data_fraction=.1, status='running',
                  test_dispatch_allowed=False, started_utc=utcnow(), source_code_sha256=code,
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(args.output / 'run.json', record)
    try:
        record['comparison'] = calculate(args, evidence)
        evidence.recheck()
        if any(sha256(ROOT / name) != digest for name, digest in code.items()):
            raise ValueError('Comparison code changed')
        record.update(status='completed', all_arms_compared=args.mode == 'compare', source_sha256=evidence.hashes)
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        record['finished_utc'] = utcnow()
        dump_json(args.output / 'run.json', record)


if __name__ == '__main__':
    main()
