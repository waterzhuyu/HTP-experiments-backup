"""Paired real-data engineering benchmark, not a formal H2 quality experiment.

Compare the frozen loop encoder to vectorized packing with the same full-size
model, longest TRAIN trips, seed and dropout. No optimizer update or quality fit.
Then profile larger microbatches to choose full-training resource configuration.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from pathlib import Path
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .h1_view_sources import _frozen_model
from .stage2_gpu_check import idle
from .stage2_native_data import NativeStage2Dataset, collate_native
from . import stage2_rqvae as rqmodule
from .stage2_encoder import encode_blocks


REFERENCE_REVISION = 'd63ba00b37fe06996a35935fa17ffd59b68a37d6'


def load_reference():
    path = ROOT / 'tests/stage2_loop_reference.py'
    expected = subprocess.check_output(['git', 'show', REFERENCE_REVISION +
        ':src/htp_reproduction/stage2_encoder.py'], cwd=ROOT, text=True)
    actual = path.read_text().split('\n', 2)[2]
    if expected != actual:
        raise AssertionError('Frozen benchmark reference differs from recorded Git revision')
    spec = importlib.util.spec_from_file_location('_stage2_loop_reference', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.encode_blocks


@contextmanager
def encoder_implementation(function):
    previous = rqmodule.encode_blocks
    rqmodule.encode_blocks = function
    try:
        yield
    finally:
        rqmodule.encode_blocks = previous


def geometry_bank(source):
    mbr = source['cfg']['mbr']
    rn = pd.read_csv(source['data'] / 'rn/edge_info.csv')
    geos = []
    for wkt in rn.geometry:
        geo = np.array(shapely.from_wkt(wkt).coords, dtype=np.float64)
        geo[:, 0] = (geo[:, 0] - mbr['min_lon']) / (mbr['max_lon'] - mbr['min_lon'])
        geo[:, 1] = (geo[:, 1] - mbr['min_lat']) / (mbr['max_lat'] - mbr['min_lat'])
        geos.append(torch.tensor(geo, dtype=torch.float32))
    return torch.nn.utils.rnn.pad_sequence(geos, batch_first=True), torch.tensor([len(x) for x in geos])


def one_pass(model, batch, function, capture=False):
    # Keep train-time dropout identical. No parameter update; RQ hit counters
    # are diagnostic buffers and do not influence the loss or predictions.
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with encoder_implementation(function), torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(**batch)
    if not torch.isfinite(out['loss']):
        raise FloatingPointError('Nonfinite loss')
    out['loss'].backward()
    torch.cuda.synchronize()
    result = dict(forward_backward_seconds=time.monotonic() - start,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        blocks=int(out['codes'].shape[0]), points=int(out['point_mask'].sum()),
        loss=float(out['loss'].detach()))
    tensors = None
    if capture:
        tensors = {k:out[k].detach().cpu().clone() for k in ['codes', 'percent', 'dxy', 'point_mask', 'loss']}
        tensors['gradients'] = {n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
        if not all(torch.isfinite(g).all() for g in tensors['gradients'].values()):
            raise FloatingPointError('Nonfinite gradient')
    del out
    return result, tensors


def compare_tensors(reference, actual):
    result = {}
    for key in ['codes', 'percent', 'dxy', 'point_mask', 'loss']:
        torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)
        result[key + '_exact'] = True
    a, b = actual['gradients'], reference['gradients']
    if a.keys() != b.keys():
        raise AssertionError('Trainable gradient keys differ')
    worst = 0.
    exact = 0
    for name in a:
        torch.testing.assert_close(a[name], b[name], atol=2e-5, rtol=2e-4, msg=name)
        worst = max(worst, float((a[name] - b[name]).abs().max()))
        exact += int(torch.equal(a[name], b[name]))
    return dict(**result, gradient_tensors=len(a), exact_gradient_tensors=exact,
                max_abs_gradient_difference=worst, gradient_atol=2e-5, gradient_rtol=2e-4)


def execute(args, r):
    r['initial_idle'] = idle(args.gpu)
    reference = load_reference()
    dataset = NativeStage2Dataset(f'artifacts/stage2_native/{args.city}_20261114_attempt1',
        'train', view='full_native', ambiguity_policy='earliest')
    source = dataset.source
    lengths = np.array([len(x['gps_seq']) for x in dataset.records])
    selected = np.argsort(-lengths, kind='stable')[:64]
    rows = [dataset[int(i)] for i in selected]
    bank, bank_lengths = geometry_bank(source)
    r.update(full_train_population_verified=len(dataset), selected_train_positions=selected.tolist(),
        selected_raw_rows=[int(dataset.indices[i]) for i in selected], selected_lengths=lengths[selected].tolist(),
        source_checkpoint_sha256=source['cr']['checkpoint_sha256'], source_sha256=source['evidence'].hashes,
        resolved_model_config=source['cfg'], source_training_revision=source['training']['git_revision'],
        train_normalization=source['prepared']['normalization'])
    base = _frozen_model(source, torch.device('cpu')).requires_grad_(True)
    r['launch_idle_recheck'] = idle(args.gpu)
    dump_json(args.output / 'run.json', r)
    gpu_started = time.monotonic()
    model = rqmodule.Stage2BlockRQVAE(base).train().cuda()
    r['results'] = {}
    for variant in ['E3-b', 'E3-c']:
        def batch_for(n):
            batch = collate_native(rows[:n], variant=variant, mbr=source['cfg']['mbr'],
                z_score=source['prepared']['normalization'], road_geo=bank, road_geo_lens=bank_lengths)['model_inputs']
            return {k:v.cuda() for k,v in batch.items()}
        batch = batch_for(8)
        # First executions include kernel initialization; exclude from timing.
        _, ref = one_pass(model, batch, reference, capture=True)
        _, actual = one_pass(model, batch, encode_blocks, capture=True)
        entry = dict(equivalence=compare_tensors(ref, actual), microbatch=8)
        del ref, actual
        measured = {'loop':[], 'vectorized':[]}
        for _ in range(3):
            for name, function in [('loop', reference), ('vectorized', encode_blocks)]:
                measured[name].append(one_pass(model, batch, function)[0])
        entry['paired_passes'] = measured
        entry['median_speedup'] = statistics.median(x['forward_backward_seconds'] for x in measured['loop']) / statistics.median(x['forward_backward_seconds'] for x in measured['vectorized'])
        del batch
        model.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache()
        entry['capacity_profile'] = []
        r['results'][variant] = entry
        dump_json(args.output / 'run.json', r)
        for n in [16, 32, 64]:
            profile = dict(microbatch=n, status='running')
            entry['capacity_profile'].append(profile)
            try:
                batch = batch_for(n)
                one_pass(model, batch, encode_blocks)  # shape warmup
                runs = [one_pass(model, batch, encode_blocks)[0] for _ in range(3)]
                profile.update(status='completed', passes=runs,
                    median_seconds=statistics.median(x['forward_backward_seconds'] for x in runs),
                    maximum_peak_mib=max(x['peak_allocated_mib'] for x in runs))
                print(json.dumps(dict(variant=variant, **profile)), flush=True)
            except torch.cuda.OutOfMemoryError:
                profile.update(status='capacity_limit_oom', error=traceback.format_exc())
                # A capacity probe failure is retained; never retry this size
                # or interpret it as a failed formal training experiment.
                break
            finally:
                if 'batch' in locals(): del batch
                model.zero_grad(set_to_none=True)
                gc.collect(); torch.cuda.empty_cache()
                dump_json(args.output / 'run.json', r)
        print(json.dumps(dict(variant=variant, equivalence=entry['equivalence'], speedup=entry['median_speedup'])), flush=True)
    torch.cuda.synchronize()
    r['gpu_seconds'] = time.monotonic() - gpu_started
    r['gpu_hours'] = r['gpu_seconds'] / 3600
    source['evidence'].recheck()
    r['status'] = 'completed'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--city', choices=['chengdu', 'porto'], required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rev = revision(); started = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('Explicit single physical GPU visibility required')
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(experiment_id=args.output.name, kind='stage2_vectorized_engineering_profile', status='running',
        formal_hypothesis_result=False, city=args.city, seed=42, git_revision=rev,
        reference_revision=REFERENCE_REVISION, started_utc=datetime.now(timezone.utc).isoformat(),
        gpu=args.gpu, output=str(args.output), precision='BF16 autocast, FP32 parameters',
        optimizer=None, optimizer_steps=0, selection='stable longest64 TRAIN; first8 paired comparison, first16/32/64 capacity profile',
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        source_code_sha256={n:sha256(ROOT / n) for n in ['src/htp_reproduction/stage2_encoder.py',
            'src/htp_reproduction/stage2_vector_check.py','src/htp_reproduction/stage2_rqvae.py',
            'src/htp_reproduction/stage2_native_data.py','tests/stage2_loop_reference.py','uv.lock']})
    dump_json(args.output / 'run.json', r)
    try:
        with claim_gpus([args.gpu]):
            execute(args, r)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['elapsed_seconds'] = time.monotonic() - started
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', r)


if __name__ == '__main__':
    main()
