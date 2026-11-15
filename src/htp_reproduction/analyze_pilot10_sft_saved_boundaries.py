"""Read saved microtrace boundaries with independent CPU float64 equations; never train."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from .common import ROOT, dump_json, revision, sha256

SOURCES = ['src/htp_reproduction/analyze_pilot10_sft_saved_boundaries.py',
    'src/htp_reproduction/common.py', 'pyproject.toml', 'uv.lock']
RTOL, ATOL, CHUNK = 2e-4, 2e-6, 65536
PATHS = ('continuous_step2', 'restored_step2')
BOUNDARIES = ('preclip_gradients', 'postclip_gradients', 'before_optimizer', 'after_optimizer')
FLAGS = dict(release_gate=False, sft_release_allowed=False,
    original_failure_root_cause_established=False, automatic_retry_allowed=False,
    test_dispatch_allowed=False, full_dispatch_allowed=False, formal_hypothesis_result=False)


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


class Errors:
    """Reference-relative original tolerance, accumulated without large float64 copies."""
    def __init__(self):
        self.n = self.bad = self.nonexact = 0
        self.maximum = self.ratio = self.squared = 0.

    def add(self, reference, actual):
        if reference.shape != actual.shape: raise ValueError('Comparison shape differs')
        x, y = reference.double(), actual.double()
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()): raise ValueError('Nonfinite comparison')
        delta = (y - x).abs(); tol = ATOL + RTOL * x.abs()
        self.n += x.numel(); self.bad += int((delta > tol).sum()); self.nonexact += int((delta != 0).sum())
        if x.numel():
            self.maximum = max(self.maximum, float(delta.max()))
            self.ratio = max(self.ratio, float((delta / tol).max()))
            self.squared += float((delta * delta).sum())

    def result(self):
        return dict(elements=self.n, nonexact_elements=self.nonexact, violating_elements=self.bad,
            max_abs=self.maximum, max_tolerance_ratio=self.ratio, l2_error_float64=math.sqrt(self.squared),
            within_original_tolerance=self.bad == 0)


def pieces(*values):
    flats = [x.reshape(-1) for x in values]
    if any(x.shape != flats[0].shape for x in flats): raise ValueError('Boundary shapes differ')
    for start in range(0, flats[0].numel(), CHUNK):
        yield tuple(x[start:start + CHUNK] for x in flats)


def fp32(value, shape):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or value.dtype != torch.float32
            or list(value.shape) != shape or not value.is_contiguous()):
        raise ValueError('Owned contiguous CPU FP32 boundary required')
    for (x,) in pieces(value):
        if not bool(torch.isfinite(x).all()): raise ValueError('Nonfinite boundary')


def validate(trace, values):
    if trace.get('status') != 'returned' or trace.get('release_gate') is not False:
        raise ValueError('Returned non-releasing trace required')
    pre, post, before, after = [values[n] for n in BOUNDARIES]
    if set(before) != {'parameters', 'optimizer', 'scheduler'} or set(after) != set(before):
        raise ValueError('Named optimizer boundary fields differ')
    mapping = trace['optimizer_name_map']; names = [m['name'] for m in mapping]
    slots = [m['slot'] for m in mapping]
    if not names or len(set(names)) != len(names) or len(set(slots)) != len(slots):
        raise ValueError('Name-slot mapping must be bijective')
    if any(set(d) != set(names) for d in [pre, post, before['parameters'], after['parameters']]):
        raise ValueError('Incomplete named boundary coverage')
    bo, ao = before['optimizer'], after['optimizer']
    if set(bo) != {'state', 'param_groups'} or set(ao) != set(bo): raise ValueError('Optimizer fields differ')
    if (set(bo['state']) != set(slots) or set(ao['state']) != set(slots)
            or not exact(bo['param_groups'], ao['param_groups']) or not exact(before['scheduler'], after['scheduler'])):
        raise ValueError('Optimizer group/slot/scheduler coverage differs')
    used = set()
    for m in mapping:
        name, slot, shape = m['name'], m['slot'], m['shape']; gi, pi = m['group'], m['position']
        if type(gi) is not int or type(pi) is not int or gi < 0 or pi < 0 or (gi, pi) in used:
            raise ValueError('Invalid optimizer position')
        used.add((gi, pi))
        try: group = bo['param_groups'][gi]; actual_slot = group['params'][pi]
        except (IndexError, KeyError): raise ValueError('Invalid optimizer position') from None
        if actual_slot != slot or m['dtype'] != 'torch.float32': raise ValueError('Name-slot identity differs')
        # The reference is deliberately limited to the original non-AMSGrad AdamW contract.
        required = dict(weight_decay=1e-4, betas=(.9, .999), eps=1e-8,
            amsgrad=False, maximize=False, capturable=False, differentiable=False)
        if any(group.get(k) != v for k, v in required.items()): raise ValueError('Unsupported AdamW configuration')
        if not isinstance(group.get('lr'), float) or not math.isfinite(group['lr']) or group['lr'] < 0:
            raise ValueError('Invalid learning rate')
        if group['lr'] != trace['metrics']['learning_rate']: raise ValueError('Trace learning rate differs')
        for v in [pre[name], post[name], before['parameters'][name], after['parameters'][name]]: fp32(v, shape)
        for state in [bo['state'][slot], ao['state'][slot]]:
            if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}: raise ValueError('AdamW state fields differ')
            step = state['step']
            if not isinstance(step, torch.Tensor) or step.numel() != 1 or step.device.type != 'cpu':
                raise ValueError('Invalid AdamW step')
            if float(step) != int(float(step)) or float(step) < 1: raise ValueError('Invalid AdamW step')
            for key in ['exp_avg', 'exp_avg_sq']: fp32(state[key], shape)
            if bool((state['exp_avg_sq'] < 0).any()): raise ValueError('Negative second moment')
        if float(bo['state'][slot]['step']) != 1 or float(ao['state'][slot]['step']) != 2:
            raise ValueError('AdamW step did not advance exactly once')
    if used != {(gi, pi) for gi, g in enumerate(bo['param_groups']) for pi in range(len(g['params']))}:
        raise ValueError('Unmapped optimizer parameter')
    norms = [e['returned_norm'] for e in trace['events'] if e['stage'] == 'postclip']
    if (len(norms) != 1 or not math.isfinite(norms[0]) or norms[0] < 0
            or norms[0] != trace['metrics']['gradient_norm']): raise ValueError('Invalid recorded clipping norm')
    return mapping, norms[0]


def adam64(p, m, v, g, group, step):
    """Independent mathematical reference, not torch.optim or a CUDA operation replay."""
    p, m, v, g = [x.double() for x in (p, m, v, g)]
    b1, b2 = group['betas']
    m1 = b1 * m + (1. - b1) * g
    v1 = b2 * v + (1. - b2) * g.square()
    p1 = p * (1. - group['lr'] * group['weight_decay']) - group['lr'] * (m1 / (1. - b1 ** step)) / (
        (v1 / (1. - b2 ** step)).sqrt() + group['eps'])
    return p1, m1, v1


def reference_path(trace, values):
    mapping, recorded_norm = validate(trace, values)
    pre, post, before, after = [values[n] for n in BOUNDARIES]
    norm_sq = 0.
    for m in mapping:
        for (g,) in pieces(pre[m['name']]): norm_sq += float(g.double().square().sum())
    norm64 = math.sqrt(norm_sq); scale64 = min(1., 1. / (norm64 + 1e-6))
    # Match scalar FP32 arithmetic using the saved CUDA norm, without redoing its reduction.
    scalar32 = float(torch.clamp(1. / (torch.tensor(recorded_norm, dtype=torch.float32) + 1e-6), max=1.))
    results = {}
    for m in mapping:
        n, slot = m['name'], m['slot']; group = before['optimizer']['param_groups'][m['group']]
        bs, es = before['optimizer']['state'][slot], after['optimizer']['state'][slot]
        stats = {k: Errors() for k in ['clip_saved_norm_fp32', 'clip_float64_norm',
            'adam_parameter_float64', 'adam_exp_avg_float64', 'adam_exp_avg_sq_float64']}
        for g, h, p, p1, avg, sq, avg1, sq1 in pieces(pre[n], post[n], before['parameters'][n],
                after['parameters'][n], bs['exp_avg'], bs['exp_avg_sq'], es['exp_avg'], es['exp_avg_sq']):
            stats['clip_saved_norm_fp32'].add(g * scalar32, h)
            stats['clip_float64_norm'].add(g.double() * scale64, h)
            predicted = adam64(p, avg, sq, h, group, int(es['step']))
            for key, expected, actual in zip(['adam_parameter_float64', 'adam_exp_avg_float64',
                    'adam_exp_avg_sq_float64'], predicted, [p1, avg1, sq1]): stats[key].add(expected, actual)
        results[n] = {key: value.result() for key, value in stats.items()}
    return dict(recorded_cuda_norm=recorded_norm, norm_float64=norm64,
        recorded_minus_float64_norm=recorded_norm - norm64, saved_norm_fp32_scale=scalar32,
        float64_norm_scale=scale64, tensors=results)


def paired_reference(traces, values):
    for t, v in zip(traces, values): validate(t, v)
    if traces[0]['optimizer_name_map'] != traces[1]['optimizer_name_map']: raise ValueError('Paired name-slot identity differs')
    if any(traces[0][k] != traces[1][k] for k in ['sample_ids', 'supervised_tokens']): raise ValueError('Paired sample identity differs')
    if not exact(values[0]['before_optimizer'], values[1]['before_optimizer']):
        raise ValueError('Paired reference requires identical saved pre-optimizer state')
    result = {}
    before = values[0]['before_optimizer']
    for m in traces[0]['optimizer_name_map']:
        n, slot = m['name'], m['slot']; state = before['optimizer']['state'][slot]
        group = before['optimizer']['param_groups'][m['group']]; step = int(state['step']) + 1
        stats = {key: Errors() for key in ['parameter', 'exp_avg', 'exp_avg_sq']}
        a, b = [v['after_optimizer'] for v in values]
        actual_a = [a['parameters'][n], a['optimizer']['state'][slot]['exp_avg'], a['optimizer']['state'][slot]['exp_avg_sq']]
        actual_b = [b['parameters'][n], b['optimizer']['state'][slot]['exp_avg'], b['optimizer']['state'][slot]['exp_avg_sq']]
        for parts in pieces(before['parameters'][n], state['exp_avg'], state['exp_avg_sq'],
                values[0]['postclip_gradients'][n], values[1]['postclip_gradients'][n], *actual_a, *actual_b):
            p, avg, sq, ga, gb, *observed = parts
            pa, pb = adam64(p, avg, sq, ga, group, step), adam64(p, avg, sq, gb, group, step)
            for i, key in enumerate(stats): stats[key].add(pb[i] - pa[i], observed[i + 3].double() - observed[i].double())
        result[n] = {key: value.result() for key, value in stats.items()}
    return dict(common_before_optimizer_exact=True, delta_orientation='restored minus continuous',
        interpretation='Float64 predicted differences from saved postclip gradients versus observed differences; not causal CUDA replay or a release test.', tensors=result)


def reject_live(output):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try: argv = (p / 'cmdline').read_bytes().decode().strip('\0').split('\0')
        except (OSError, UnicodeError): continue
        for i, arg in enumerate(argv[:-1]):
            if arg == '--output' and Path(argv[i + 1]).resolve() == output: raise ValueError('Source producer is live')


def owned(value, parent):
    p = Path(value)
    if not p.is_absolute() or p != p.resolve() or not p.is_relative_to(parent): raise ValueError('Canonical owned path required')
    return p


def verify_source(review, output):
    source = owned(review['microtrace'], ROOT / 'artifacts/diagnostics')
    receipt = owned(review['receipt'], ROOT / 'artifacts/queues')
    if source == output or receipt != ROOT / 'artifacts/queues' / source.name / 'completion_receipt.json':
        raise ValueError('Source/receipt ownership differs')
    reject_live(source)
    pins = {str(source / 'run.json'): review['microtrace_run_sha256'], str(receipt): review['receipt_sha256']}
    def check(p, digest):
        if sha256(p) != digest: raise ValueError('Authenticated source SHA differs: ' + str(p))
        pins[str(p)] = digest
    for p, digest in list(pins.items()): check(Path(p), digest)
    r, receipt_record = [json.loads(Path(p).read_text()) for p in pins]
    if (r.get('kind') != 'pilot10_sft_microtrace_diagnostic' or r.get('status') != 'diagnostic_completed'
            or r.get('diagnosis') != 'replay_difference' or r.get('output') != str(source)
            or r.get('experiment_id') != source.name or r.get('immediate_restore_all_exact') is not True
            or any(r.get(k) is not v for k, v in FLAGS.items())): raise ValueError('Completed closed microtrace required')
    required = dict(kind='explicit_microtrace_completion_receipt', status='completed_with_replay_difference',
        experiment_id=source.name, exit_code=0, no_matching_process_after_exit=True,
        manifest_path=str(source / 'run.json'), manifest_sha256=review['microtrace_run_sha256'], git_revision=r['git_revision'],
        release_gate=False, sft_release_allowed=False, automatic_retry_allowed=False)
    if any(type(receipt_record.get(k)) is not type(v) or receipt_record[k] != v for k, v in required.items()):
        raise ValueError('Microtrace completion receipt differs')
    producer = r['source_code_sha256']
    if producer != review['producer_source_sha256'] or len(producer) != 52: raise ValueError('Complete 52-file producer closure required')
    for n, digest in producer.items():
        path = owned(str(ROOT / n), ROOT)
        if Path(n).is_absolute(): raise ValueError('Relative source inventory required')
        check(path, digest)
        if hashlib.sha256(subprocess.check_output(['git', 'show', r['git_revision'] + ':' + n], cwd=ROOT)).hexdigest() != digest:
            raise ValueError('Producer Git differs')
    evidence = r['evidence_files_sha256']
    expected = {'initial.pt', 'before_continuous_step2.pt', 'after_continuous_step2.pt', 'before_restore.pt',
        'after_restore.pt', 'after_restored_step2.pt', 'immediate_restore_comparison.json',
        'replay_all_state_comparison.json', 'replay_adapter_comparison.json', 'microtrace_comparison.json',
        'checkpoints/update_000001/checkpoint.json', 'checkpoints/update_000001/state.pt'}
    expected |= {path + '/' + name + '.pt' for path in PATHS for name in BOUNDARIES}
    expected |= {path + '/trace.json' for path in PATHS}
    if set(evidence) != expected: raise ValueError('Complete 22 evidence files required')
    for n, digest in evidence.items(): check(owned(str(source / n), source), digest)
    # Bind old failed/stop bytes without deserializing an earlier checkpoint.
    inputs = r['source_inputs_sha256']
    if len(inputs) != 3: raise ValueError('Original failed run/state/stop bindings required')
    failed_paths = [Path(n) for n in inputs if Path(n).name == 'run.json']
    stop_paths = [Path(n) for n in inputs if Path(n).name == 'stopped_engineering_failure_20261114.json']
    if len(failed_paths) != 1 or len(stop_paths) != 1: raise ValueError('Original failure identity missing')
    failed_path, stop_path = failed_paths[0], stop_paths[0]
    if str(failed_path.parent / 'checkpoints/update_000001/state.pt') not in inputs:
        raise ValueError('Original failed step1 binding differs')
    for n, digest in inputs.items(): check(owned(n, ROOT / 'artifacts'), digest)
    failed = json.loads(failed_path.read_text()); stop = json.loads(stop_path.read_text())
    if (failed.get('status') != 'failed' or failed.get('kind') != 'stage2_pilot10_sft_engineering'
            or failed.get('seed') != 42 or failed.get('data_fraction') != .1
            or failed.get('experiment_id') != r.get('source_experiment_id')
            or failed_path.parent.name != failed['experiment_id']): raise ValueError('Original failed pilot10 source differs')
    required_stop = dict(status='stopped_requires_review', automatic_retry_allowed=False,
        restart_original_queue_allowed=False, failed_experiment_id=failed['experiment_id'],
        failed_run_sha256=inputs[str(failed_path)])
    if any(type(stop.get(k)) is not type(v) or stop[k] != v for k, v in required_stop.items()):
        raise ValueError('Original stopped audit differs')
    for key in ['failure_files_sha256', 'controller_files_sha256']:
        if not stop.get(key): raise ValueError('Missing frozen stop inventory')
        for n, digest in stop[key].items(): check(owned(str(ROOT / n), ROOT / 'artifacts'), digest)
    runtime = stop_path.parent / 'runtime'
    if json.loads((runtime / 'state.json').read_text()).get('status') != 'stopped_requires_review':
        raise ValueError('Original failed controller is no longer stopped')
    reject_live(failed_path.parent); reject_live(runtime)
    traces, states = [], []
    for branch in PATHS:
        t = json.loads((source / branch / 'trace.json').read_text())
        if set(t['files']) != set(BOUNDARIES): raise ValueError('Boundary inventory differs')
        values = {}
        for n in BOUNDARIES:
            path = source / branch / (n + '.pt'); entry = t['files'][n]
            if entry != dict(path=str(path), sha256=evidence[branch + '/' + n + '.pt']): raise ValueError('Trace boundary binding differs')
            # Memory maps are read-only by usage. Every arithmetic operation is out-of-place.
            values[n] = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        traces.append(t); states.append(values)
    return traces, states, pins


@contextmanager
def cpu_slot():
    path = ROOT / 'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate_review(review, output, hashes):
    required = dict(kind='explicit_pilot10_saved_boundary_analysis_review', reviewed=True,
        new_analysis_id=output.name, output=str(output), source_code_sha256=hashes,
        automatic_retry_allowed=False, sft_release_allowed=False, original_numerical_gate_resolved=False)
    if any(type(review.get(k)) is not type(v) or review[k] != v for k, v in required.items()):
        raise ValueError('Explicit independent saved-boundary review required')
    if 'pilot10' not in output.name or not isinstance(review.get('review_note'), str) or not review['review_note'].strip():
        raise ValueError('Explicit new pilot10 ID and review note required')


def run_once(a):
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or Path.cwd() != ROOT
            or any(os.environ.get(n) != '1' for n in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'])):
        raise ValueError('ROOT cwd, empty CUDA and CPU1 environment required')
    output = owned(str(a.output), ROOT / 'artifacts/diagnostics'); review_path = owned(str(a.review), ROOT / 'configs')
    git = revision(); hashes = {n: sha256(ROOT / n) for n in SOURCES}
    review = json.loads(review_path.read_text()); validate_review(review, output, hashes)
    if subprocess.check_output(['git', 'show', git + ':' + str(review_path.relative_to(ROOT))], cwd=ROOT) != review_path.read_bytes():
        raise ValueError('Review must be committed unchanged')
    if any(p.name == output.name for p in (ROOT / 'artifacts').rglob('*')): raise ValueError('Existing output or attempt history')
    torch.set_num_threads(1)
    if torch.cuda.is_initialized(): raise ValueError('CPU analysis cannot initialize CUDA')
    with cpu_slot():
        output.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        record = dict(kind='pilot10_saved_boundary_cpu_analysis', status='running', experiment_id=output.name,
            output=str(output), started_utc=datetime.now(timezone.utc).isoformat(), git_revision=git,
            source_code_sha256=hashes, review_sha256=sha256(review_path), device='cpu', cpu_threads=1,
            model_constructions=0, forward_calls=0, optimizer_step_calls=0, gpu_hours=0,
            command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]], **FLAGS)
        dump_json(output / 'run.json', record)
        try:
            traces, states, pins = verify_source(review, output)
            record['source_inputs_sha256'] = pins
            for i, name in enumerate(PATHS):
                result = reference_path(traces[i], states[i]); dump_json(output / (name + '_reference.json'), result)
            result = paired_reference(traces, states); dump_json(output / 'paired_gradient_reference.json', result)
            for p, digest in pins.items():
                if sha256(p) != digest: raise ValueError('Source changed during read-only analysis')
            if torch.cuda.is_initialized() or any(sha256(ROOT / n) != h for n, h in hashes.items()):
                raise ValueError('CUDA initialized or analyzer source changed')
            record.update(status='analysis_completed', analyzed_boundary_files=8,
                result_files_sha256={p.name: sha256(p) for p in output.glob('*_reference.json')},
                limitation='Independent CPU FP64 equations and saved-norm FP32 scaling only; arithmetic order/precision differs from CUDA. No activation/backward localization, original root cause, independent CUDA clip/AdamW equivalence, resume, or SFT release.')
        except BaseException:
            record.update(status='analysis_failed', error=traceback.format_exc()); raise
        finally:
            record.update(elapsed_seconds=time.monotonic() - start, finished_utc=datetime.now(timezone.utc).isoformat())
            dump_json(output / 'run.json', record)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--review', required=True, type=Path); p.add_argument('--output', required=True, type=Path)
    return p


if __name__ == '__main__': run_once(parser().parse_args())
