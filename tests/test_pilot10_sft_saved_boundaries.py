import sys
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
from htp_reproduction import analyze_pilot10_sft_saved_boundaries as a


def fixture(scale=1., lr=6.172839506172839e-6, width=11, foreach=False):
    torch.manual_seed(42)
    params = [torch.nn.Parameter(torch.randn(2, width)), torch.nn.Parameter(torch.randn(3))]
    names = ['token_rows', 'lora_B']; gradients = [torch.randn_like(p) for p in params]
    opt = torch.optim.AdamW(params, lr=0., weight_decay=1e-4, foreach=foreach)
    # Step1 lr0 still updates moments; actual optimizer instance only in tests.
    for p, g in zip(params, gradients): p.grad = g.clone()
    opt.step(); opt.zero_grad(set_to_none=True); opt.param_groups[0]['lr'] = lr
    def state():
        return copy.deepcopy(dict(parameters=dict(zip(names, [p.detach().clone() for p in params])),
            optimizer=opt.state_dict(), scheduler={'last_epoch': 1}))
    before = state()
    for p, g in zip(params, gradients): p.grad = g.clone() * scale
    pre = {n: p.grad.clone() for n, p in zip(names, params)}
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    post = {n: p.grad.clone() for n, p in zip(names, params)}
    opt.step(); after = state()
    trace = dict(status='returned', release_gate=False, sample_ids=[11, 12], supervised_tokens=8,
        events=[dict(stage='postclip', returned_norm=norm)],
        metrics=dict(learning_rate=lr, gradient_norm=norm),
        optimizer_name_map=[dict(name=n, group=0, position=i, slot=i, shape=list(p.shape), dtype='torch.float32')
            for i, (n, p) in enumerate(zip(names, params))])
    return trace, dict(zip(a.BOUNDARIES, [pre, post, before, after]))


@pytest.mark.parametrize('scale', [0., .001, 1., 1000.])
@pytest.mark.parametrize('foreach', [False, True])
def test_reference_against_real_torch_adamw_and_clip(scale, foreach):
    trace, values = fixture(scale, foreach=foreach)
    original = copy.deepcopy(values); result = a.reference_path(trace, values)
    assert a.exact(values, original)
    for row in result['tensors'].values():
        assert row['clip_saved_norm_fp32']['nonexact_elements'] == 0
        assert all(x['within_original_tolerance'] for x in row.values())
    assert result['saved_norm_fp32_scale'] <= 1 and result['float64_norm_scale'] <= 1


def test_chunked_large_row_and_zero_lr(monkeypatch):
    monkeypatch.setattr(a, 'CHUNK', 7)
    trace, values = fixture(width=31, lr=0.)
    report = a.reference_path(trace, values)
    assert report['tensors']['token_rows']['adam_parameter_float64']['nonexact_elements'] == 0
    assert report['tensors']['token_rows']['adam_parameter_float64']['elements'] == 62


def test_zero_second_moment_epsilon_and_bias_correction():
    group = dict(betas=(.9, .999), lr=.001, weight_decay=1e-4, eps=1e-8)
    x = torch.tensor([0., 1e-10, -2.]); zero = torch.zeros_like(x)
    p, m, v = a.adam64(x, zero, zero, zero, group, 2)
    assert torch.equal(p, x.double() * (1 - .001 * 1e-4))
    assert torch.equal(m, zero.double()) and torch.equal(v, zero.double())
    # Scalar hand calculation independently fixes the bias-correction convention.
    p, m, v = a.adam64(torch.tensor([2.]), torch.tensor([.3]), torch.tensor([.4]), torch.tensor([.5]), group, 3)
    mm = .9 * float(torch.tensor(.3)) + .1 * .5
    vv = .999 * float(torch.tensor(.4)) + .001 * .25
    expected = 2 * (1 - .001 * 1e-4) - .001 * (mm / (1 - .9 ** 3)) / ((vv / (1 - .999 ** 3)) ** .5 + 1e-8)
    assert float(p) == pytest.approx(expected, abs=1e-15)


def test_paired_identical_and_changed_gradients():
    t, v = fixture(.001); u, w = fixture(.002)
    assert a.exact(v['before_optimizer'], w['before_optimizer'])
    changed = a.paired_reference([t, u], [v, w])
    assert changed['common_before_optimizer_exact']
    for row in changed['tensors'].values(): assert all(x['within_original_tolerance'] for x in row.values())
    same = a.paired_reference([t, t], [v, v])
    assert all(s['nonexact_elements'] == 0 for row in same['tensors'].values() for s in row.values())


@pytest.mark.parametrize('boundary,key', [('postclip_gradients', 'clip_saved_norm_fp32'),
    ('parameters', 'adam_parameter_float64'), ('exp_avg', 'adam_exp_avg_float64'), ('exp_avg_sq', 'adam_exp_avg_sq_float64')])
def test_reference_detects_separate_boundary_perturbations(boundary, key):
    t, v = fixture()
    if boundary == 'postclip_gradients': v[boundary]['token_rows'][0, 0] += .01
    elif boundary == 'parameters': v['after_optimizer'][boundary]['token_rows'][0, 0] += .01
    else: v['after_optimizer']['optimizer']['state'][0][boundary][0, 0] += .01
    r = a.reference_path(t, v)
    assert r['tensors']['token_rows'][key]['violating_elements'] > 0


@pytest.mark.parametrize('change', ['duplicate_name', 'duplicate_slot', 'wrong_slot', 'wrong_position', 'missing_gradient',
    'none_gradient', 'nan', 'dtype', 'shape', 'negative_moment', 'step', 'group_change', 'scheduler', 'lr',
    'unsupported_amsgrad', 'unsupported_maximize', 'norm', 'status'])
def test_invalid_boundary_contract_rejected(change):
    t, v = fixture(); name = 'token_rows'
    if change == 'duplicate_name': t['optimizer_name_map'][1]['name'] = name
    elif change == 'duplicate_slot': t['optimizer_name_map'][1]['slot'] = 0
    elif change == 'wrong_slot': t['optimizer_name_map'][0]['slot'] = 7
    elif change == 'wrong_position': t['optimizer_name_map'][0]['position'] = -1
    elif change == 'missing_gradient': del v['preclip_gradients'][name]
    elif change == 'none_gradient': v['preclip_gradients'][name] = None
    elif change == 'nan': v['preclip_gradients'][name][0, 0] = float('nan')
    elif change == 'dtype': v['preclip_gradients'][name] = v['preclip_gradients'][name].half()
    elif change == 'shape': v['preclip_gradients'][name] = v['preclip_gradients'][name].flatten()
    elif change == 'negative_moment': v['before_optimizer']['optimizer']['state'][0]['exp_avg_sq'][0, 0] = -1
    elif change == 'step': v['after_optimizer']['optimizer']['state'][0]['step'] += 1
    elif change == 'group_change': v['after_optimizer']['optimizer']['param_groups'][0]['lr'] *= 2
    elif change == 'scheduler': v['after_optimizer']['scheduler']['last_epoch'] += 1
    elif change == 'lr': t['metrics']['learning_rate'] *= 2
    elif change.startswith('unsupported_'):
        for side in ['before_optimizer', 'after_optimizer']:
            v[side]['optimizer']['param_groups'][0][change.removeprefix('unsupported_')] = True
    elif change == 'norm': t['events'][0]['returned_norm'] = float('nan')
    elif change == 'status': t['status'] = 'entered'
    with pytest.raises(ValueError): a.reference_path(t, v)


def test_paired_state_identity_cannot_be_assumed():
    t, v = fixture(); w = copy.deepcopy(v); w['before_optimizer']['parameters']['token_rows'][0, 0] += .01
    with pytest.raises(ValueError, match='identical'): a.paired_reference([t, t], [v, w])
    u = copy.deepcopy(t); u['sample_ids'].reverse()
    with pytest.raises(ValueError, match='sample'): a.paired_reference([t, u], [v, v])


def test_error_accumulator_uses_reference_denominator_and_rejects_nonfinite():
    e = a.Errors(); e.add(torch.tensor([0., 1.]), torch.tensor([3e-6, 1.0001]))
    assert e.result()['violating_elements'] == 1
    with pytest.raises(ValueError): e.add(torch.tensor([float('inf')]), torch.tensor([0.]))


def test_real_tiny_microtrace_saved_boundaries(tmp_path):
    from test_pilot10_sft_microtrace import probe
    probe(tmp_path)
    traces = [json.loads((tmp_path / branch / 'trace.json').read_text()) for branch in a.PATHS]
    values = [{n: torch.load(tmp_path / branch / (n + '.pt'), weights_only=True, mmap=True)
        for n in a.BOUNDARIES} for branch in a.PATHS]
    for t, v in zip(traces, values):
        r = a.reference_path(t, v)
        assert all(s['within_original_tolerance'] for row in r['tensors'].values() for s in row.values())
    assert a.paired_reference(traces, values)['common_before_optimizer_exact']


def source_fixture(tmp_path, monkeypatch):
    root = tmp_path / 'repo'; root.mkdir(); monkeypatch.setattr(a, 'ROOT', root)
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    source = root / 'artifacts/diagnostics/synthetic_pilot10_microtrace'; source.mkdir(parents=True)
    evidence = {}; source_hashes = {}
    for i in range(52):
        p = root / f'producer_{i}.py'; p.write_text('# synthetic producer\n'); source_hashes[p.name] = a.sha256(p)
    subprocess.run(['git', 'add', '.'], cwd=root, check=True)
    subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], cwd=root, check=True)
    git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    for branch in a.PATHS:
        folder = source / branch; folder.mkdir(); t, v = fixture(); t['files'] = {}
        for n in a.BOUNDARIES:
            p = folder / (n + '.pt'); torch.save(v[n], p); evidence[f'{branch}/{n}.pt'] = a.sha256(p)
            t['files'][n] = dict(path=str(p), sha256=a.sha256(p))
        a.dump_json(folder / 'trace.json', t); evidence[f'{branch}/trace.json'] = a.sha256(folder / 'trace.json')
    for n in ['initial.pt', 'before_continuous_step2.pt', 'after_continuous_step2.pt', 'before_restore.pt',
            'after_restore.pt', 'after_restored_step2.pt', 'immediate_restore_comparison.json',
            'replay_all_state_comparison.json', 'replay_adapter_comparison.json', 'microtrace_comparison.json',
            'checkpoints/update_000001/checkpoint.json', 'checkpoints/update_000001/state.pt']:
        p = source / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('never deserialized fixture'); evidence[n] = a.sha256(p)
    failed = root / 'artifacts/checks/failed_pilot10_engineering'
    failed.mkdir(parents=True)
    a.dump_json(failed / 'run.json', dict(kind='stage2_pilot10_sft_engineering', status='failed',
        seed=42, data_fraction=.1, experiment_id=failed.name))
    state = failed / 'checkpoints/update_000001/state.pt'; state.parent.mkdir(parents=True); state.write_text('never loaded failed state')
    stop_path = root / 'artifacts/queues/failed_queue/stopped_engineering_failure_20261114.json'
    controller = stop_path.parent / 'runtime/state.json'; a.dump_json(controller, dict(status='stopped_requires_review'))
    a.dump_json(stop_path, dict(status='stopped_requires_review', automatic_retry_allowed=False,
        restart_original_queue_allowed=False, failed_experiment_id=failed.name, failed_run_sha256=a.sha256(failed / 'run.json'),
        failure_files_sha256={str((failed / 'run.json').relative_to(root)): a.sha256(failed / 'run.json')},
        controller_files_sha256={str(controller.relative_to(root)): a.sha256(controller)}))
    source_inputs = {str(p): a.sha256(p) for p in [failed / 'run.json', state, stop_path]}
    r = dict(kind='pilot10_sft_microtrace_diagnostic', status='diagnostic_completed', diagnosis='replay_difference',
        output=str(source), experiment_id=source.name, immediate_restore_all_exact=True, git_revision=git,
        source_code_sha256=source_hashes, evidence_files_sha256=evidence, source_inputs_sha256=source_inputs, source_experiment_id=failed.name, **a.FLAGS)
    a.dump_json(source / 'run.json', r)
    receipt = root / 'artifacts/queues' / source.name / 'completion_receipt.json'
    a.dump_json(receipt, dict(kind='explicit_microtrace_completion_receipt', status='completed_with_replay_difference',
        experiment_id=source.name, exit_code=0, no_matching_process_after_exit=True, manifest_path=str(source / 'run.json'),
        manifest_sha256=a.sha256(source / 'run.json'), git_revision=git, release_gate=False, sft_release_allowed=False, automatic_retry_allowed=False))
    review = dict(microtrace=str(source), receipt=str(receipt), microtrace_run_sha256=a.sha256(source / 'run.json'),
        receipt_sha256=a.sha256(receipt), producer_source_sha256=source_hashes)
    return root, source, receipt, review


def test_sha_git_bound_reader_loads_only_eight_boundary_files(tmp_path, monkeypatch):
    root, source, receipt, review = source_fixture(tmp_path, monkeypatch)
    calls = []; original = a.torch.load
    def load(path, **kw):
        calls.append(Path(path).relative_to(source).as_posix())
        assert kw == dict(map_location='cpu', weights_only=True, mmap=True)
        return original(path, **kw)
    monkeypatch.setattr(a.torch, 'load', load)
    t, v, pins = a.verify_source(review, root / 'artifacts/diagnostics/new_pilot10_analysis')
    assert set(calls) == {b + '/' + n + '.pt' for b in a.PATHS for n in a.BOUNDARIES}
    assert a.paired_reference(t, v)['common_before_optimizer_exact'] and len(pins) == 80


@pytest.mark.parametrize('change', ['run_sha', 'receipt_sha', 'evidence_sha', 'producer_current', 'producer_git',
    'short_inventory', 'receipt_exit', 'outside', 'trace_binding'])
def test_source_chain_tampering_rejected_before_analysis(tmp_path, monkeypatch, change):
    root, source, receipt, review = source_fixture(tmp_path, monkeypatch)
    r = json.loads((source / 'run.json').read_text())
    if change == 'run_sha': review['microtrace_run_sha256'] = '0' * 64
    elif change == 'receipt_sha': review['receipt_sha256'] = '0' * 64
    elif change == 'evidence_sha': (source / 'initial.pt').write_text('changed')
    elif change == 'producer_current': (root / 'producer_0.py').write_text('# changed')
    elif change == 'producer_git': r['git_revision'] = 'does_not_exist'
    elif change == 'short_inventory': r['source_code_sha256'].pop('producer_0.py'); review['producer_source_sha256'] = r['source_code_sha256']
    elif change == 'receipt_exit':
        d = json.loads(receipt.read_text()); d['exit_code'] = 1; a.dump_json(receipt, d); review['receipt_sha256'] = a.sha256(receipt)
    elif change == 'outside': review['microtrace'] = str(tmp_path)
    elif change == 'trace_binding':
        p = source / 'continuous_step2/trace.json'; d = json.loads(p.read_text()); d['files']['preclip_gradients']['sha256'] = '0' * 64
        a.dump_json(p, d); r['evidence_files_sha256']['continuous_step2/trace.json'] = a.sha256(p)
    if change in ['producer_git', 'short_inventory', 'trace_binding']:
        a.dump_json(source / 'run.json', r); review['microtrace_run_sha256'] = a.sha256(source / 'run.json')
        d = json.loads(receipt.read_text()); d['manifest_sha256'] = review['microtrace_run_sha256']; d['git_revision'] = r['git_revision']
        a.dump_json(receipt, d); review['receipt_sha256'] = a.sha256(receipt)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        a.verify_source(review, root / 'artifacts/diagnostics/new_pilot10_analysis')


def test_real_process_output_is_live_but_source_reference_is_not(tmp_path):
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', '--output', str(tmp_path)])
    try:
        with pytest.raises(ValueError, match='live'): a.reject_live(tmp_path.resolve())
        a.reject_live((tmp_path / 'different').resolve())
    finally: p.terminate(); p.wait()


def test_review_requires_new_identity_original_gate_closed(tmp_path):
    output = tmp_path / 'new_pilot10_analysis'; hashes = {'synthetic.py': 'a' * 64}
    r = dict(kind='explicit_pilot10_saved_boundary_analysis_review', reviewed=True, new_analysis_id=output.name,
        output=str(output), source_code_sha256=hashes, automatic_retry_allowed=False,
        sft_release_allowed=False, original_numerical_gate_resolved=False, review_note='Synthetic review')
    a.validate_review(r, output, hashes)
    for key in ['sft_release_allowed', 'original_numerical_gate_resolved', 'automatic_retry_allowed']:
        bad = dict(r); bad[key] = True
        with pytest.raises(ValueError): a.validate_review(bad, output, hashes)
    with pytest.raises(SystemExit): a.parser().parse_args(['--rev', 'x', '--output', 'y'])


def run_fixture(tmp_path, monkeypatch):
    root = tmp_path / 'runrepo'; root.mkdir(); monkeypatch.setattr(a, 'ROOT', root); monkeypatch.chdir(root)
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']: monkeypatch.setenv(key, '1')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    for n in a.SOURCES:
        p = root / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('synthetic analyzer source')
    output = root / 'artifacts/diagnostics/new_pilot10_analysis'
    review = root / 'configs/review.json'
    a.dump_json(review, dict(kind='explicit_pilot10_saved_boundary_analysis_review', reviewed=True,
        new_analysis_id=output.name, output=str(output), source_code_sha256={n: a.sha256(root / n) for n in a.SOURCES},
        automatic_retry_allowed=False, sft_release_allowed=False, original_numerical_gate_resolved=False,
        review_note='Only synthetic component boundary execution'))
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    subprocess.run(['git', 'add', '.'], cwd=root, check=True)
    subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], cwd=root, check=True)
    monkeypatch.setattr(a, 'revision', lambda: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip())
    return root, SimpleNamespace(review=review, output=output)


def test_exclusive_output_and_failure_evidence_preserved(tmp_path, monkeypatch):
    root, args = run_fixture(tmp_path, monkeypatch)
    def fail(*args): raise ValueError('injected read-only source rejection')
    monkeypatch.setattr(a, 'verify_source', fail)
    with pytest.raises(ValueError, match='injected'): a.run_once(args)
    r = json.loads((args.output / 'run.json').read_text())
    assert r['status'] == 'analysis_failed' and r['model_constructions'] == r['forward_calls'] == r['optimizer_step_calls'] == 0
    assert all(r[k] is v for k, v in a.FLAGS.items())
    with pytest.raises(ValueError, match='Existing'): a.run_once(args)
    assert json.loads((args.output / 'run.json').read_text()) == r


def test_history_only_also_refuses_before_output(tmp_path, monkeypatch):
    root, args = run_fixture(tmp_path, monkeypatch)
    (root / 'artifacts/queues' / args.output.name).mkdir(parents=True)
    with pytest.raises(ValueError, match='Existing'): a.run_once(args)
    assert not args.output.exists()


def test_real_shared_cpu_lock_contention(tmp_path, monkeypatch):
    root = tmp_path / 'root'; monkeypatch.setattr(a, 'ROOT', root)
    path = root / 'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    with a.cpu_slot():
        code = 'import fcntl,sys; f=open(sys.argv[1],"a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)'
        child = subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True)
        assert child.returncode != 0 and b'BlockingIOError' in child.stderr
    assert subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True).returncode == 0


def test_completed_synthetic_run_keeps_all_release_flags_false(tmp_path, monkeypatch):
    root, args = run_fixture(tmp_path, monkeypatch); t, v = fixture()
    monkeypatch.setattr(a, 'verify_source', lambda *_: ([t, t], [v, v], {}))
    a.run_once(args)
    r = json.loads((args.output / 'run.json').read_text())
    assert r['status'] == 'analysis_completed' and r['analyzed_boundary_files'] == 8
    assert len(r['result_files_sha256']) == 3 and all(r[k] is v for k, v in a.FLAGS.items())
