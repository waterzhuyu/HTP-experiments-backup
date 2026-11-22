import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def load_tool():
    path = Path(__file__).resolve().parents[1] / 'scripts/transfer_stage2_portable_val.py'
    spec = importlib.util.spec_from_file_location('transfer_stage2_portable_val', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive(items):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as stream:
        for name, contents in items.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(contents)
            stream.addfile(entry, io.BytesIO(contents))
    return buf.getvalue()


def test_transfer_is_atomic_on_bad_input_and_idempotent_on_retry(tmp_path):
    receive = load_tool().RECEIVE
    files = {'artifacts/checks/terminal.json': b'terminal', 'artifacts/inference/val/run.json': b'val'}
    expected = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    (tmp_path / 'artifacts').mkdir()

    def publish(data):
        return subprocess.run([sys.executable, '-c', receive, json.dumps(dict(files=expected))],
                              cwd=tmp_path, input=archive(data), capture_output=True)
    path = tmp_path / 'artifacts/inference/val/run.json'
    assert publish({next(iter(files)): b'terminal'}).returncode != 0
    assert sorted((tmp_path / 'artifacts').iterdir()) == []
    assert publish(files).returncode == 0
    inode = path.stat().st_ino
    assert publish(files).returncode == 0
    assert path.stat().st_ino == inode
    path.write_bytes(b'different')
    assert publish(files).returncode != 0
    assert path.read_bytes() == b'different'


def test_h4_transfer_binds_complete_predictions_and_their_same_arm_terminal(tmp_path):
    plan = load_tool().H4_PLAN
    inference = tmp_path / 'artifacts/inference/h4_val'
    inference.mkdir(parents=True)
    terminal = tmp_path / 'artifacts/checks/h4_terminal.json'
    terminal.parent.mkdir()

    def write(path, value):
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    scope = dict(city='porto', variant='E3-a', arm='g_only', seed=42, test_dispatch_allowed=False)
    training = tmp_path / 'artifacts/runs/porto/h4_sft'
    training.mkdir(parents=True)
    training_sha = write(training / 'run.json',
                         dict(scope, kind='stage4_pilot10_joint_sft_full', status='completed'))
    certificate = dict(scope, kind='stage4_pilot10_joint_sft_terminal', status='passed',
                       sft_run=str(training), sft_run_sha256=training_sha)
    terminal_sha = write(terminal, certificate)
    tasks = {}
    outputs = {}
    for name in ('given_route', 'origin_destination', 'destination', 'next_road', 'travel_type',
                 'congestion', 'abnormal_stop'):
        directory = inference / name
        directory.mkdir()
        journal = directory / 'batches.jsonl'
        chunk = directory / 'chunk_000000.parquet'
        journal_sha = write(journal, {'rows': 2})
        shard_sha = write(chunk, {'placeholder': 'transfer only checks byte integrity'})
        outputs[f'{name}/{journal.name}'] = journal_sha
        outputs[f'{name}/{chunk.name}'] = shard_sha
        tasks[name] = dict(rows=2, journal_sha256=journal_sha,
                           shards=[dict(path=str(chunk), rows=2, sha256=shard_sha)])
    manifest = inference / 'run.json'
    run = dict(scope, kind='stage4_pilot10_val_inference', status='completed', split='validation',
               gpu_hours=0.01, tasks=tasks, output_sha256=outputs, total_requested_predictions=14,
               sft_terminal=str(terminal), sft_terminal_sha256=terminal_sha)

    def export():
        write(manifest, run)
        return subprocess.run([sys.executable, '-c', plan, str(inference.relative_to(tmp_path))],
                              cwd=tmp_path, capture_output=True, text=True)

    completed = export()
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt['protocol'] == 'h4'
    assert receipt['sft_verification_sha256'] == terminal_sha
    assert len(receipt['files']) == 17
    assert receipt['files']['artifacts/runs/porto/h4_sft/run.json'] == training_sha

    tasks['next_road']['shards'][0]['rows'] = 1
    assert export().returncode != 0
    tasks['next_road']['shards'][0]['rows'] = 2
    run['sft_terminal_sha256'] = write(terminal, dict(certificate, arm='u_only'))
    assert export().returncode != 0
    run['sft_terminal_sha256'] = write(terminal, certificate)
    (inference / 'abnormal_stop/batches.jsonl').write_text('changed journal')
    assert export().returncode != 0


def test_e4_transfer_requires_complete_matched_producer_receipt(tmp_path):
    plan = load_tool().E4_PLAN
    inference = tmp_path / 'artifacts/inference/e4_next_road_val'
    predictions = inference / 'predictions'
    predictions.mkdir(parents=True)
    terminal = tmp_path / 'artifacts/checks/distill_terminal.json'
    terminal.parent.mkdir()

    def write(path, value):
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    scope = dict(city='porto', variant='E3-c', arm='distill', seed=42, packet_sha256='a' * 64,
                 test_dispatch_allowed=False)
    cert = dict(scope, kind='stage3_e4_pilot10_student_sft_terminal', status='passed',
                source_run_sha256='b' * 64)
    terminal_sha = write(terminal, cert)
    shards = []
    for offset in range(0, 2422, 256):
        chunk = predictions / f'chunk_{len(shards):06d}.parquet'
        n = min(256, 2422 - offset)
        shard_sha = write(chunk, {'row_count': n})
        shards.append(dict(path=str(chunk), rows=n, sha256=shard_sha))
    run = dict(scope, kind='stage3_e4_pilot10_eval', operation='infer', status='completed',
               task='next_road', split='validation', gpu_hours=0.1, requested=2422,
               completed_samples=2422, type_evaluation_allowed=False, language_request_only=True,
               source_sft_sha256=cert['source_run_sha256'], terminal_sha256=terminal_sha,
               command=['uv', '--terminal', str(terminal.relative_to(tmp_path))], shards=shards)

    def export():
        write(inference / 'run.json', run)
        return subprocess.run([sys.executable, '-c', plan, str(inference.relative_to(tmp_path))],
                              cwd=tmp_path, capture_output=True, text=True)

    cleared = export()
    assert cleared.returncode == 0, cleared.stderr
    receipt = json.loads(cleared.stdout)
    assert receipt['protocol'] == 'e4'
    assert receipt['sft_verification_sha256'] == terminal_sha
    assert len(receipt['files']) == len(shards) + 2

    run['terminal_sha256'] = write(terminal, dict(cert, source_run_sha256='c' * 64))
    assert export().returncode != 0
    run['terminal_sha256'] = write(terminal, cert)
    run['shards'] = shards[:-1]
    assert export().returncode != 0
    run['shards'] = shards
    run['type_evaluation_allowed'] = True
    assert export().returncode != 0


def test_poi_transfer_keeps_generation_horizon_and_matched_terminal(tmp_path):
    plan = load_tool().POI_PLAN
    inference = tmp_path / 'artifacts/inference/poi_given_route'
    prediction_dir = inference / 'predictions'
    prediction_dir.mkdir(parents=True)
    terminal = tmp_path / 'artifacts/checks/poi_terminal.json'
    terminal.parent.mkdir()

    def write(path, value):
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    scope = dict(arm='masked', task='given_route', seed=42, test_dispatch_allowed=False,
                 corpus_sha256='a' * 64)
    certificate = dict(scope, kind='stage3_porto_e_poi_pilot10_sft_terminal', status='passed',
                       source_run_sha256='b' * 64)
    run = dict(scope, kind='stage3_porto_e_poi_pilot10_eval', operation='infer',
               status='completed', city='porto', variant='E3-c', split='validation',
               gpu_hours=0.02, requested=2422, completed_samples=2422, max_new_tokens=768,
               terminal_sha256=write(terminal, certificate), sft_sha256=certificate['source_run_sha256'],
               command=['uv', '--terminal', str(terminal)], shards=[])
    for i, rows in enumerate((1024, 1024, 374)):
        path = prediction_dir / f'chunk_{i:06d}.parquet'
        run['shards'].append(dict(path=str(path), rows=rows, sha256=write(path, {'rows': rows})))

    def export():
        write(inference / 'run.json', run)
        return subprocess.run([sys.executable, '-c', plan, str(inference.relative_to(tmp_path))],
                              cwd=tmp_path, capture_output=True, text=True)

    complete = export()
    assert complete.returncode == 0, complete.stderr
    assert len(json.loads(complete.stdout)['files']) == 5
    run['max_new_tokens'] = 767
    assert export().returncode != 0
    run['max_new_tokens'] = 768
    run['terminal_sha256'] = write(terminal, dict(certificate, arm='poi'))
    assert export().returncode != 0


def test_e2_transfer_binds_approved_chengdu_and_porto_targets(tmp_path):
    plan = load_tool().E2_PLAN
    terminal = tmp_path / 'artifacts/checks/e2_terminal.json'
    terminal.parent.mkdir(parents=True)
    source = 'b' * 64
    corpus = 'a' * 64
    certificate = dict(kind='stage3_e2_pilot10_qwen_route_sft_terminal', status='passed',
                       test_dispatch_allowed=False, seed=42, source_domain='chengdu',
                       representation='raw', source_run_sha256=source, corpus_sha256=corpus)

    def write(path, value):
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    targets = (('chengdu', 'porto', 2422), ('chengdu', 'chengdu', 2605),
               ('porto_west', 'porto_east', 773))
    for source_domain, target, size in targets:
        certificate['source_domain'] = source_domain
        terminal_sha = write(terminal, certificate)
        inference = tmp_path / 'artifacts/inference' / target
        inference.mkdir(parents=True)
        ledger = inference / 'predictions.jsonl'
        ledger.write_text(''.join(json.dumps({'traj_id': n}) + '\n' for n in range(size)))
        run = dict(operation='infer', status='completed', split='validation', gpu_hours=0.02,
                   test_dispatch_allowed=False, seed=42, corpus_sha256=corpus,
                   terminal_sha256=terminal_sha, completed_requests=size,
                   command=['uv', '--terminal', str(terminal)],
                   predictions_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest())
        if target == 'porto':
            run.update(kind='stage3_e2_pilot10_cross_city_eval', sft_run_sha256=source,
                       contract=dict(source_domain=source_domain, target_domain=target,
                                     representation='raw', horizon=256, requested=size))
        else:
            run.update(kind='stage3_e2_pilot10_qwen_route_eval', sft_sha256=source, domain=target,
                       source_domain=source_domain, representation='raw', horizon=256, decode='graph',
                       requested=size)

        def export():
            write(inference / 'run.json', run)
            return subprocess.run([sys.executable, '-c', plan, str(inference.relative_to(tmp_path))],
                                  cwd=tmp_path, capture_output=True, text=True)

        complete = export()
        assert complete.returncode == 0, complete.stderr
        receipt = json.loads(complete.stdout)
        assert receipt['source'] == source_domain
        assert receipt['target'] == target
        assert receipt['sft_verification_sha256'] == terminal_sha
        assert len(receipt['files']) == 3
        run['completed_requests'] -= 1
        assert export().returncode != 0
        run['completed_requests'] += 1
        run['terminal_sha256'] = write(terminal, dict(certificate, representation='factors'))
        assert export().returncode != 0
        assert write(terminal, certificate) == terminal_sha
        if target == 'porto_east':
            run['terminal_sha256'] = terminal_sha
            run['source_domain'] = 'chengdu'
            assert export().returncode != 0
            run['source_domain'] = source_domain
            run['decode'] = 'syntax'
            assert export().returncode != 0
