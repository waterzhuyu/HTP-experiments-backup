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
