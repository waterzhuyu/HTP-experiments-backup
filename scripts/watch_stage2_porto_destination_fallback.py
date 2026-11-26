#!/usr/bin/env python3
"""Use idle 3090s capacity for Porto destination VAL and score on 4090s."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from transfer_stage2_portable_val import ROOT


VARIANTS = ("a", "b", "c")
PRIMARY, BACKUP = "4090s", "3090s"
ATTEMPT, BACKUP_RETRY = "attempt1", "attempt2"
SNAPSHOT = "artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json"
SNAPSHOT_SHA = "f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf"

STATUS = r"""
import hashlib
import json
from pathlib import Path
import subprocess

def query(*fields):
    output = subprocess.check_output(
        ['nvidia-smi', *fields, '--format=csv,noheader,nounits'], text=True)
    return [[value.strip() for value in line.split(',')] for line in output.splitlines() if line.strip()]

def status(path):
    record = path / 'run.json' if path.suffix != '.json' else path
    if not record.exists():
        return 'creating' if path.exists() else 'absent'
    return json.loads(record.read_text()).get('status', 'creating')

active = {row[0] for row in query('--query-compute-apps=gpu_uuid,pid')}
idle = [int(index) for index, uuid, memory, utilization in query(
    '--query-gpu=index,uuid,memory.used,utilization.gpu')
    if uuid not in active and memory.isdecimal() and int(memory) <= 24 and utilization == '0']
arms = {}
def attempt_state(stem, attempt):
    inference = Path(f'artifacts/inference/{stem}_val_seed42_{attempt}')
    inference_status = status(inference)
    digest = (hashlib.sha256((inference / 'run.json').read_bytes()).hexdigest()
              if inference_status == 'completed' else None)
    return dict(inference=inference_status, inference_sha256=digest,
                readiness=status(Path(f'artifacts/checks/{stem}_val_backup_ready_seed42_{attempt}.json')))


for arm in 'abc':
    stem = f'stage2_porto_e3{arm}_destination_pilot10'
    first = attempt_state(stem, 'attempt1')
    retryable = False
    if first['inference'] == 'failed':
        inference = Path(f'artifacts/inference/{stem}_val_seed42_attempt1')
        record = json.loads((inference / 'run.json').read_text())
        error = record.get('error', '').strip().splitlines()
        retryable = (record.get('gpu_hours') == 0 and not (inference / 'predictions').exists()
                     and bool(error) and error[-1].startswith((
                         'RuntimeError: Real argv reserves GPU:',
                         'RuntimeError: GPU no longer idle; refusing CUDA allocation:',
                     )))
    arms[arm] = dict(**first, pre_cuda_refusal=retryable, retry=attempt_state(stem, 'attempt2'),
                     score=status(Path(f'artifacts/diagnostics/{stem}_portable_score_seed42_attempt1')))
print(json.dumps(dict(idle=idle, arms=arms)))
"""

LEASE = r"""
set -euo pipefail
test -z "$(git status --porcelain)"
arm=$1
resume_sha=$2
for gpu in 0 1 2 3 4 5 6 7; do
    exec {fd}>>"artifacts/gpu_locks/stage2_val_dispatch_$gpu.lock"
    flock -n "$fd" || { echo busy; exit 0; }
done
stem=stage2_porto_e3"${arm}"_destination_pilot10
inference=artifacts/inference/"$stem"_val_seed42_attempt1
score=artifacts/diagnostics/"$stem"_portable_score_seed42_attempt1
if [[ -e "$score" ]]; then
    echo started
    exit 0
fi
if [[ -e "$inference" ]]; then
    if [[ -z "$resume_sha" || ! -f "$inference/run.json" ||
          "$(sha256sum "$inference/run.json" | cut -d' ' -f1)" != "$resume_sha" ]]; then
        echo started
        exit 0
    fi
fi
echo acquired
cat >/dev/null
"""

SCORE = r"""
set -euo pipefail
inference=$1
inference_sha=$2
terminal=$3
terminal_sha=$4
snapshot=$5
snapshot_sha=$6
score=$7
test -z "$(git status --porcelain)"
test ! -e "$score"
mkdir -p artifacts/logs
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate \
    --mode score --inference-run "$inference" --inference-sha256 "$inference_sha" \
    --sft-verification "$terminal" --sft-verification-sha256 "$terminal_sha" \
    --snapshot "$snapshot" --snapshot-sha256 "$snapshot_sha" --output "$score" \
    >"artifacts/logs/${score##*/}.log" 2>&1
jq -e '.status == "completed" and .city == "porto" and .task == "destination"' "$score/run.json" >/dev/null
sha256sum "$score/run.json" "$score/metrics.json"
"""


def ssh(host, *argv):
    command = f"cd {shlex.quote(ROOT)} && {shlex.join(argv)}"
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", host, command]


def status(host):
    result = subprocess.check_output(ssh(host, "python3", "-c", STATUS), text=True, timeout=45)
    return json.loads(result)


@contextmanager
def primary_lease(arm, resume_sha=""):
    # The legacy waiters release these locks only when their complete inference/scoring chain exits.
    # Keeping stdin open holds the lease through the backup prediction transfer and scoring.
    with subprocess.Popen(ssh(PRIMARY, "bash", "-c", LEASE, "bash", arm, resume_sha),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as lease:
        try:
            response = lease.stdout.readline().strip()
            if response not in ("acquired", "started", "busy"):
                raise RuntimeError(f"Unexpected primary lease response for E3-{arm}: {response}")
            yield lease if response == "acquired" else None
        finally:
            lease.stdin.close()
            lease.wait()


def paths(arm, attempt=ATTEMPT):
    stem = f"stage2_porto_e3{arm}_destination_pilot10"
    return (f"artifacts/inference/{stem}_val_seed42_{attempt}",
            f"artifacts/diagnostics/{stem}_portable_score_seed42_{ATTEMPT}",
            f"artifacts/checks/{stem}_portable_math_4090s_seed42_sft_terminal_attempt1.json")


def dispatch(arm, gpu, lease, attempt=ATTEMPT):
    inference, _, _ = paths(arm, attempt)
    if status(PRIMARY)["idle"] or lease.poll() is not None:
        return True
    if gpu not in status(BACKUP)["idle"]:
        return False
    print(f"E3-{arm} backup inference on {BACKUP} GPU {gpu}", flush=True)
    runner = ("flock", "-n", "-E", "75", f"artifacts/gpu_locks/stage2_val_dispatch_{gpu}.lock",
              "flock", "-n", "-E", "75", f"artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock",
              "bash", "scripts/run_stage2_porto_destination_val_3090s.sh",
              "infer", f"E3-{arm}", attempt, str(gpu))
    command = r"""
set -euo pipefail
mkdir -p artifacts/logs
log=$(mktemp "artifacts/logs/$1.3090s_dispatch.XXXXXXXX.log")
shift
printf '%s\n' "$log"
if "$@" >>"$log" 2>&1; then
    exit 0
else
    code=$?
fi
if [[ "$code" == 1 ]] &&
   grep -qE '^RuntimeError: (Real argv reserves GPU:|GPU no longer idle; refusing CUDA allocation:)' "$log"; then
    exit 75
fi
exit "$code"
"""
    rc = subprocess.run(ssh(BACKUP, "bash", "-c", command, "bash", Path(inference).name, *runner)).returncode
    current = status(BACKUP)["arms"][arm]
    current = (current["retry"] if attempt == BACKUP_RETRY else current)["inference"]
    if current != "completed":
        if rc == 75 and current == "absent":
            print(f"E3-{arm} GPU {gpu} became unavailable before inference; checking other candidates", flush=True)
            return False
        if current in ("running", "creating"):
            print(f"E3-{arm} backup transport ended with a live or unsealed run; leaving its output intact", flush=True)
        else:
            print(f"E3-{arm} backup inference exited {rc}, status {current}; primary remains eligible", flush=True)
        return True
    finish(arm, lease, attempt)
    return True


def finish(arm, lease, attempt=ATTEMPT):
    if lease.poll() is not None:
        raise RuntimeError(f"Lost the primary lease while preparing E3-{arm} transfer")
    inference, score, terminal = paths(arm, attempt)
    tool = Path(__file__).resolve().with_name("transfer_stage2_portable_val.py")
    raw = subprocess.check_output([sys.executable, str(tool), "--inference-run", inference], text=True)
    receipt = json.loads(raw)
    if (receipt["status"] != "verified" or receipt["verification"] != terminal
            or receipt["transfer_manifest_sha256"] != SNAPSHOT_SHA or lease.poll() is not None):
        raise RuntimeError(f"E3-{arm} requires its own verified transfer and live primary lease")
    print(f"E3-{arm} backup prediction bytes verified on {PRIMARY}: {receipt['inference_sha256']}", flush=True)
    subprocess.run(ssh(PRIMARY, "bash", "-c", SCORE, "bash", inference, receipt["inference_sha256"],
                       terminal, receipt["sft_verification_sha256"], SNAPSHOT, SNAPSHOT_SHA, score), check=True)


def monitor(interval, check_only):
    last = None
    while True:
        try:
            primary, backup = status(PRIMARY), status(BACKUP)
            current = (primary, backup)
            if current != last or check_only:
                print(json.dumps({PRIMARY: primary, BACKUP: backup}, sort_keys=True), flush=True)
                last = current
            if check_only or all(primary["arms"][v]["score"] == "completed" for v in VARIANTS):
                return
            for arm in VARIANTS:
                enrolled = primary["arms"][arm]
                if enrolled["score"] != "absent":
                    continue
                first = backup["arms"][arm]
                attempt, stage = ((BACKUP_RETRY, first["retry"]) if first["pre_cuda_refusal"]
                                  else (ATTEMPT, first))
                if stage["inference"] == "completed" and (enrolled["inference"] == "absent"
                        or enrolled["inference_sha256"] == stage["inference_sha256"]):
                    with primary_lease(arm, stage["inference_sha256"]) as lease:
                        if lease:
                            finish(arm, lease, attempt)
                    break
                if (enrolled["inference"] == "absent" and not primary["idle"] and backup["idle"]
                        and stage["readiness"] == "passed" and stage["inference"] == "absent"):
                    with primary_lease(arm) as lease:
                        if lease:
                            for gpu in backup["idle"]:
                                if dispatch(arm, gpu, lease, attempt):
                                    break
                    break
        except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            if check_only:
                raise
            print(f"Observation or command interrupted: {error}", flush=True)
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report both hosts without reserving or dispatching")
    parser.add_argument("--interval", type=int, default=45)
    args = parser.parse_args()
    if args.interval < 15:
        parser.error("Use an observation interval of at least 15 seconds")
    monitor(args.interval, args.check)


if __name__ == "__main__":
    main()
