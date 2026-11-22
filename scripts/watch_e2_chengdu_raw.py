#!/usr/bin/env python3
"""Dispatch the fixed Chengdu E2 raw-ID arm to the first eligible host."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, ssh, status


LAUNCHER = "scripts/run_e2_chengdu_qwen_phase.sh"
ATTEMPT = "20261122_attempt2"
HOSTS = (PRIMARY, BACKUP)

RUN = r"""
set -euo pipefail
tag=$1
shift
mkdir -p artifacts/logs
log=$(mktemp "artifacts/logs/${tag}.launcher.XXXXXXXX.log")
donefile="$log.exit"
nohup bash -c '
    donefile=$1
    shift
    if "$@"; then result=0; else result=$?; fi
    printf "%s\n" "$result" > "$donefile.tmp"
    mv "$donefile.tmp" "$donefile"
    exit "$result"
' bash "$donefile" "$@" </dev/null >>"$log" 2>&1 &
pid=$!
tick=$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null || true)
printf '%s\n' "$pid" "$tick" "$log" "$donefile"
"""

OBSERVE = r"""
set -euo pipefail
pid=$1
tick=$2
donefile=$3
if [[ -f "$donefile" ]]; then cat "$donefile"; exit; fi
stat=$(cat "/proc/$pid/stat" 2>/dev/null || true)
read -ra fields <<< "${stat##*) }"
if [[ ${fields[0]:-Z} != Z && ${fields[19]:-} == "$tick" ]]; then
    echo live
elif [[ -f "$donefile" ]]; then
    cat "$donefile"
else
    echo missing
fi
"""


def call(host, *args):
    return subprocess.check_output(ssh(host, *args), text=True, timeout=45).strip()


def exists(host, path):
    result = subprocess.run(ssh(host, "test", "-e", path), timeout=45)
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 0


def observe(host, job):
    pid, tick, log, donefile = job
    while True:
        try:
            state = call(host, "bash", "-c", OBSERVE, "bash", pid, tick, donefile)
        except (OSError, subprocess.SubprocessError):
            time.sleep(45)
            continue
        if state == "live":
            time.sleep(45)
        elif state.isdecimal():
            return int(state)
        else:
            raise RuntimeError(f"Worker {host}:{pid}/{tick} disappeared without a terminal receipt: {log}")


def launch(host, tag, command, outputs):
    # Commit-backed launchers have a final reservation and idle check before CUDA.
    # Any newly created artifact or journal blocks a same-attempt retry.
    idle = status(host)["idle"]
    for gpu in idle:
        job = call(host, "bash", "-c", RUN, "bash", tag, "bash", LAUNCHER, *command, "--gpu", str(gpu)).splitlines()
        if len(job) != 4:
            raise RuntimeError(f"Could not authenticate detached launch receipt on {host}: {job}")
        print(f"{host} GPU {gpu} {tag}, pid {job[0]}, log {job[2]}", flush=True)
        result = observe(host, job)
        if result == 0:
            return True
        if any(exists(host, path) for path in outputs):
            raise RuntimeError(f"{host} {tag} exited {result}; retained exact attempt artifacts at {job[2]}")
    return False


def training_paths(host):
    stem = f"stage3_e2_chengdu_raw_qwen_math_{host}_seed42_{ATTEMPT}"
    return stem, f"artifacts/checks/{stem}_engineering", f"artifacts/runs/chengdu/{stem}_sft", f"artifacts/checks/{stem}_sft_terminal.json"


def wait_training():
    while True:
        for host in HOSTS:
            stem, engineering, sft, terminal = training_paths(host)
            if launch(host, stem, ["train-raw", host], [engineering, sft, terminal, f"artifacts/logs/{stem}_engineering.log"]):
                return host, stem, sft, terminal
        time.sleep(45)


def validate(host, stem, sft, terminal, target):
    predictions = f"artifacts/inference/{stem}_{target}_val"
    tag = Path(predictions).name
    while not launch(host, tag, ["infer", "raw", sft, terminal, target, predictions],
                     [predictions, f"artifacts/logs/{tag}.log"]):
        time.sleep(45)
    if host == BACKUP:
        transfer = Path(__file__).with_name("transfer_stage2_portable_val.py")
        raw = subprocess.check_output([sys.executable, str(transfer), "--protocol", "e2",
                                       "--inference-run", predictions], text=True)
        receipt = json.loads(raw)
        if receipt["status"] != "verified" or receipt["inference"] != predictions or receipt["target"] != target:
            raise RuntimeError("Unexpected E2 transfer receipt")
        print(f"{target} raw predictions verified on 4090s: {receipt['inference_sha256']}", flush=True)
    score = f"artifacts/diagnostics/{stem}_{target}_score"
    subprocess.run(ssh(PRIMARY, "bash", "scripts/score_stage3_e2_chengdu_pilot10_val.sh",
                       target, "raw", predictions, score), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for host in HOSTS:
        print(call(host, "bash", LAUNCHER, "check", host), flush=True)
        print(f"{host} idle GPUs: {status(host)['idle']}", flush=True)
        if any(exists(host, path) for path in training_paths(host)[1:]):
            raise RuntimeError(f"{host} already has an owned raw attempt2; observe existing workflow")
    if args.check:
        return
    host, stem, sft, terminal = wait_training()
    for target in ("porto", "chengdu"):
        validate(host, stem, sft, terminal, target)


if __name__ == "__main__":
    main()
