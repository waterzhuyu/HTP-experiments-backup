#!/usr/bin/env python3
"""Fit the independently checked Chengdu START teacher and release features for E3-a E4."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from watch_e2_chengdu_raw import RUN, call, exists, observe
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status

INPUTS = "artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2"
INPUTS_SHA = "4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9"
PREFLIGHT = "artifacts/checks/stage3_chengdu_e4_e3a_start_alignment_preflight_seed42_20261122_attempt1.json"
FEATURES = "artifacts/diagnostics/stage3_chengdu_e4_pilot10_start_features_e3a_seed42_20261122_attempt1"
RELEASE = "artifacts/checks/stage3_chengdu_e4_e3a_start_alignment_release_seed42_20261122_attempt1.json"


def checksum(host, path):
    return call(host, "sha256sum", path).split()[0]


def json_record(host, file):
    return json.loads(call(host, "cat", file))


def own_job(host, tag, command, output, *, allow_unstarted=False):
    job = call(host, "bash", "-c", RUN, "bash", tag, *command).splitlines()
    if len(job) != 4:
        raise RuntimeError(f"Expected owned {host} job receipt: {job}")
    print(f"{host} {tag} pid {job[0]}/{job[1]}, log {job[2]}", flush=True)
    code = observe(host, job)
    if code == 0:
        return True
    if allow_unstarted and not exists(host, output):
        return False
    raise RuntimeError(f"{host} {tag} exited {code}; preserved output and {job[2]}")


def verify_queue():
    ready = json_record(PRIMARY, PREFLIGHT)
    if (ready["status"], ready["phase"], ready["teacher_inputs_sha256"],
            ready["train_trips"], ready["road_occurrences"]) != (
            "passed", "preflight", INPUTS_SHA, 51653, 1315307):
        raise ValueError("Exact Chengdu teacher/packet alignment preflight required")
    for host in (PRIMARY, BACKUP):
        if checksum(host, f"{INPUTS}/run.json") != INPUTS_SHA:
            raise ValueError(f"{host} has different frozen START inputs")
        print(f"{host} frozen inputs agree; idle GPUs {status(host)['idle']}", flush=True)


def fit():
    while True:
        for host in (PRIMARY, BACKUP):
            folder = f"artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_start_teacher_{host}_seed42_20261122_attempt1"
            if exists(host, folder):
                raise RuntimeError(f"{host} already owns a START teacher attempt1: {folder}")
            for gpu in status(host)["idle"]:
                launchable = call(host, "bash", "-c", """
if CUDA_VISIBLE_DEVICES='' uv run --frozen python -c 'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$1"     >/dev/null 2>&1; then echo yes; else echo no; fi
""", "bash", str(gpu))
                if launchable != "yes":
                    continue
                tag = Path(folder).name
                command = ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "OMP_NUM_THREADS=2",
                    "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false",
                    "uv", "run", "--frozen", "python", "-m", "htp_reproduction.stage3_e4_start_pilot10_teacher",
                    "--city", "chengdu", "--mode", "full", "--inputs", INPUTS, "--inputs-sha256", INPUTS_SHA,
                    "--output", folder, "--gpu", str(gpu)]
                if own_job(host, tag, command, folder, allow_unstarted=True):
                    return host, folder
        time.sleep(45)


def release(host, folder):
    file = f"{folder}/run.json"
    record = json_record(host, file)
    expected = dict(status="completed", city="chengdu", mode="full", seed=42, train_rows=51653,
                    optimizer_steps=12920, release_for_distillation=True, test_dispatch_allowed=False)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected eight complete audited Chengdu START epochs")
    teacher_sha = checksum(host, file)
    if host == BACKUP:
        path = Path(__file__).with_name("transfer_stage3_e4_teacher.py")
        output = subprocess.check_output([sys.executable, str(path), "--city", "chengdu", "--mode", "full",
                                          "--attempt", "1", "--teacher-sha256", teacher_sha], text=True)
        transfer = json.loads(output)
        if transfer["status"] != "verified" or transfer["teacher_sha256"] != teacher_sha:
            raise ValueError("Chengdu teacher transfer fingerprint differs")
    cpu = ["env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
           "MKL_NUM_THREADS=1", "TOKENIZERS_PARALLELISM=false", "nice", "-n", "10", "ionice", "-c", "3",
           "uv", "run", "--frozen", "python"]
    own_job(PRIMARY, Path(FEATURES).name, [*cpu, "-m", "htp_reproduction.stage3_e4_start_pilot10_features",
        "--city", "chengdu", "--mode", "full", "--teacher", folder,
        "--teacher-sha256", teacher_sha, "--output", FEATURES], FEATURES)
    features_sha = checksum(PRIMARY, f"{FEATURES}/run.json")
    own_job(PRIMARY, Path(RELEASE).stem, [*cpu, "scripts/check_stage3_chengdu_e4_start_alignment.py",
        "--output", RELEASE, "--features", FEATURES, "--features-sha256", features_sha], RELEASE)
    print(f"{PRIMARY} verified START release {RELEASE}: {checksum(PRIMARY, RELEASE)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify_queue()
    if not args.check:
        release(*fit())


if __name__ == "__main__":
    main()
