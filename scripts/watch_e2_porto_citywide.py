#!/usr/bin/env python3
"""Run the matched Porto-wide E2 arms on eligible idle GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

from watch_e2_chengdu_raw import call, exists
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned


HOSTS = (PRIMARY, BACKUP)
REPRESENTATIONS = ("raw", "factors")
LAUNCHER = "scripts/run_e2_porto_region_qwen_arm_20261122.sh"


def paths(rep, host):
    stem = f"stage3_e2_porto_{rep}_qwen_math_{host}_seed42_sft_attempt1"
    val = f"stage3_e2_porto_to_porto_{rep}_qwen_graph_val_seed42_20261122_attempt1"
    return (f"artifacts/runs/porto/{stem}", f"artifacts/inference/{val}",
            f"artifacts/diagnostics/{val}_scored")


def verify_ready():
    for host in HOSTS:
        for rep in REPRESENTATIONS:
            if any(exists(host, path) for path in paths(rep, host)):
                raise RuntimeError(f"Observe existing Porto E2 outputs before dispatch: {host} {rep}")
            print(f"{host} {rep} preflights\n{call(host, 'bash', LAUNCHER, '--check', 'porto', rep)}", flush=True)


def run_arm(rep, host, gpu):
    sft, inference, score = paths(rep, host)
    print(f"Porto citywide E2 {rep}: {host} GPU {gpu}", flush=True)
    run_owned(host, Path(sft).name, ["bash", LAUNCHER, "porto", rep, "--gpu", str(gpu), "1"], gpu=gpu)
    read_expected(host, f"{inference}/run.json", status="completed", operation="infer",
                  domain="porto", source_domain="porto", representation=rep,
                  requested=2422, completed_requests=2422, test_dispatch_allowed=False)
    result = read_expected(host, f"{score}/run.json", status="completed", operation="score",
                           domain="porto", source_domain="porto", representation=rep,
                           requested=2422, test_dispatch_allowed=False)
    if (result["metrics"]["validation_trips"] != 2422
            or result["prediction_sha256"] != digest(host, f"{inference}/run.json")):
        raise ValueError(f"Exact Porto score provenance required: {host} {score}")
    print(f"{host} {score} SHA-256 {digest(host, f'{score}/run.json')}", flush=True)


def monitor():
    pending = list(REPRESENTATIONS)
    active, failures = {}, []
    previous = None
    with ThreadPoolExecutor(max_workers=len(REPRESENTATIONS)) as pool:
        while pending or active:
            for rep, (_, _, job) in list(active.items()):
                if not job.done():
                    continue
                del active[rep]
                try:
                    job.result()
                except GpuUnavailable as error:
                    print(error, flush=True)
                    pending.append(rep)
                except Exception as error:
                    print(error, flush=True)
                    failures.append(str(error))
            if pending:
                try:
                    idle = {host: status(host)["idle"] for host in HOSTS}
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"Porto E2 GPU observation interrupted: {error}", flush=True)
                    time.sleep(45)
                    continue
                if idle != previous:
                    print(f"Porto citywide E2 idle GPUs: {idle}", flush=True)
                    previous = idle
                busy = {(host, gpu) for host, gpu, _ in active.values()}
                candidates = [(host, gpu) for host in HOSTS for gpu in idle[host] if (host, gpu) not in busy]
                for rep, (host, gpu) in zip(tuple(pending), candidates):
                    active[rep] = (host, gpu, pool.submit(run_arm, rep, host, gpu))
                    pending.remove(rep)
            if pending or active:
                time.sleep(45)
    if failures:
        raise RuntimeError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify_ready()
    if not args.check:
        monitor()


if __name__ == "__main__":
    main()
