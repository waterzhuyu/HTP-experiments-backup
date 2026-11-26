#!/usr/bin/env python3
"""Run the frozen Porto destination VAL arms when a primary GPU is idle."""

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from watch_stage2_porto_destination_fallback import ROOT, SCORE, SNAPSHOT, SNAPSHOT_SHA, STATUS, VARIANTS, paths


@contextmanager
def try_lock(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def get_status():
    return json.loads(subprocess.check_output([sys.executable, "-c", STATUS], cwd=ROOT, text=True, timeout=45))


def digest(path):
    return subprocess.check_output(["sha256sum", path], cwd=ROOT, text=True).split()[0]


def run_score(arm, inference_sha):
    inference, score, terminal = paths(arm)
    subprocess.run(["bash", "-c", SCORE, "bash", inference, inference_sha, terminal, digest(terminal),
                    SNAPSHOT, SNAPSHOT_SHA, score], cwd=ROOT, check=True)


def once(snapshot):
    locks = Path(ROOT) / "artifacts/gpu_locks"
    for arm in VARIANTS:
        state = snapshot["arms"][arm]
        if state["score"] != "absent":
            continue
        # A backup transfer or legacy primary runner owns these same reservations.
        if state["inference"] == "completed":
            with try_lock(locks / "stage2_val_dispatch_0.lock") as acquired:
                if acquired:
                    current = get_status()["arms"][arm]
                    if current["inference"] == "completed" and current["score"] == "absent":
                        run_score(arm, current["inference_sha256"])
                        return
            continue
        if state["inference"] != "absent" or state["readiness"] != "passed":
            continue
        for gpu in snapshot["idle"]:
            with try_lock(locks / f"stage2_val_dispatch_{gpu}.lock") as legacy:
                if not legacy:
                    continue
                with try_lock(locks / f"pilot10_dispatch_gpu_{gpu}.lock") as shared:
                    if not shared:
                        continue
                    current = get_status()
                    arm_state = current["arms"][arm]
                    if (gpu not in current["idle"] or arm_state["inference"] != "absent"
                            or arm_state["score"] != "absent"):
                        continue
                    print(f"4090s GPU {gpu} E3-{arm} destination VAL", flush=True)
                    result = subprocess.run(["bash", "scripts/run_stage2_porto_destination_val_3090s.sh",
                                             "infer", f"E3-{arm}", "attempt1", str(gpu)], cwd=ROOT)
                    if result.returncode != 0:
                        print(f"E3-{arm} launch exited {result.returncode}; observing original paths", flush=True)
                        return
                    completed = get_status()["arms"][arm]
                    if completed["inference"] != "completed" or not completed["inference_sha256"]:
                        raise RuntimeError(f"E3-{arm} did not publish a completed inference receipt")
                run_score(arm, completed["inference_sha256"])
                return


def monitor():
    last = None
    while True:
        try:
            snapshot = get_status()
            if snapshot != last:
                print(json.dumps(snapshot, sort_keys=True), flush=True)
                last = snapshot
            if all(x["score"] == "completed" for x in snapshot["arms"].values()):
                return
            once(snapshot)
        except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            print(f"Porto destination observation or command interrupted: {error}", flush=True)
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read readiness and GPU state without dispatching")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(get_status(), sort_keys=True), flush=True)
        return
    lock = Path(ROOT) / "artifacts/gpu_locks/stage2_porto_destination_primary_watcher.lock"
    with try_lock(lock) as acquired:
        if not acquired:
            raise RuntimeError("The Porto destination primary watcher is already active")
        monitor()


if __name__ == "__main__":
    main()
