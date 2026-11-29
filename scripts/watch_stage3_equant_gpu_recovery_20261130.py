#!/usr/bin/env python3
"""Recover the four E-quant arms interrupted by the 4090s idle recheck."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex

import watch_stage3_equant_pilot10 as queue


RESERVATION_REFUSAL = re.compile(
    r"(?:GPU no longer idle; refusing CUDA allocation: \(\d+, \d+\)"
    r"|Real argv reserves GPU: \d+|GPU \d+ is already claimed by this workspace)"
)
FRESH = "20261122_workflow_attempt"
MANIFESTS = {
    "rq": (0, "998bbdaba82ff45ff33e2da813a3f818f774a09778a1f0ed1f09e563cf2309b8"),
    "fsq512": (3, "02378637e67cbc5e43b4159622f782a2816007b76830eb6382726126c525c116"),
}
RQ_SCORE = "bef46bb88830fdffe3441a10e307dd54169e2a4b20338a0b1100db8bfb53dfea"
GPU_PYTHON = ("uv", "run", "--frozen", "python", "-m", "htp_reproduction.stage3_equant_pilot10_sft")


class RecoveryArm(queue.Arm):
    native_retries = None
    next_sft_attempt = 2
    selected_sft = None
    inference_attempt = 1
    engineering = None

    def native_output(self, host):
        counter = (self.native_retries or {}).get(host, 2)
        attempt = f"20261122_{host}_workflow_attempt{counter}"
        return attempt, f"artifacts/runs/{self.city}/stage3_equant_{self.city}_e3a_{self.method}_pilot10_seed42_{attempt}_tokenizer"

    @property
    def run(self):
        return super().run if self.selected_sft is None else f"artifacts/runs/{self.city}/{self.selected_sft}_sft"

    @property
    def terminal(self):
        if self.selected_sft is None:
            return super().terminal
        return f"artifacts/checks/{self.selected_sft}_sft_terminal.json"

    @property
    def inference(self):
        path = super().inference
        return path if self.inference_attempt == 1 else f"{path}_retry{self.inference_attempt}"


def get_record(host, path):
    return json.loads(queue.call(host, "cat", path + "/run.json"))


def cpu_guard_rejection(arm, host, path):
    if not queue.exists(host, path + "/run.json"):
        return False
    receipt = get_record(host, path)
    return (receipt.get("status") == "failed" and receipt.get("city") == arm.city
            and receipt.get("quantizer") == arm.method and receipt.get("gpu_hours") == 0
            and not receipt.get("optimizer_steps") and not receipt.get("physical_optimizer_updates")
            and receipt.get("test_dispatch_allowed") is False
            and RESERVATION_REFUSAL.search(receipt.get("error", "")) is not None)


def launcher_refusal(host, gpu, output, error):
    """Recognize an idle check before the immutable run directory was created."""
    tag = re.escape(Path(output).name)
    log = str(error).partition(" failed, see ")[2]
    if (not re.fullmatch(rf"artifacts/logs/{tag}\.launcher\.[A-Za-z0-9]+\.log", log)
            or queue.exists(host, output)):
        return False
    status = queue.call(host, "cat", log + ".exit")
    tail = queue.call(host, "tail", "-n", "1", log)
    if status == "3":
        return tail == f"GPU {gpu} is occupied."
    return status == "1" and RESERVATION_REFUSAL.fullmatch(tail.removeprefix("RuntimeError: ")) is not None


def restore_native(arm, host, gpu):
    attempt, output = arm.native_output(host)
    try:
        queue.run_owned(host, Path(output).name,
                        ["bash", queue.NATIVE, arm.city, arm.method, str(gpu), attempt], gpu=gpu)
    except RuntimeError as error:
        if cpu_guard_rejection(arm, host, output):
            arm.native_retries[host] = arm.native_retries.get(host, 2) + 1
            raise queue.GpuUnavailable(f"{host}: retained pre-CUDA refusal at {output}; fresh attempt queued") from None
        if launcher_refusal(host, gpu, output, error):
            raise queue.GpuUnavailable(f"{host}: GPU {gpu} reoccupied before {output}") from None
        raise
    return queue.completed_native(arm, host, output)


def engineering_receipt(arm, host, gpu, engineering):
    row = queue.read_expected(host, engineering + "/run.json", mode="engineering", status="completed",
                              city=arm.city, quantizer=arm.method, gpu=gpu, seed=42, test_dispatch_allowed=False)
    if not row["checkpoint_replay"]["passed"]:
        raise RuntimeError(f"{host} engineering replay did not pass: {engineering}")
    return row


def restore_sft(arm, host, gpu):
    attempt = arm.next_sft_attempt
    arm.next_sft_attempt += 1
    stem = arm.stem.removesuffix(queue.ATTEMPT) + FRESH + str(attempt)
    fit = f"artifacts/runs/{arm.city}/{stem}_sft"
    terminal = f"artifacts/checks/{stem}_sft_terminal.json"
    existing = arm.engineering.get((host, gpu))
    engineering = existing or f"artifacts/checks/{stem}_engineering"
    control = queue.corpus(arm.city)
    if arm.method == "rq":
        corpus_args = ["--corpus", control, "--corpus-sha256", queue.CORPUS_SHA[arm.city]]
    else:
        corpus_args = ["--corpus", arm.candidate, "--corpus-sha256", queue.digest(host, arm.candidate + "/run.json"),
                       "--control-corpus", control, "--control-corpus-sha256", queue.CORPUS_SHA[arm.city]]
    launch = ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
              "OPENBLAS_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false", *GPU_PYTHON, *corpus_args, "--gpu", str(gpu)]
    full = [*launch, "--mode", "full", "--engineering-run", engineering, "--output", fit]
    command = full
    if not existing:
        eng = [*launch, "--mode", "engineering", "--output", engineering]
        command = ["bash", "-c", shlex.join(eng) + " && " + shlex.join(full)]
    try:
        queue.run_owned(host, stem + "_sft", command, gpu=gpu)
    except RuntimeError:
        if cpu_guard_rejection(arm, host, fit):
            engineering_receipt(arm, host, gpu, engineering)
            arm.engineering[(host, gpu)] = engineering
            raise queue.GpuUnavailable(f"{host}: retained pre-CUDA refusal at {fit}; fresh attempt queued") from None
        if not existing and cpu_guard_rejection(arm, host, engineering):
            raise queue.GpuUnavailable(f"{host}: retained pre-CUDA refusal at {engineering}; fresh attempt queued") from None
        raise

    queue.read_expected(host, fit + "/run.json", status="completed", mode="full",
                        city=arm.city, quantizer=arm.method, test_dispatch_allowed=False)
    sha = queue.digest(host, fit + "/run.json")
    queue.run_owned(host, Path(terminal).stem, [*queue.CPU,
                    "-m", "htp_reproduction.verify_stage3_equant_pilot10_sft",
                    "--sft-run", fit, "--sft-run-sha256", sha, "--output", terminal])
    queue.read_expected(host, terminal, status="passed", source_run_sha256=sha, test_dispatch_allowed=False)
    arm.selected_sft = stem
    arm.sft_host = host
    return "infer"


def recover_phase(arm, host, gpu):
    if arm.phase == "native":
        return restore_native(arm, host, gpu)
    if arm.phase == "sft":
        return restore_sft(arm, host, gpu)
    if arm.phase == "infer":
        try:
            return original_execute(arm, host, gpu)
        except RuntimeError as error:
            if cpu_guard_rejection(arm, host, arm.inference):
                arm.inference_attempt += 1
                raise queue.GpuUnavailable(f"{host}: retained pre-CUDA inference refusal; fresh attempt queued") from None
            if launcher_refusal(host, gpu, arm.inference, error):
                raise queue.GpuUnavailable(f"{host}: GPU reoccupied before inference created output") from None
            raise
    return original_execute(arm, host, gpu)


def readiness():
    baseline = queue.Arm("chengdu", "rq", "complete", attempt=FRESH + "2")
    result = baseline.score + "/run.json"
    queue.read_expected(queue.PRIMARY, result, status="completed", quantizer="rq", requested=2605,
                        city="chengdu", seed=42, test_dispatch_allowed=False)
    if queue.digest(queue.PRIMARY, result) != RQ_SCORE:
        raise RuntimeError("Chengdu completed RQ score differs")
    others = [
        RecoveryArm("chengdu", "vq512", "native"),
        RecoveryArm("chengdu", "fsq512", "native"),
        RecoveryArm("porto", "rq", "sft"),
        RecoveryArm("porto", "fsq512", "sft", fit_host=queue.BACKUP, backup_ready=True),
    ]
    fsq = others[-1]
    _, fsq.fit = queue.Arm("porto", "fsq512", "native").native_output(queue.BACKUP)
    for host in (queue.PRIMARY, queue.BACKUP):
        if queue.digest(host, queue.NATIVE) != queue.NATIVE_SHA:
            raise RuntimeError(f"Frozen native launcher changed on {host}")
        for arm in others[:2]:
            attempt, _ = arm.native_output(host)
            print(queue.call(host, "bash", queue.NATIVE, "--check", arm.city, arm.method, "0", attempt), flush=True)
        for arm in others[2:]:
            for path in (arm.inference, arm.score, f"artifacts/runs/porto/{arm.stem.removesuffix(queue.ATTEMPT)}{FRESH}2_sft"):
                if queue.exists(host, path):
                    raise RuntimeError(f"Adopt existing output before recovery: {host}:{path}")
    for arm in others:
        arm.native_retries = {}
        arm.engineering = {}
        if arm.city == "chengdu":
            _, previous = queue.Arm(arm.city, arm.method, "native").native_output(queue.PRIMARY)
        else:
            previous = arm.run
        if not cpu_guard_rejection(arm, queue.PRIMARY, previous):
            raise RuntimeError(f"Previous attempt is not a terminal pre-CUDA refusal: {previous}")
        if arm.city == "porto":
            gpu, expected = MANIFESTS[arm.method]
            original = f"artifacts/checks/{arm.stem}_engineering"
            engineering_receipt(arm, queue.PRIMARY, gpu, original)
            if queue.digest(queue.PRIMARY, original + "/run.json") != expected:
                raise RuntimeError(f"Original engineering receipt changed: {original}")
            arm.engineering[(queue.PRIMARY, gpu)] = original
    queue.read_expected(queue.BACKUP, fsq.backup_receipt, status="passed", city="porto", quantizer="fsq512",
                        test_dispatch_allowed=False)
    return [baseline, *others]


def compare(city, arms):
    if city == "chengdu":
        return original_compare(city, arms)
    print("Porto RQ and FSQ complete; the independent VQ queue owns the three-way comparison", flush=True)


original_execute, original_compare = queue.execute, queue.compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    arms = readiness()
    print("E-quant recovery inputs verified; four unfinished arms and completed Chengdu RQ adopted", flush=True)
    if args.dispatch:
        with Path(__file__).with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue.execute, queue.compare = recover_phase, compare
            queue.monitor(arms, None)


if __name__ == "__main__":
    main()
