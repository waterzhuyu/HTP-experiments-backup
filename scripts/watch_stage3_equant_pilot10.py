#!/usr/bin/env python3
"""Schedule E-quant native fits, matched Qwen runs, and the final city comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from transfer_stage3_e4_features import import_revision
from watch_e2_chengdu_raw import OBSERVE, RUN, call, exists, observe
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status

METHODS = ("rq", "vq512", "fsq512")
CORPUS_SHA = {
    "chengdu": "f23f401ba6fca750d705bb56f766f86e8eb1118fbaf5b0f525a99b57571daa1c",
    "porto": "0cbbdb6f71097da683f5a2c9d1f36f8619d52dae844e98d04e31a2815a9abce4",
}
RQ_NATIVE_SHA = {
    "chengdu": "24e990376e9e87906e72ed12ca6b6c182c9f4b364cd8bcc39cdc9331bd8690fb",
    "porto": "5fa9c0d331a4cfe76f10697f7d14e175dee3ea401049fef5f471a61823656e2a",
}
ATTEMPT = "20261122_workflow_attempt1"
NATIVE = "scripts/run_stage3_equant_pilot10_native.sh"
ARM = "scripts/run_stage3_equant_pilot10_arm_4090s.sh"
NATIVE_SHA = "ca4ca552fc59a64b7875244574e5ead914bcbb760d6d01c403f28af34b1bdbd3"
RQ_BACKUP = "artifacts/checks/stage3_equant_rq_3090s_public_val_readiness_seed42_20261122_attempt1.json"
RQ_BACKUP_SHA = "ed1eae0a8685a4464de8c860705ba591f44ff066876db6a87d134b599d5fe7c0"
CPU = ("env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
       "TOKENIZERS_PARALLELISM=false", "nice", "-n", "10", "ionice", "-c", "3", "uv", "run", "--frozen", "python")


def digest(host, path):
    return call(host, "sha256sum", path).split()[0]


def corpus(city):
    return f"artifacts/stage3_tasks/stage3_equant_{city}_e3a_rq_given_route_pilot10_seed42_20261122_attempt1"


def rq_native(city):
    return f"artifacts/diagnostics/stage3_{city}_e3a_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1"


@dataclass
class Arm:
    city: str
    method: str
    phase: str
    fit: str = ""
    fit_host: str = ""
    sft_host: str = ""
    backup_ready: bool = False

    @property
    def stem(self):
        return f"stage3_equant_{self.city}_e3a_{self.method}_pilot10_seed42_{ATTEMPT}"

    @property
    def run(self):
        return f"artifacts/runs/{self.city}/{self.stem}_sft"

    @property
    def terminal(self):
        return f"artifacts/checks/{self.stem}_sft_terminal.json"

    @property
    def inference(self):
        return f"artifacts/inference/{self.stem}_val"

    @property
    def score(self):
        return f"artifacts/diagnostics/{self.stem}_val_score"

    @property
    def candidate(self):
        return f"artifacts/stage3_tasks/{self.stem}_given_route_corpus"

    @property
    def backup_receipt(self):
        return f"artifacts/checks/{self.stem}_3090s_downstream_readiness.json"

    @property
    def distortion(self):
        if self.method == "rq":
            return rq_native(self.city)
        return f"artifacts/diagnostics/{self.stem}_native_distortion"

    def native_output(self, host):
        part = f"20261122_{host}_workflow_attempt1"
        return part, f"artifacts/runs/{self.city}/stage3_equant_{self.city}_e3a_{self.method}_pilot10_seed42_{part}_tokenizer"

    def arm_args(self, gpu):
        return [self.city, "E3-a", corpus(self.city), CORPUS_SHA[self.city], self.method, str(gpu), ATTEMPT]

    def fitted_args(self):
        if not self.fit:
            return []
        return ["--native-fit", self.fit, digest(PRIMARY, f"{self.fit}/run.json")]


class GpuUnavailable(RuntimeError):
    """The requested GPU became reserved before the experiment started."""


def run_owned(host, tag, command, *, gpu=None):
    if gpu is not None:
        lock = f'artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock'
        command = ['flock', '-n', '-E', '75', lock, *command]
    job = call(host, "bash", "-c", RUN, "bash", tag, *command).splitlines()
    if len(job) != 4:
        raise RuntimeError(f"{host} {tag} launch receipt did not arrive")
    print(f"{host} {tag}, PID {job[0]}/{job[1]}, log {job[2]}", flush=True)
    code = observe(host, job)
    if code == 0:
        return
    if gpu is not None:
        # The guard runs before launch-specific output files are opened. Errors in
        # training or inference go to their own logs and remain terminal failures.
        tail = call(host, "tail", "-n", "4", job[2])
        early_reservation = re.search(r"^RuntimeError: Real argv reserves GPU: [0-9]+$", tail, re.M)
        lock_refused = code == 75 and not tail
        if early_reservation or lock_refused:
            raise GpuUnavailable(f"{host} GPU {gpu} became reserved before {tag}; see {job[2]}")
    raise RuntimeError(f"{host} {tag} failed, see {job[2]}")


def read_expected(host, file, **expected):
    record = json.loads(call(host, "cat", file))
    if any(record.get(key) != val for key, val in expected.items()):
        raise ValueError(f"Unexpected scope or terminal state at {host}:{file}")
    return record


def completed_native(arm, host, output):
    read_expected(host, f"{output}/run.json", status="completed", variant="E3-a", city=arm.city,
                  quantizer=arm.method, optimizer_steps=2600, completed_epochs=100, test_dispatch_allowed=False)
    arm.fit, arm.fit_host = output, host
    return "prepare"


def verify_candidate_backup(arm):
    if not exists(BACKUP, arm.backup_receipt):
        tool = Path(__file__).with_name("transfer_stage3_equant_downstream.py")
        subprocess.run([sys.executable, str(tool), arm.city, arm.method, arm.candidate, arm.distortion,
                        arm.fit, corpus(arm.city), CORPUS_SHA[arm.city], arm.backup_receipt], check=True)
    candidate_sha = digest(PRIMARY, f"{arm.candidate}/run.json")
    read_expected(BACKUP, arm.backup_receipt, kind="stage3_equant_candidate_backup_readiness",
                  status="passed", seed=42, city=arm.city, quantizer=arm.method, test_dispatch_allowed=False,
                  candidate_sha256=candidate_sha, control_corpus_sha256=CORPUS_SHA[arm.city], model_calls=0)
    for folder in (arm.candidate, arm.fit, arm.distortion):
        if digest(PRIMARY, f"{folder}/run.json") != digest(BACKUP, f"{folder}/run.json"):
            raise ValueError(f"Candidate input differs on backup: {folder}")
    print(call(BACKUP, "bash", ARM, "--check", "--sft-only",
               *arm.fitted_args(), *arm.arm_args(0)), flush=True)
    arm.backup_ready = True


def execute(arm, host, gpu):
    if arm.phase == "native":
        attempt, output = arm.native_output(host)
        run_owned(host, Path(output).name, ["bash", NATIVE, arm.city, arm.method, str(gpu), attempt], gpu=gpu)
        return completed_native(arm, host, output)
    if arm.phase == "prepare":
        if arm.fit_host == BACKUP:
            tool = Path(__file__).with_name("transfer_stage3_equant_native_fit.py")
            raw = subprocess.check_output([sys.executable, str(tool), "--native-fit", arm.fit], text=True)
            receipt = json.loads(raw)
            if receipt["status"] != "verified" or receipt["fit"] != arm.fit or receipt["quantizer"] != arm.method:
                raise ValueError("Different native fit transfer receipt")
        run_owned(PRIMARY, f"{arm.stem}_prepare", ["bash", ARM, "--prepare-only", *arm.fitted_args(), *arm.arm_args(0)])
        read_expected(PRIMARY, f"{arm.distortion}/run.json", status="completed", city=arm.city, method=arm.method)
        try:
            verify_candidate_backup(arm)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
            print(f"{arm.city}/{arm.method} backup verification incomplete; primary remains eligible: {error}", flush=True)
        return "sft"
    if arm.phase == "sft":
        run_owned(host, f"{arm.stem}_sft", ["bash", ARM, "--sft-only", *arm.fitted_args(), *arm.arm_args(gpu)], gpu=gpu)
        read_expected(host, arm.terminal, status="passed", source_run_sha256=digest(host, f"{arm.run}/run.json"),
                      test_dispatch_allowed=False)
        arm.sft_host = host
        return "infer"
    if arm.phase == "infer":
        print(f"{host} {arm.city}/{arm.method} inference GPU {gpu}", flush=True)
        run_owned(host, Path(arm.inference).name, ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "OMP_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false", "uv", "run", "--frozen",
            "python", "-m", "htp_reproduction.stage3_equant_pilot10_generate", "--operation", "infer", "--gpu", str(gpu),
            "--sft-run", arm.run, "--sft-sha256", digest(host, f"{arm.run}/run.json"),
            "--terminal", arm.terminal, "--terminal-sha256", digest(host, arm.terminal), "--output", arm.inference], gpu=gpu)
        return "score"
    if arm.phase == "score":
        if arm.sft_host == BACKUP:
            transfer = Path(__file__).with_name("transfer_stage2_portable_val.py")
            raw = subprocess.check_output([sys.executable, str(transfer), "--protocol", "equant",
                                           "--inference-run", arm.inference], text=True)
            receipt = json.loads(raw)
            if (receipt["status"], receipt["city"], receipt["quantizer"], receipt["inference"]) != (
                    "verified", arm.city, arm.method, arm.inference):
                raise ValueError("Backup E-quant receipt does not bind the requested VAL")
            for revision in receipt["git_revisions"]:
                import_revision(revision, source_host=BACKUP, destination_host=PRIMARY)
        run_owned(PRIMARY, Path(arm.score).name, [*CPU, "-m", "htp_reproduction.stage3_equant_pilot10_generate",
            "--operation", "score", "--inference", arm.inference, "--inference-sha256",
            digest(PRIMARY, f"{arm.inference}/run.json"), "--output", arm.score])
        read_expected(PRIMARY, f"{arm.score}/run.json", status="completed", operation="score",
                      quantizer=arm.method, test_dispatch_allowed=False)
        return "complete"
    raise ValueError(f"Unexpected arm phase {arm.phase}")


def compare(city, arms):
    args = ["--mode", "compare", "--city", city, "--variant", "E3-a",
            "--rq-corpus", corpus(city), CORPUS_SHA[city]]
    for arm in arms:
        args += [f"--{arm.method}-native", arm.distortion, digest(PRIMARY, f"{arm.distortion}/run.json"),
                 f"--{arm.method}-generation", arm.score, digest(PRIMARY, f"{arm.score}/run.json")]
    output = f"artifacts/diagnostics/stage3_equant_{city}_e3a_full_pilot10_comparison_seed42_{ATTEMPT}"
    run_owned(PRIMARY, Path(output).name, [*CPU, "-m", "htp_reproduction.stage3_equant_pilot10_compare", *args,
                                         "--output", output])
    read_expected(PRIMARY, f"{output}/run.json", status="completed", city=city, variant="E3-a", test_dispatch_allowed=False)
    print(f"{city}: comparison SHA-256 {digest(PRIMARY, f'{output}/run.json')}", flush=True)


def adopt_native(arms, values):
    if values is None:
        return None
    city, method, host, gpu, pid, ticks, log = values
    arm = next((a for a in arms if (a.city, a.method) == (city, method) and a.phase == "native"), None)
    if arm is None or host not in (PRIMARY, BACKUP) or not all(x.isdecimal() for x in (gpu, pid, ticks)):
        raise ValueError("Adopt a declared GPU native fitting arm and its exact producer")
    attempt, output = arm.native_output(host)
    tag = re.escape(Path(output).name)
    if not re.fullmatch(rf"artifacts/logs/{tag}\.launcher\.[a-zA-Z0-9]+\.log", log):
        raise ValueError("Adopted launcher log differs from the canonical native output")
    done = f"{log}.exit"
    job = (pid, ticks, log, done)
    state = call(host, "bash", "-c", OBSERVE, "bash", pid, ticks, done)
    if state not in ("live", "0"):
        raise RuntimeError(f"Adopted worker is in state {state}: {log}")
    record = read_expected(host, f"{output}/run.json", variant="E3-a", city=city, quantizer=method,
                           seed=42, test_dispatch_allowed=False)
    if record["status"] not in ("running", "completed"):
        raise ValueError("Adopted fit has no running or completed native manifest")
    if state == "live":
        inspect = 'from pathlib import Path; import json,sys; ' \
                  'print(json.dumps(Path(f"/proc/{sys.argv[1]}/cmdline").read_bytes().decode().split(chr(0))[:-1]))'
        argv = json.loads(call(host, "python3", "-c", inspect, pid))
        standalone = [done, "bash", NATIVE, city, method, gpu, attempt]
        with_lock = [done, "flock", "-n", "-E", "75",
                     f"artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock", "bash", NATIVE,
                     city, method, gpu, attempt]
        if not any(argv[-len(signature):] == signature for signature in (standalone, with_lock)):
            raise ValueError("The live remote process does not own this exact E-quant fit")
    print(f"Adopting {host} GPU {gpu} {city}/{method} PID {pid}/{ticks}: {log}", flush=True)
    return arm, host, int(gpu), job, output


def finish_adopted(arm, host, job, output):
    if observe(host, job) != 0:
        raise RuntimeError(f"Adopted native fit ended unsuccessfully: {job[2]}")
    return completed_native(arm, host, output)


def check(arms, adopted):
    if digest(BACKUP, RQ_BACKUP) != RQ_BACKUP_SHA or digest(BACKUP, ARM) != digest(PRIMARY, ARM):
        raise ValueError("Frozen 3090s E-quant RQ inputs and phase launcher required")
    ready = read_expected(BACKUP, RQ_BACKUP, status="passed", seed=42, test_dispatch_allowed=False,
                          gpu_hours=0, model_calls=0)
    for city, control_sha in CORPUS_SHA.items():
        if ready["cities"][city]["corpus_sha256"] != control_sha:
            raise ValueError(f"3090s readiness bound a different {city} RQ control")
        print(call(BACKUP, "bash", ARM, "--check", "--sft-only", city, "E3-a",
                   corpus(city), control_sha, "rq", "0", ATTEMPT), flush=True)
    for host in (PRIMARY, BACKUP):
        if digest(host, NATIVE) != NATIVE_SHA:
            raise ValueError(f"{host} native E-quant launcher bytes changed")
    for arm in arms:
        if arm.method != "rq":
            for host in (PRIMARY, BACKUP):
                if adopted is not None and (arm, host) == adopted[:2]:
                    continue
                attempt, _ = arm.native_output(host)
                print(call(host, "bash", NATIVE, "--check", arm.city, arm.method, "0", attempt), flush=True)
        if digest(PRIMARY, f"{rq_native(arm.city)}/run.json") != RQ_NATIVE_SHA[arm.city]:
            raise ValueError("Frozen RQ native reference differs")
        print(call(PRIMARY, "bash", ARM, "--check", "--sft-only", *arm.arm_args(0)), flush=True)


def monitor(arms, adopted):
    active, comparisons = {}, {}
    failed = []
    last = None
    with ThreadPoolExecutor(max_workers=len(arms) + 2) as pool:
        if adopted is not None:
            arm, host, gpu, job, output = adopted
            active[arm.stem] = (host, gpu, pool.submit(finish_adopted, arm, host, job, output))
        while True:
            for key, (_, _, future) in list(active.items()):
                if not future.done():
                    continue
                arm = next(a for a in arms if a.stem == key)
                try:
                    arm.phase = future.result()
                except GpuUnavailable as error:
                    print(f"{error}; returned to queue", flush=True)
                except Exception as error:
                    arm.phase = "failed"
                    failed.append(str(error))
                    print(str(error), flush=True)
                del active[key]
            for city in CORPUS_SHA:
                paired = [a for a in arms if a.city == city]
                if city not in comparisons and all(a.phase == "complete" for a in paired):
                    comparisons[city] = pool.submit(compare, city, paired)
            if all(a.phase in ("complete", "failed") for a in arms) and all(f.done() for f in comparisons.values()):
                for future in comparisons.values():
                    future.result()
                if failed:
                    raise RuntimeError("\n".join(failed))
                return
            try:
                snapshots = {host: status(host)["idle"] for host in (PRIMARY, BACKUP)}
            except (OSError, subprocess.SubprocessError) as error:
                print(f"E-quant GPU observation interrupted: {error}", flush=True)
                time.sleep(45)
                continue
            if last != snapshots:
                print(f"E-quant idle GPUs: {snapshots}", flush=True)
                last = snapshots
            in_use = {(h, g) for h, g, _ in active.values()}
            for arm in arms:
                if arm.stem in active or arm.phase in ("complete", "failed"):
                    continue
                if arm.phase in ("prepare", "score"):
                    host, gpu = PRIMARY, None
                else:
                    if arm.phase == "infer":
                        permitted = (arm.sft_host,)
                    elif arm.phase == "native" or arm.method == "rq" or arm.backup_ready:
                        permitted = (PRIMARY, BACKUP)
                    else:
                        permitted = (PRIMARY,)
                    candidates = [(h, g) for h in permitted for g in snapshots[h] if (h, g) not in in_use]
                    if not candidates:
                        continue
                    host, gpu = candidates[0]
                    in_use.add((host, gpu))
                active[arm.stem] = (host, gpu, pool.submit(execute, arm, host, gpu))
            time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--adopt-native", nargs=7, metavar=("CITY", "METHOD", "HOST", "GPU", "PID", "STARTTICKS", "LOG"))
    args = parser.parse_args()
    arms = [Arm(city, method, "sft" if method == "rq" else "native")
            for method in METHODS for city in CORPUS_SHA]
    adopted = adopt_native(arms, args.adopt_native)
    check(arms, adopted)
    if not args.check:
        monitor(arms, adopted)


if __name__ == "__main__":
    main()
