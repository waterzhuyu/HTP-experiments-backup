"""Verify the Chengdu E4 baseline 5,000-step checkpoint."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from htp_reproduction.common import sha256

fit = Path(sys.argv[1])
checkpoint = fit / "checkpoints" / "update_005000"
run = json.loads((fit / "run.json").read_bytes())
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 5000
assert (run["city"], run["variant"], run["arm"], run["mode"], run["gpu"],
        run["seed"], run["test_dispatch_allowed"]) == ("chengdu", "E3-a", "baseline", "full", 0, 42, False)
assert (run["git_revision"], run["planned_updates"]) == ("85a0737c0c22d586d4474db9c61b0ed9d23996de", 6382)
assert not run["teacher_features_opened"] and not run["weak_labels_opened"]
assert run["loss_weights"] == {"distill": 0.0, "weak": 0.0}
assert meta["contract"]["loss_weights"] == run["loss_weights"] and not meta["saved_base_weights"]
assert meta["contract"]["packet_sha256"] == run["packet_sha256"]
assert meta["contract"]["features_sha256"] == run["features_sha256"]
assert meta["contract"]["planned_updates"] == run["planned_updates"]
packet = Path(run["packet"])
assert sha256(packet / "run.json") == run["packet_sha256"]
assert run["features"] is None and run["features_sha256"] is None
inputs = json.loads((packet / "run.json").read_bytes())
arrays = {}
for name in ("schedule", "steps"):
    source = packet / (name + ".npy")
    assert sha256(source) == inputs["output_sha256"][source.name]
    arrays[name] = np.load(source, allow_pickle=False, mmap_mode="r")
schedule, steps = arrays["schedule"], arrays["steps"]
assert schedule.shape == (2, 204197) and steps.shape == (6382, 6)
assert inputs["step_columns"] == ["epoch", "samples", "answer_tokens", "context_tokens",
                                   "given_route_rows", "road_occurrences"]
with (fit / "steps.jsonl").open("rb") as stream:
    logs = list(itertools.islice(stream, 5000))
assert len(logs) == 5000 and all(line.endswith(b"\n") for line in logs)
epoch = offset = rows = tokens = roads = 0
weighted_ce = 0.0
for index, (line, ledger) in enumerate(zip(logs, steps[:5000], strict=True), 1):
    log = json.loads(line)
    expected_epoch, n, target, _, _, aligned = map(int, ledger)
    if expected_epoch != epoch:
        epoch, offset = expected_epoch, 0
    selected = schedule[epoch - 1, offset:offset + n]
    assert (log["step"], log["epoch"], log["offset"], log["samples"], log["answer_tokens"],
            log["road_occurrences"], log["weak_trips"]) == (index, epoch, offset, n, target, aligned, 0)
    assert log["rows_sha256"] == hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
    assert all(math.isfinite(value) for value in (log["loss"], log["gradient_norm"], *log["parts"].values()))
    assert log["parts"]["weak"] == log["parts"]["distill"] == 0
    assert math.isclose(log["loss"], log["parts"]["answer"], rel_tol=1e-6, abs_tol=1e-8)
    offset += n
    rows += n
    tokens += target
    roads += aligned
    weighted_ce += log["parts"]["answer"] * target
assert meta["progress"] == dict(global_step=5000, epoch=epoch, epoch_examples=offset)
latest = run["latest_checkpoint"]
state, auxiliary = checkpoint / "state.pt", checkpoint / "auxiliary.pt"
state_sha, auxiliary_sha = sha256(state), sha256(auxiliary)
assert state_sha == meta["state_sha256"] == "d1343b57e06915c060e2a71ea7fbad86eac24b510862e7306243cfbe1be61e0e"
assert auxiliary_sha == "a96f9b76e644849ac1a02d9cb6123f39548658ecd2f41b378a0b72c77f404f81"
if Path(latest["path"]) == checkpoint:
    assert state_sha == latest["state_sha256"] and auxiliary_sha == latest["auxiliary_sha256"]
print(json.dumps(dict(kind="chengdu_e4_student_baseline_checkpoint5000_audit", status="passed", seed=42,
    git_revision=run["git_revision"], optimizer_steps=5000, planned_updates=6382,
    physical_example_visits=rows, answer_tokens=tokens, aligned_road_occurrences=roads,
    token_weighted_answer_ce=weighted_ce / tokens, state_bytes=state.stat().st_size,
    state_sha256=state_sha, auxiliary_bytes=auxiliary.stat().st_size, auxiliary_sha256=auxiliary_sha,
    checkpoint=str(checkpoint), packet_sha256=run["packet_sha256"], features_sha256=run["features_sha256"],
    step_prefix_sha256=hashlib.sha256(b"".join(logs)).hexdigest(), validation_model_calls=0,
    gpu_hours=0, test_dispatch_allowed=False)))
