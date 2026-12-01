"""Rebuild one Chengdu E4 student's matched TRAIN loss prefix without invoking the model."""

import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from htp_reproduction.common import ROOT, sha256

fit, arm, raw_step = sys.argv[1:]
fit = Path(fit).resolve()
steps = int(raw_step)
assert steps == 2500
run = json.loads((fit / "run.json").read_bytes())
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= steps
assert (run["city"], run["variant"], run["arm"], run["mode"], run["seed"], run["planned_updates"],
        run["test_dispatch_allowed"], run["type_evaluation_allowed"]) == (
            "chengdu", "E3-a", arm, "full", 42, 6382, False, False)
weights = {"baseline": (0.0, 0.0), "distill": (0.1, 0.0), "distill_weak": (0.1, 0.05)}
d_weight, w_weight = weights[arm]
assert run["loss_weights"] == dict(distill=d_weight, weak=w_weight)
assert run["packet_sha256"] == "14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619"
features_sha = "a70b4ca7f37177787dfe3efe9bec7f1fff616a43223ef2521f373adfeb528bcb"
assert run["features_sha256"] == (features_sha if d_weight else None)
assert run["weak_labels_opened"] == bool(w_weight) and run["teacher_features_opened"] == bool(d_weight)
journal = fit / "steps.jsonl"
terminal_sha = None
if run["status"] == "completed":
    terminal_path = ROOT / "artifacts" / "checks" / (fit.name + "_terminal.json")
    terminal_sha = sha256(terminal_path)
    terminal = json.loads(terminal_path.read_bytes())
    assert terminal["status"] == "passed" and terminal["source_run_sha256"] == sha256(fit / "run.json")
    assert sha256(journal) == run["steps_sha256"] == terminal["source_sha256"][str(journal)]
    assert terminal["permissible_evaluation_tasks"] == ["given_route", "next_road", "congestion", "abnormal_stop"]
    if arm == "distill":
        assert terminal_sha == "d22b3111f85750932f64c1459d36a9dbf2c69c49f0795bcd38f15e5d7ecd200f"

packet = Path(run["packet"])
assert sha256(packet / "run.json") == run["packet_sha256"]
plan = json.loads((packet / "run.json").read_bytes())
assert plan["only_train"] is True and plan["excluded_evaluation_tasks"] == ["travel_type"]
paths = [packet / name for name in ("schedule.npy", "steps.npy")]
assert all(sha256(path) == plan["output_sha256"][path.name] for path in paths)
assert run["validated_schedule_sha256"] == plan["output_sha256"]["schedule.npy"]
schedule, ledger = [np.load(path, allow_pickle=False, mmap_mode="r") for path in paths]
assert schedule.shape == (2, 204197) and ledger.shape == (6382, 6)
with journal.open("rb") as stream:
    lines = list(itertools.islice(stream, steps))
assert len(lines) == steps and all(line.endswith(b"\n") for line in lines)
offset = target_tokens = road_occurrences = weak_visits = 0
weighted = []
for update, (line, expected) in enumerate(zip(lines, ledger[:steps], strict=True), 1):
    row = json.loads(line)
    epoch, n, tokens, _, given_routes, roads = map(int, expected)
    assert epoch == 1
    weak = given_routes if w_weight else 0
    assert (row["step"], row["epoch"], row["offset"], row["samples"], row["answer_tokens"],
            row["road_occurrences"], row["weak_trips"]) == (update, epoch, offset, n, tokens, roads, weak)
    order = schedule[0, offset:offset+n]
    assert row["rows_sha256"] == hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    answer, distill, weak_loss = (row["parts"][name] for name in ("answer", "distill", "weak"))
    assert all(math.isfinite(v) for v in (answer, distill, weak_loss, row["gradient_norm"], row["loss"]))
    assert d_weight or distill == 0
    assert w_weight or weak_loss == 0
    assert math.isclose(row["loss"], answer+d_weight*distill+w_weight*weak_loss, rel_tol=1e-6, abs_tol=1e-8)
    offset += n
    target_tokens += tokens
    weak_visits += weak
    road_occurrences += roads
    weighted.append(answer * tokens)
assert offset == 160000

def stable_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

print(json.dumps(dict(kind="chengdu_e4_matched_train_arm_prefix", status="passed", city="chengdu", arm=arm,
    seed=42, split="train", updates=steps, samples=offset, answer_tokens=target_tokens,
    road_occurrences=road_occurrences, weak_train_visits=weak_visits, token_weighted_answer_ce=math.fsum(weighted)/target_tokens,
    packet_sha256=run["packet_sha256"], schedule_sha256=run["validated_schedule_sha256"],
    code_sha256=stable_sha(run["source_code_sha256"]), base_sha256=stable_sha(run["base_model_files_sha256"]),
    training_config_sha256=stable_sha(run["training_config"]), features_sha256=run["features_sha256"],
    step_prefix_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), fit=str(fit), terminal_sha256=terminal_sha,
    git_revision=run["git_revision"], validation_model_calls=0, gpu_hours=0, test_dispatch_allowed=False,
    type_evaluation_allowed=False)))
