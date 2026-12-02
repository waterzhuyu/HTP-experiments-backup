"""Audit the Chengdu E4 weak-distillation checkpoint against frozen TRAIN data."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from htp_reproduction.common import sha256

fit = Path(sys.argv[1])
step = int(sys.argv[2])
assert step in (2000, 2500, 3000, 4500, 5000, 5500, 6000)
checkpoint = fit / "checkpoints" / f"update_{step:06d}"
run = json.loads((fit / "run.json").read_bytes())
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= step
assert (run["city"], run["variant"], run["arm"], run["mode"], run["gpu"], run["seed"], run["test_dispatch_allowed"],
        run["type_evaluation_allowed"]) == ("chengdu", "E3-a", "distill_weak", "full", 6, 42, False, False)
assert (run["git_revision"], run["planned_updates"]) == ("85a0737c0c22d586d4474db9c61b0ed9d23996de", 6382)
assert run["teacher_features_opened"] and run["weak_labels_opened"]
assert run["loss_weights"] == {"distill": 0.1, "weak": 0.05}
assert not meta["saved_base_weights"] and meta["contract"]["arm"] == "distill_weak"
for key in ("loss_weights", "packet_sha256", "features_sha256", "planned_updates"):
    assert meta["contract"][key] == run[key]

packet = Path(run["packet"])
assert sha256(packet / "run.json") == run["packet_sha256"] == (
    "14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619")
assert sha256(Path(run["features"]) / "run.json") == run["features_sha256"] == (
    "a70b4ca7f37177787dfe3efe9bec7f1fff616a43223ef2521f373adfeb528bcb")
inputs = json.loads((packet / "run.json").read_bytes())
assert inputs["only_train"] is True and inputs["test_dispatch_allowed"] is False
assert inputs["excluded_evaluation_tasks"] == ["travel_type"]
assert inputs["weak"]["split"] == "train" and inputs["weak"]["labels_are_prompt_input"] is False
names = ("schedule.npy", "steps.npy", "alignment.npz", "weak_train.npz")
for name in names:
    assert sha256(packet / name) == inputs["output_sha256"][name]
schedule = np.load(packet / "schedule.npy", allow_pickle=False, mmap_mode="r")
steps = np.load(packet / "steps.npy", allow_pickle=False, mmap_mode="r")
assert schedule.shape == (2, 204197) and steps.shape == (6382, 6)
assert inputs["step_columns"] == ["epoch", "samples", "answer_tokens", "context_tokens",
                                  "given_route_rows", "road_occurrences"]
with np.load(packet / "alignment.npz", allow_pickle=False) as alignment:
    route_ids = alignment["traj_ids"]
with np.load(packet / "weak_train.npz", allow_pickle=False) as weak:
    assert np.array_equal(weak["traj_ids"], route_ids) and route_ids.shape == (51653,)
    assert weak["class_ids"].tolist() == inputs["weak"]["class_ids"]
    assert np.bincount(weak["label_indices"]).tolist() == inputs["weak"]["train_counts"]
route_count = len(route_ids)

with (fit / "steps.jsonl").open("rb") as stream:
    logs = list(itertools.islice(stream, step))
assert len(logs) == step and all(line.endswith(b"\n") for line in logs)
current_epoch = 1
offset = samples = tokens = roads = weak_visits = 0
answer_sum = distill_sum = weak_sum = 0.0
for index, (line, ledger) in enumerate(zip(logs, steps[:step], strict=True), 1):
    log = json.loads(line)
    epoch, n, target, _, weak_in_batch, road_count = map(int, ledger)
    if epoch != current_epoch:
        assert epoch == current_epoch + 1 and offset == schedule.shape[1]
        current_epoch = epoch
        offset = 0
    selected = schedule[epoch - 1, offset:offset + n]
    assert int(np.count_nonzero(selected < route_count)) == weak_in_batch
    expected = (index, epoch, offset, n, target, road_count, weak_in_batch)
    assert (log["step"], log["epoch"], log["offset"], log["samples"], log["answer_tokens"],
            log["road_occurrences"], log["weak_trips"]) == expected
    assert log["rows_sha256"] == hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
    answer, distill, weak_loss = (log["parts"][name] for name in ("answer", "distill", "weak"))
    assert all(math.isfinite(v) and v >= 0 for v in (log["loss"], log["gradient_norm"], answer, distill, weak_loss))
    assert math.isclose(log["loss"], answer + 0.1 * distill + 0.05 * weak_loss, rel_tol=1e-6, abs_tol=1e-8)
    assert weak_in_batch or weak_loss == 0.0
    offset += n
    samples += n
    tokens += target
    roads += road_count
    weak_visits += weak_in_batch
    answer_sum += answer * target
    distill_sum += distill * road_count
    weak_sum += weak_loss * weak_in_batch
assert meta["progress"] == dict(global_step=step, epoch=current_epoch, epoch_examples=offset)
latest = run["latest_checkpoint"]
state, auxiliary = checkpoint / "state.pt", checkpoint / "auxiliary.pt"
state_sha, auxiliary_sha = sha256(state), sha256(auxiliary)
assert Path(latest["path"]) == checkpoint
assert state_sha == meta["state_sha256"] == latest["state_sha256"]
assert auxiliary_sha == latest["auxiliary_sha256"]
print(json.dumps(dict(kind="chengdu_e4_distill_weak_checkpoint_audit", status="passed", seed=42,
    git_revision=run["git_revision"], optimizer_steps=step, planned_updates=6382, train_sample_visits=samples,
    answer_tokens=tokens, aligned_road_occurrences=roads, weak_train_visits=weak_visits,
    token_weighted_answer_ce=answer_sum/tokens, road_weighted_distill_loss=distill_sum/roads,
    trip_weighted_weak_loss=weak_sum/weak_visits, state_bytes=state.stat().st_size, state_sha256=state_sha,
    auxiliary_bytes=auxiliary.stat().st_size, auxiliary_sha256=auxiliary_sha, checkpoint=str(checkpoint),
    packet_sha256=run["packet_sha256"], features_sha256=run["features_sha256"],
    weak_train_sha256=inputs["output_sha256"]["weak_train.npz"],
    step_prefix_sha256=hashlib.sha256(b"".join(logs)).hexdigest(), type_evaluation_allowed=False,
    validation_model_calls=0, gpu_hours=0, test_dispatch_allowed=False)))
