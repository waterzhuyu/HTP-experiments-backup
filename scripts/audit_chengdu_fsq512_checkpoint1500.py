"""Audit the Chengdu FSQ512 update-1500 checkpoint against frozen TRAIN batches."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from htp_reproduction.common import sha256
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_sft_run import index_digest

fit = Path(sys.argv[1])
assert fit.name == "stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft"
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["variant"], run["quantizer"], run["mode"], run["seed"], run["gpu"],
        run["test_dispatch_allowed"]) == ("chengdu", "E3-a", "fsq512", "full", 42, 3, False)
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 1500
assert run["budget"]["total_updates"] == 1616 and run["budget"]["samples"] == 51653
corpus_path = Path(run["corpus"]) / "run.json"
assert sha256(corpus_path) == run["corpus_sha256"] == "c3b04e95e94e3cf2a60e8bc0dac906df8bec477aedfd72087686d7e75d8e1d35"
corpus = json.loads(corpus_path.read_bytes())
ids = Path(corpus["population_manifest"]) / "train_traj_ids.npy"
assert sha256(ids) == corpus["source_sha256"][str(ids)]
expected_ids = np.load(ids, allow_pickle=False)
assert expected_ids.shape == (51653,) and bool((np.diff(expected_ids) > 0).all())
raw_ids, target = [], []
for shard in corpus["splits"]["train"]["shards"]:
    path = Path(shard["path"])
    assert sha256(path) == shard["sha256"]
    table = pq.read_table(path, columns=["traj_id", "target_tokens"])
    assert shard["rows"] == table.num_rows
    raw_ids.extend(table["traj_id"].to_pylist())
    target.extend(table["target_tokens"].to_pylist())
target = np.array(target, dtype=np.int64)
assert np.array_equal(raw_ids, expected_ids) and (target > 0).all()

step = 1500
first_epoch_steps = 808
with (fit / "steps.jsonl").open("rb") as journal:
    lines = list(itertools.islice(journal, first_epoch_steps, step))
assert len(lines) == step - first_epoch_steps and all(line.endswith(b"\n") for line in lines)
indices = itertools.islice(full_epoch_update_indices(len(expected_ids), epoch=1, seed=42, effective_batch=64),
                          len(lines))
order, tokens, loss_sum = [], 0, 0.0
for update, (raw, batch) in enumerate(zip(lines, indices, strict=True), first_epoch_steps + 1):
    row = json.loads(raw)
    order.extend(batch)
    assert (row["global_step"], row["epoch"], row["samples"], row["epoch_samples"]) == (
        update, 2, len(batch), len(order))
    assert row["index_sha256"] == index_digest(batch) and row["traj_ids_sha256"] == index_digest(expected_ids[batch])
    assert row["supervised_tokens"] == int(target[batch].sum())
    assert math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"])
    tokens += row["supervised_tokens"]
    loss_sum += row["loss"] * row["supervised_tokens"]
assert len(order) == len(set(order)) == 44288
assert run["epochs"][0]["checkpoint_sha256"] == "e6b5c538830a4c0159f9aaa1450743966b75daa44abea66d85e7e4b833e192fd"
checkpoint = fit / "checkpoints" / "update_001500"
state = checkpoint / "state.pt"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
order_sha, trip_sha = index_digest(order), index_digest(expected_ids[order])
assert meta["progress"] == dict(global_step=step, epoch=1, epoch_samples=len(order), epoch_order_sha256=order_sha)
assert meta["saved_base_weights"] is False
checksum = sha256(state)
assert run["latest_checkpoint"]["path"].endswith("/update_001500")
assert checksum == meta["state_sha256"] == run["latest_checkpoint"]["state_sha256"]
print(json.dumps(dict(kind="chengdu_equant_fsq512_checkpoint1500_audit", status="passed", step=step,
    expected_steps=1616, seed=42, git_revision=run["git_revision"], epoch=2, epoch_unique_trips=len(order),
    total_train_visits=51653 + len(order), epoch_supervised_tokens=tokens,
    total_supervised_tokens=run["epochs"][0]["supervised_tokens"] + tokens, epoch_token_weighted_loss=loss_sum / tokens,
    checkpoint=str(state), state_bytes=state.stat().st_size, state_sha256=checksum, index_order_sha256=order_sha,
    trip_order_sha256=trip_sha, step_window_sha256=hashlib.sha256(b"".join(lines)).hexdigest(),
    test_dispatch_allowed=False)))
