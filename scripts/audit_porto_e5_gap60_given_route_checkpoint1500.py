"""Validate Porto's E5 60 s given-route checkpoint with the frozen TRAIN ledger."""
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
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["layout"], run["task"], run["seed"], run["gpu"], run["mode"],
        run["test_dispatch_allowed"]) == ("porto", "rule_gap60s", "given_route", 42, 1, "full", False)
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 1500
assert run["git_revision"] == "85a0737c0c22d586d4474db9c61b0ed9d23996de"
assert run["budget"]["total_updates"] == 1606 and run["budget"]["samples"] == 51377

preflight_path = Path(run["preflight"]) / "run.json"
assert sha256(preflight_path) == run["preflight_sha256"] == (
    "9c539a409ea624a43fe871f0627b2e3d8daa8a1b0fde83017d1b43bb31835ac9")
preflight = json.loads(preflight_path.read_bytes())
ids_path = Path(preflight["population_manifest"]) / "train_traj_ids.npy"
assert sha256(ids_path) == preflight["source_sha256"][str(ids_path)]
ids = np.load(ids_path, allow_pickle=False)
assert ids.shape == (51377,) and bool((np.diff(ids) > 0).all())
corpus_path = Path(run["corpus"]) / "run.json"
assert sha256(corpus_path) == preflight["source_sha256"][str(corpus_path)]
corpus = json.loads(corpus_path.read_bytes())
assert (corpus["city"], corpus["layout"], corpus["task"], corpus["test_dispatch_allowed"]) == (
    "porto", "rule_gap60s", "given_route", False)
canonical_ids, target = [], []
for shard in corpus["splits"]["train"]["shards"]:
    path = Path(shard["path"])
    assert sha256(path) == shard["sha256"] == preflight["source_sha256"][str(path)]
    part = pq.read_table(path, columns=["traj_id", "target_tokens"])
    assert part.num_rows == shard["rows"]
    canonical_ids.extend(part["traj_id"].to_pylist())
    target.extend(part["target_tokens"].to_pylist())
target = np.array(target, dtype=np.int64)
assert np.array_equal(canonical_ids, ids) and (target > 0).all()
assert target.sum() == preflight["training_token_accounting"]["per_epoch_supervised_tokens"]

journal = fit / "steps.jsonl"
with journal.open("rb") as handle:
    prefix = list(itertools.islice(handle, 1500))
assert len(prefix) == 1500 and all(line.endswith(b"\n") for line in prefix)
completed = 0
tallies = []
second_order = []
weighted_loss = 0.0
for zero_epoch, limit in enumerate((803, 697)):
    epoch_groups = itertools.islice(full_epoch_update_indices(len(ids), epoch=zero_epoch, seed=42,
                                                          effective_batch=64), limit)
    order, tokens = [], 0
    for batch in epoch_groups:
        row = json.loads(prefix[completed])
        samples = len(batch)
        order.extend(batch)
        completed += 1
        assert (row["global_step"], row["epoch"], row["samples"], row["epoch_samples"]) == (
            completed, zero_epoch + 1, samples, len(order))
        assert row["index_sha256"] == index_digest(batch) and row["traj_ids_sha256"] == index_digest(ids[batch])
        assert int(target[batch].sum()) == row["supervised_tokens"]
        assert math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"])
        tokens += row["supervised_tokens"]
        weighted_loss += row["loss"] * row["supervised_tokens"]
    assert len(order) == len(set(order)) == (51377, 44608)[zero_epoch]
    tallies.append(dict(steps=limit, unique_trips=len(order), supervised_tokens=tokens,
                        index_order_sha256=index_digest(order), trip_order_sha256=index_digest(ids[order])))
    if zero_epoch == 1:
        second_order = order

checkpoint = fit / "checkpoints" / "update_001500"
metadata = json.loads((checkpoint / "checkpoint.json").read_bytes())
progress = dict(global_step=1500, epoch=1, epoch_samples=len(second_order),
                epoch_order_sha256=index_digest(second_order))
assert metadata["progress"] == progress and metadata["saved_base_weights"] is False
assert completed == 1500
state = checkpoint / "state.pt"
state_sha = sha256(state)
assert state_sha == metadata["state_sha256"] == "50ba34bfa28ebb3118823580a6439fad125032a59db952fd64b8516de40f6c51"
if Path(run["latest_checkpoint"]["path"]) == checkpoint:
    assert run["latest_checkpoint"]["state_sha256"] == state_sha
supervised_tokens = sum(tally["supervised_tokens"] for tally in tallies)
print(json.dumps(dict(kind="porto_e5_gap60_given_route_checkpoint1500_audit", status="passed", seed=42,
    git_revision=run["git_revision"], verified_steps=1500, planned_steps=1606,
    physical_example_visits=sum(tally["unique_trips"] for tally in tallies), epochs=tallies,
    unique_train_trips=len(ids), supervised_tokens=supervised_tokens,
    token_weighted_training_loss=weighted_loss / supervised_tokens, checkpoint=str(state),
    state_sha256=state_sha, state_bytes=state.stat().st_size, preflight_sha256=run["preflight_sha256"],
    train_shards_verified=len(corpus["splits"]["train"]["shards"]),
    step_prefix_sha256=hashlib.sha256(b"".join(prefix)).hexdigest(), test_dispatch_allowed=False)))
