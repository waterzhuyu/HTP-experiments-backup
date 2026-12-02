"""Verify a Chengdu E5 destination checkpoint at update 1000."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_sft_run import index_digest


fit = Path(sys.argv[1])
layout = sys.argv[2] if len(sys.argv) > 2 else "rule_gap30s"
preflight_sha, first_checkpoint_sha = {
    "rule_gap0s": (
        "5cd05a33f8bcae9feaf1db1e8a8be3759f00c21200b6cc6c47fe9f294c0abe41",
        "1b5e25a496c6fc06aa75a5d7690a8ab6e4954660825b800a3d19b69729bc926c",
    ),
    "rule_gap30s": (
        "f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84",
        "a15f4ca401caff15d0fc1f90459256aa8c8ae1282b633327ca07eb0d2125dee8",
    ),
}[layout]
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["task"], run["seed"], run["gpu"], run["mode"], run["test_dispatch_allowed"]) == (
    "chengdu", "destination", 42, 0, "full", False
)
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
assert run["budget"]["total_updates"] == 1616 and run["budget"]["samples"] == 51653
assert run["layout"] == layout and run["preflight_sha256"] == preflight_sha
preflight = Path(run["preflight"]) / "run.json"
assert preflight.is_relative_to(ROOT) and sha256(preflight) == run["preflight_sha256"]
source = json.loads(preflight.read_bytes())
ids_path = Path(source["population_manifest"]) / "train_traj_ids.npy"
assert sha256(ids_path) == source["source_sha256"][str(ids_path)]
ids = np.load(ids_path, allow_pickle=False)
assert ids.shape == (51653,) and bool((np.diff(ids) > 0).all())
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 1000
assert source["layout"] == layout and source["training_token_accounting"]["per_epoch_supervised_tokens"] == 103306
first_epoch = run["epochs"][0]
assert first_epoch["epoch"] == 1 and first_epoch["unique_rows"] == 51653 and first_epoch["supervised_tokens"] == 103306
assert first_epoch["checkpoint_sha256"] == first_checkpoint_sha
with (fit / "steps.jsonl").open("rb") as handle:
    prefix = list(itertools.islice(handle, 808, 1000))
assert len(prefix) == 192 and all(line.endswith(b"\n") for line in prefix)
groups = itertools.islice(full_epoch_update_indices(len(ids), epoch=1, seed=42, effective_batch=64), len(prefix))
order, losses, tokens = [], [], 0
for step, (line, group) in enumerate(zip(prefix, groups, strict=True), start=809):
    row = json.loads(line)
    order.extend(group)
    assert (row["global_step"], row["epoch"], row["samples"], row["epoch_samples"]) == (step, 2, len(group), len(order))
    assert row["index_sha256"] == index_digest(group) and row["traj_ids_sha256"] == index_digest(ids[group])
    assert row["supervised_tokens"] == 2 * len(group) and row["microbatches"] == math.ceil(len(group) / 2)
    assert all(math.isfinite(row[k]) and row[k] >= 0 for k in ("seconds", "loss", "gradient_norm", "learning_rate"))
    losses.append(row["loss"] * row["supervised_tokens"])
    tokens += row["supervised_tokens"]
assert len(order) == len(set(order)) == 12288 and tokens == 24576
checkpoint = fit / "checkpoints" / "update_001000"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
state = checkpoint / "state.pt"
digest = sha256(state)
index_sha, trip_sha = index_digest(order), index_digest(ids[order])
assert meta["saved_base_weights"] is False
assert meta["progress"] == dict(global_step=1000, epoch=1, epoch_samples=len(order), epoch_order_sha256=index_sha)
assert Path(run["latest_checkpoint"]["path"]).name == checkpoint.name
assert digest == meta["state_sha256"] == run["latest_checkpoint"]["state_sha256"]
print(json.dumps(dict(kind=f"chengdu_e5_{layout.removeprefix('rule_').removesuffix('s')}_destination_checkpoint1000_audit", status="passed", seed=42, verified_steps=1000,
    planned_steps=1616, total_train_visits=51653+len(order), total_supervised_tokens=103306+tokens,
    epoch2_prefix_trips=len(order), epoch2_prefix_supervised_tokens=tokens,
    epoch2_prefix_token_weighted_loss=math.fsum(losses)/tokens,
    checkpoint=str(state), state_sha256=digest, state_bytes=state.stat().st_size,
    step_window_sha256=hashlib.sha256(b"".join(prefix)).hexdigest(),
    git_revision=run["git_revision"], preflight_sha256=run["preflight_sha256"], index_order_sha256=index_sha,
    trip_order_sha256=trip_sha, test_dispatch_allowed=False)))
