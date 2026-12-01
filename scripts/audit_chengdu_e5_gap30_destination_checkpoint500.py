"""Check the first 500 formal Chengdu 30-second destination training batches."""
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
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["task"], run["seed"], run["gpu"], run["mode"], run["test_dispatch_allowed"]) == (
    "chengdu", "destination", 42, 0, "full", False
)
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
assert run["budget"]["total_updates"] == 1616 and run["budget"]["samples"] == 51653
assert run["preflight_sha256"] == "f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84"
preflight = Path(run["preflight"]) / "run.json"
assert preflight.is_relative_to(ROOT) and sha256(preflight) == run["preflight_sha256"]
source = json.loads(preflight.read_bytes())
ids_path = Path(source["population_manifest"]) / "train_traj_ids.npy"
assert sha256(ids_path) == source["source_sha256"][str(ids_path)]
ids = np.load(ids_path, allow_pickle=False)
assert ids.shape == (51653,) and bool((np.diff(ids) > 0).all())
journal = fit / "steps.jsonl"
with journal.open("rb") as handle:
    prefix = list(itertools.islice(handle, 500))
assert len(prefix) == 500 and all(line.endswith(b"\n") for line in prefix)
groups = itertools.islice(full_epoch_update_indices(len(ids), epoch=0, seed=42, effective_batch=64), 500)
ordered = []
losses = []
for step, (line, group) in enumerate(zip(prefix, groups, strict=True), start=1):
    row = json.loads(line)
    ordered.extend(group)
    assert (row["global_step"], row["epoch"], row["samples"], row["epoch_samples"]) == (step, 1, 64, 64 * step)
    assert row["index_sha256"] == index_digest(group) and row["traj_ids_sha256"] == index_digest(ids[group])
    assert row["supervised_tokens"] == 128 and row["microbatches"] == 32
    assert math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"])
    losses.append(row["loss"])
assert len(ordered) == len(set(ordered)) == 32000
checkpoint = fit / "checkpoints" / "update_000500"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
state = checkpoint / "state.pt"
digest = sha256(state)
assert run["optimizer_steps"] >= 500 and meta["saved_base_weights"] is False
assert meta["progress"] == dict(global_step=500, epoch=0, epoch_samples=32000,
                                epoch_order_sha256=index_digest(ordered))
assert digest == meta["state_sha256"] == "7164420c0f42b33a222800e4f86cee31ad5809b6969e9d36350e083af83bcb0a"
if Path(run["latest_checkpoint"]["path"]).name == checkpoint.name:
    assert run["latest_checkpoint"]["state_sha256"] == digest
print(json.dumps(dict(checkpoint=str(state), state_sha256=digest, state_bytes=state.stat().st_size, kind="chengdu_e5_gap30_destination_checkpoint500", status="passed", seed=42,
    git_revision=run["git_revision"], preflight_sha256=run["preflight_sha256"],
    pop_ids_sha256=source["source_sha256"][str(ids_path)], journal=str(journal),
    verified_steps=500, planned_steps=1616, unique_train_trips=32000, supervised_tokens=64000,
    mean_token_loss=math.fsum(losses) / len(losses), last_step_loss=losses[-1],
    index_order_sha256=index_digest(ordered), trip_order_sha256=index_digest(ids[ordered]),
    step_prefix_sha256=hashlib.sha256(b"".join(prefix)).hexdigest(),
    command=run["command"], test_dispatch_allowed=False)))
