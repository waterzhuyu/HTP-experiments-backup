"""Compare matched Chengdu backbone TRAIN loss over authenticated optimization steps."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage4_pilot10_joint_sft_run import expected_trace
from htp_reproduction.stage4_pilot10_train_stream import JointTrainPacket
from htp_reproduction.verify_stage4_pilot10_joint_sft import audit_steps

random_fit, pretrained_fit = map(Path, sys.argv[1:3])
updates = int(sys.argv[3])
assert updates in (500, 808, 1000, 1500, 1616)
pretrained_terminal = ROOT / ("artifacts/checks/" + pretrained_fit.name + "_terminal.json")
assert sha256(pretrained_terminal) == "1c8e1168f030d613e81684d6bebe3a515f8ae3cfd990711d3a3d2053c8469d94"
terminal = json.loads(pretrained_terminal.read_bytes())
assert terminal["status"] == "passed" and terminal["sft_run"] == str(pretrained_fit.resolve())
assert terminal["sft_run_sha256"] == sha256(pretrained_fit / "run.json")
revision = "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
scope = dict(city="chengdu", variant="E3-a", arm="joint_1_1", mode="full", seed=42, git_revision=revision,
             test_dispatch_allowed=False)
arms = {"random": random_fit, "pretrained": pretrained_fit}
runs = {name: json.loads((path / "run.json").read_bytes()) for name, path in arms.items()}
for scheme, run in runs.items():
    assert all(run[k] == v for k, v in scope.items())
    assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= updates
    if updates == 1616:
        assert run["status"] == "completed" and run["optimizer_steps"] == 1616
    assert run["budget"]["planned_optimizer_steps"] == 1616 and run["budget"]["target_tokens"] == 4210911
    init = run["contract"]["backbone_initialization"]
    assert (init["scheme"], init["base_seed"], init["adapter_seed"], init["added_row_seed"]) == (scheme, 42, 42, 43)
assert runs["random"]["budget"] == runs["pretrained"]["budget"]
random_contract, pretrained_contract = [run["contract"] for run in runs.values()]
assert {k for k in random_contract.keys() | pretrained_contract.keys()
        if random_contract.get(k) != pretrained_contract.get(k)} == {"backbone_initialization"}
random_init, pretrained_init = [c["backbone_initialization"] for c in (random_contract, pretrained_contract)]
assert {k for k in random_init.keys() | pretrained_init.keys()
        if random_init.get(k) != pretrained_init.get(k)} == {"scheme"}
packet = JointTrainPacket(ROOT/"artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1",
                          random_contract["packet_sha256"])
preflight = ROOT/"artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1"
trace = expected_trace(preflight, random_contract["preflight_sha256"], packet, scope["arm"])[:updates]
assert len(trace) == updates
assert [event["epoch"] for event in trace] == [1] * min(updates, 808) + [2] * max(updates - 808, 0)
observed, counts = {}, {}
for scheme, path in arms.items():
    run = runs[scheme]
    journal = path / "steps.jsonl"
    if scheme == "pretrained":
        signed_journal = terminal["source_sha256"][str(journal.resolve())]
        assert sha256(journal) == run["steps_sha256"] == signed_journal
    with journal.open("rb") as handle:
        lines = list(itertools.islice(handle, updates))
    assert len(lines) == updates and all(line.endswith(b"\n") for line in lines)
    rows = [json.loads(line) for line in lines]
    totals, _, _ = audit_steps(rows, trace)
    weighted = math.fsum(row["loss"] * row["supervised_tokens"] for row in rows) / totals["target_tokens"]
    observed[scheme] = dict(token_weighted_cross_entropy=weighted,
                            step_prefix_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), fit=str(path))
    if updates >= 1000:
        second_epoch = rows[808:]
        second_tokens = sum(row["supervised_tokens"] for row in second_epoch)
        observed[scheme]["epoch2_prefix_answer_tokens"] = second_tokens
        observed[scheme]["epoch2_prefix_token_weighted_cross_entropy"] = math.fsum(
            row["loss"] * row["supervised_tokens"] for row in second_epoch) / second_tokens
    counts[scheme] = totals
assert counts["random"] == counts["pretrained"]
assert counts["random"]["samples"] == {500: 32000, 808: 51654, 1000: 63942, 1500: 95942, 1616: 103308}[updates]
checkpoint = None
if updates >= 1000:
    name = "epoch_002" if updates == 1616 else f"update_{updates:06d}"
    folder = random_fit / "checkpoints" / name
    state = folder / "state.pt"
    meta = json.loads((folder / "checkpoint.json").read_bytes())
    latest = runs["random"]["latest_checkpoint"]
    assert Path(latest["path"]).name == folder.name
    assert meta["contract"] == random_contract and meta["saved_base_weights"] is False
    next_offset = 51654 if updates == 1616 else (updates-808)*64
    assert meta["progress"] == dict(global_step=updates, epoch=2, next_offset=next_offset)
    checksum = sha256(state)
    assert checksum == meta["state_sha256"] == latest["state_sha256"]
    checkpoint = dict(path=str(state), state_sha256=checksum, bytes=state.stat().st_size,
                      epoch_progress=meta["progress"])
random_terminal_sha = None
if updates == 1616:
    random_terminal = random_fit.parent.parent / "checks-upper" / (random_fit.name + "_terminal.json")
    proof = json.loads(random_terminal.read_bytes())
    assert proof["status"] == "passed" and proof["sft_run_sha256"] == sha256(random_fit / "run.json")
    assert proof["backbone_initialization"] == random_init and proof["audit"]["updates"] == 1616
    assert proof["audit"]["final_adapter_equals_last_epoch"] and proof["audit"]["optimizer_layout_verified"]
    journal = random_fit / "steps.jsonl"
    key = str(Path(runs["random"]["adapter"]).parent / "steps.jsonl")
    assert sha256(journal) == runs["random"]["steps_sha256"] == proof["source_sha256"][key]
    assert counts["random"]["target_tokens"] == 4210911
    random_terminal_sha = sha256(random_terminal)
    for scheme, run in runs.items():
        observed[scheme]["train_gpu_hours"] = run["gpu_hours"]
packet.evidence.recheck()
print(json.dumps(dict(kind="chengdu_h4_backbone_matched_training_prefix", status="passed", split="train", **scope,
    updates=updates, **{k:v for k,v in counts["random"].items() if k != "updates"}, arms=observed,
    random_checkpoint=checkpoint, random_terminal_sha256=random_terminal_sha,
    pretrained_terminal_sha256=sha256(pretrained_terminal),
    cross_entropy_delta_random_minus_pretrained=observed["random"]["token_weighted_cross_entropy"]
        - observed["pretrained"]["token_weighted_cross_entropy"], gpu_hours=0, validation_model_calls=0)))
