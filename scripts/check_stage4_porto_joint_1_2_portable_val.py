"""Check that the sealed Porto Joint 1:2 fit can run VAL on 4090s."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from htp_reproduction import stage4_pilot10_val_inference as infer
from htp_reproduction.common import ROOT, revision, sha256
from htp_reproduction.stage3_e5_pilot10_training import code_paths


EXPECTED = {
    "name": "stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1",
    "city": "porto",
    "arm": "joint_1_2",
    "control": "default",
    "planned_requests": 7 * 2422,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-receipt", type=Path, required=True)
    parser.add_argument("--transfer-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU visibility is required")
    torch.set_num_threads(1)
    if sha256(args.transfer_receipt) != args.transfer_sha256:
        raise ValueError("Transfer receipt SHA-256 differs")
    receipt = json.loads(args.transfer_receipt.read_bytes())
    if (receipt.get("status"), receipt.get("source_host"), receipt.get("destination_host")) != (
        "verified", "3090s", "4090s"
    ) or len(receipt.get("fits", ())) != 1:
        raise ValueError("Expected one verified 3090s to 4090s transfer")
    fit = receipt["fits"][0]
    if any(fit.get(name) != value for name, value in EXPECTED.items()):
        raise ValueError("Expected the original Porto Joint 1:2 discrete fit")

    for relative_path, digest in {**receipt["files"], **receipt["shared"]}.items():
        path = infer.owned(ROOT / relative_path)
        if sha256(path) != digest:
            raise ValueError(f"Transferred dependency differs: {path}")

    check = SimpleNamespace(
        terminal=ROOT / fit["terminal"],
        terminal_sha256=fit["terminal_sha256"],
        val_preflight=ROOT / fit["val_preflight"],
        val_preflight_sha256=fit["val_preflight_sha256"],
        train_packet=ROOT / fit["train_packet"],
    )
    packet = infer.ValidationPacket(ROOT / fit["val_packet"], fit["val_sha256"])
    reserve, planned = infer.frozen_eval_plan(check, packet)
    requests = {task: planned[task]["rows"] for task in infer.ALL_TASKS}
    if set(planned) != set(reserve) or set(planned) != set(infer.ALL_TASKS) or set(requests.values()) != {2422}:
        raise ValueError("Full frozen Porto population is required for all seven tasks")
    model, _, roads, trained = infer.trained_inputs(check, packet)
    if (model.training or not model.config.use_cache
        or any(p.device.type != "cpu" or p.requires_grad for p in model.parameters())
        or trained["arm"] != fit["arm"] or trained["optimizer_steps"] != 1606
        or any(key in trained["contract"] for key in (
            "continuous_inputs", "backbone_initialization", "token_initialization"
        ))
        or sha256(ROOT / fit["fit"] / "run.json") != fit["fit_sha256"]
    ):
        raise ValueError("Restored model differs from the frozen discrete training terminal")
    packet.evidence.recheck()

    record = dict(
        kind="stage4_porto_joint_1_2_portable_val_readiness", status="passed", variant="E3-a",
        seed=42, test_dispatch_allowed=False, validation_model_calls=0, materialized_predictions=0,
        gpu_hours=0, git_revision=revision(), transfer_sha256=args.transfer_sha256,
        source_code_sha256={rel: sha256(ROOT / rel) for rel in code_paths(infer.__file__)},
        verifier_sha256=sha256(Path(__file__)), fit=fit, task_requests=requests,
        requests=sum(requests.values()), optimizer_steps=trained["optimizer_steps"],
        roads=len(roads), verified_files=len(packet.evidence.hashes), model_layout_verified=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(record, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
