#!/usr/bin/env python3
"""Verify Chengdu START TRAIN support against the E3-a E4 student packet."""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from htp_reproduction.common import ROOT, dump_json, revision, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e4_pilot10_e3a_sft import E3aTrainData
from htp_reproduction.stage3_e4_start_pilot10_teacher import load_data


INPUTS = Path("artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2")
INPUTS_SHA = "4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9"
PACKET = Path("artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1")
PACKET_SHA = "14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--features-sha256")
    args = parser.parse_args()
    if (args.features is None) != (args.features_sha256 is None):
        parser.error("Features and their SHA-256 must be paired")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU support verification requires empty CUDA visibility")
    torch.set_num_threads(1)
    git = revision()
    output = owned(args.output)
    if output.exists():
        raise FileExistsError(output)
    evidence = Evidence()
    inputs = owned(INPUTS)
    packet = owned(PACKET)
    _, rows, graph = load_data(SimpleNamespace(
        inputs=inputs, inputs_sha256=INPUTS_SHA, city="chengdu"), evidence)
    features = owned(args.features) if args.features else None
    inputs = SimpleNamespace(packet=packet, packet_sha256=PACKET_SHA, features=features,
        features_sha256=args.features_sha256, mode="full" if features else "preflight",
        arm="distill_weak" if features else "baseline")
    student = E3aTrainData(inputs, evidence)
    for field in ("traj_ids", "offsets", "road_ids"):
        if not np.array_equal(rows[field], student.aligned[field]):
            raise ValueError(f"Teacher and E3-a student differ on TRAIN {field}")
    if student.n != 51653 or len(rows["road_ids"]) != 1315307 or len(student.ledger) != 6382:
        raise ValueError("Frozen Chengdu E4 TRAIN support differs")
    if features is not None:
        if len(student.features) != len(rows["road_ids"]) or len(student.weak) != student.n:
            raise ValueError("Every selected TRAIN trip and road occurrence need their feature or label")
        with np.load(features / "identity.npz", allow_pickle=False) as identity:
            for field in ("entry_seconds", "point_start", "point_stop"):
                if not np.array_equal(identity[field], rows[field]):
                    raise ValueError(f"Released teacher feature support differs on TRAIN {field}")
        export = evidence.record(features / "run.json")
        pool_path = features / "trip_cls.npy"
        evidence.check(pool_path, export["output_sha256"][pool_path.name])
        pool = np.load(pool_path, allow_pickle=False, mmap_mode="r")
        if pool.shape != (student.n, 256) or pool.dtype != np.float16 or not np.isfinite(pool).all():
            raise ValueError("Expected one finite FP16 CLS vector per frozen TRAIN trip")
        for start in range(0, len(student.features), 32768):
            if not np.isfinite(student.features[start:start + 32768]).all():
                raise ValueError("Every TRAIN road occurrence requires a finite teacher vector")
    evidence.recheck()
    script = Path(__file__).absolute()
    record = dict(kind="stage3_chengdu_e4_e3a_start_alignment", status="passed",
        city="chengdu", variant="E3-a", phase="release" if features else "preflight",
        seed=42, data_fraction=.1, split="train", test_dispatch_allowed=False,
        teacher_inputs=str(owned(INPUTS)), teacher_inputs_sha256=INPUTS_SHA,
        packet=str(packet), packet_sha256=PACKET_SHA, train_trips=student.n,
        road_occurrences=len(rows["road_ids"]), graph_edges=graph["edge_index"].shape[1],
        planned_student_updates=len(student.ledger), aligned_fields=["traj_ids", "offsets", "road_ids"],
        features_sha256=args.features_sha256, git_revision=git,
        check_source_sha256=sha256(script), source_sha256=evidence.hashes,
        command=["uv", "run", "--frozen", "python", str(script.relative_to(ROOT)),
                 "--output", str(output)],
        finished_utc=datetime.now(timezone.utc).isoformat())
    if features:
        record["command"] += ["--features", str(features), "--features-sha256", args.features_sha256]
    dump_json(output, record)
    print(f"Verified {student.n} TRAIN trips and {len(rows['road_ids'])} exact road occurrences.")


if __name__ == "__main__":
    main()
