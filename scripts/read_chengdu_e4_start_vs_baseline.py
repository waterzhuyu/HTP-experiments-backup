"""Read the Chengdu baseline and START E4 pair before the third arm is scored."""

import json
from pathlib import Path
import sys

from htp_reproduction.common import revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage2_pilot10_task_corpus import verify_code
from htp_reproduction.stage3_e4_pilot10_e3a_compare import metrics_pair
from htp_reproduction.stage3_e4_pilot10_student_inputs import checked, require
from htp_reproduction import stage3_e4_pilot10_e3a_packet as packet
from htp_reproduction import stage3_e4_pilot10_e3a_val as val

scope = dict(city="chengdu", variant="E3-a", seed=42, split="validation",
             test_dispatch_allowed=False, type_evaluation_allowed=False)
evidence = Evidence()
scores = {}
for arm, folder, digest in (("baseline", *sys.argv[1:3]), ("distill", *sys.argv[3:5])):
    root = owned(Path(folder))
    score = checked(root / "run.json", digest, evidence)
    require(score, dict(kind=val.KIND, operation="score", arm=arm, status="completed",
                        excluded_evaluation_tasks=list(packet.EVAL_EXCLUDED), gpu_hours=0, **scope))
    verify_code(score, evidence, sources=val.sources())
    metrics = checked(root / "metrics.json", score["metrics_sha256"], evidence)
    assert metrics == score["metrics"] and set(metrics) == set(packet.TASKS)
    scores[arm] = score

baseline, distill = scores["baseline"], scores["distill"]
fields = ("train_packet_sha256", "val_packet_sha256", "prompt_contract",
          "validation_supported", "training_pairing")
assert all(baseline[key] == distill[key] for key in fields)
assert baseline["source_sft_sha256"] != distill["source_sft_sha256"]
assert baseline["predictions_sha256"] != distill["predictions_sha256"]
result = metrics_pair(baseline["metrics"], distill["metrics"])
assert result["next_road"]["requested"] == result["generation"]["requested"] == 2605
assert result["congestion"]["requested"] == result["abnormal_stop"]["requested"] == 2605
evidence.recheck()
print(json.dumps(dict(kind="stage3_chengdu_e4_baseline_start_two_arm_readout", status="passed",
                      missing_arm="distill_weak", full_three_arm_comparison=False, gpu_hours=0,
                      git_revision=revision(), training_pairing=baseline["training_pairing"],
                      train_packet_sha256=baseline["train_packet_sha256"],
                      val_packet_sha256=baseline["val_packet_sha256"],
                      comparison=result, source_sha256=evidence.hashes, **scope), sort_keys=True))
