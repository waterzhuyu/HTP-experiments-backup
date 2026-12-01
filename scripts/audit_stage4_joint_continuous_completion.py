"""Revalidate the two-city joint and continuous-input completion evidence."""
import hashlib
import json
from pathlib import Path
import shlex

ROOT = Path.cwd()
ARMS = {"g_only", "u_only", "joint_1_1", "joint_1_2", "joint_2_1"}
TASKS = {"given_route", "origin_destination", "destination", "next_road",
         "travel_type", "congestion", "abnormal_stop"}
COUNTS = {"chengdu": 2605, "porto": 2422}
DIGESTS = {
    ("chengdu", "joint"): "93d172847f8974fa2787d9adc3c355dcb88f92d68033d203d8bfbcb087ba6685",
    ("chengdu", "continuous"): "e55db2b6752da6357248dddd43fa8f64dd5c5927693985be9cc8a3f8a24d694a",
    ("porto", "joint"): "d501a204c1afa7931f7ee12664c2747489081d884afe301b78709963abd7907a",
    ("porto", "continuous"): "adba1cbd7a920289f7535a937a3edf5212df3db0837909f19f1bae968222a454",
}
PACKETS = {
    "chengdu": "7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56",
    "porto": "f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7",
}
checked = {}


def check(path, expected):
    path = ROOT / path
    if path not in checked:
        assert path.resolve(strict=True) == path and path.is_file()
        with path.open("rb") as stream:
            checked[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert checked[path] == expected, str(path)
    return path


def score_pair(command, offset, city, proof, audited_inference):
    counts = COUNTS[city]
    gen, gen_sha, und, und_sha = command[offset + 1:offset + 5]
    paths = [check(gen, gen_sha), check(und, und_sha)]
    for path in paths:
        assert proof[str(path)] == checked[path]
    g, u = [json.loads(path.read_bytes()) for path in paths]
    for record, kind in ((g, "stage4_pilot10_g_evaluation"), (u, "stage4_pilot10_u_evaluation")):
        assert (record["status"], record["kind"], record["city"], record["split"],
                record["seed"], record["variant"], record["test_dispatch_allowed"]) == (
            "completed", kind, city, "validation", 42, "E3-a", False)
    assert (g["arm"], g["inference"], g["inference_sha256"]) == (
        u["arm"], u["inference"], u["inference_sha256"])
    manifest = check(Path(g["inference"]) / "run.json", g["inference_sha256"])
    if manifest not in audited_inference:
        inferred = json.loads(manifest.read_bytes())
        assert (inferred["status"], inferred["city"], inferred["variant"], inferred["arm"],
                inferred["val_packet_sha256"], inferred["seed"], inferred["split"],
                inferred["test_dispatch_allowed"]) == (
            "completed", city, "E3-a", g["arm"], PACKETS[city], 42, "validation", False)
        assert set(inferred["tasks"]) == TASKS and all(
            task["rows"] == counts for task in inferred["tasks"].values())
        assert inferred["total_requested_predictions"] == counts * len(TASKS)
        files = inferred["output_sha256"]
        assert len(files) == 28
        assert set(files) == {str(path.relative_to(manifest.parent)) for path in manifest.parent.rglob("*")
                             if path.is_file() and path != manifest}
        for rel, digest in files.items():
            check(manifest.parent / rel, digest)
        audited_inference[manifest] = inferred
    return g["arm"], audited_inference[manifest]


reports = {}
inference = {}
for (city, experiment), digest in DIGESTS.items():
    name = f"artifacts/diagnostics/stage4_{city}_e3a_pilot10_{experiment}_comparison_seed42_20261122_workflow_attempt1.json"
    path = check(name, digest)
    r = json.loads(path.read_bytes())
    assert (r["status"], r["city"], r["variant"], r["seed"], r["split"], r["test_dispatch_allowed"], r["gpu_hours"]) == (
        "completed", city, "E3-a", 42, "validation", False, 0)
    for source, fingerprint in r["source_sha256"].items():
        check(source, fingerprint)
    for source, fingerprint in r["source_code_sha256"].items():
        check(source, fingerprint)
    command = r["command"]
    if experiment == "joint":
        assert r["kind"] == "stage4_pilot10_h4_paired_report"
        pairs = dict(score_pair(command, index, city, r["source_sha256"], inference)
                     for index, item in enumerate(command) if item == "--pair")
        assert set(pairs) == set(r["per_arm_cost"]) == ARMS
        assert not any(record.get("continuous_inputs") for record in pairs.values())
        assert set(r["deltas"]) == ARMS - {"g_only", "u_only"}
        assert all(r["deltas"][arm]["generation"]["origin_destination"]["htp_error_E"]["exceeds_three_percent_drop"]
                   for arm in r["deltas"])
    else:
        assert r["kind"] == "stage4_pilot10_continuous_comparison"
        _, discrete = score_pair(command, command.index("--discrete"), city, r["source_sha256"], inference)
        _, continuous = score_pair(command, command.index("--continuous"), city, r["source_sha256"], inference)
        assert discrete["arm"] == continuous["arm"] == "joint_1_1"
        assert not discrete.get("continuous_inputs") and continuous["continuous_inputs"] == r["continuous_inputs"]
        assert r["metrics"]["clears_city_margin"] is (city == "porto")
    reports[f"{city}/{experiment}"] = dict(path=name, sha256=digest, git=r["git_revision"],
        read_sources=len(r["source_sha256"]), code_files=len(r["source_code_sha256"]),
        val_rows=COUNTS[city], predictions_per_arm=COUNTS[city] * len(TASKS), command=shlex.join(command))

assert len(inference) == 12
print(json.dumps(dict(kind="stage4_joint_and_continuous_completion_audit", status="passed",
    experiment_groups=["Joint", "输入连续、输出离散"], seed=42, split="validation", test_dispatch_allowed=False,
    files_rehashed=len(checked), prediction_inventories=len(inference),
    predictions_unique_runs=sum(r["total_requested_predictions"] for r in inference.values()),
    reports=reports)))
