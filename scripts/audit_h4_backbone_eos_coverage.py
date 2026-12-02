"""Audit whether the realized H4 outputs change under the shared two-token EOS rule."""
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
from transformers import GenerationConfig, __version__
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import GenerationMixin

from htp_reproduction.common import ROOT, revision, sha256
from htp_reproduction.stage4_pilot10_val_inference import ALL_TASKS, CLASSIFY, RANK

CITY_POPULATION = {"porto": 2422, "chengdu": 2605}
VAL = "20261122_3090s_workflow_attempt1_val"
SINGLE = [151645]
DOUBLE = [151645, 151643]
EXTRA = DOUBLE[1]


def load(city, scheme):
    folder = ROOT / "artifacts/inference" / f"stage4_{city}_e3a_pilot10_joint_1_1_{scheme}_backbone_{VAL}"
    raw = (folder / "run.json").read_bytes()
    run = json.loads(raw)
    scope = dict(kind="stage4_pilot10_val_inference", city=city, variant="E3-a", arm="joint_1_1",
                 split="validation", seed=42, test_dispatch_allowed=False)
    assert all(run[key] == value for key, value in scope.items())
    assert run["status"] in ("running", "completed")
    terminal = Path(run["sft_terminal"])
    assert sha256(terminal) == run["sft_terminal_sha256"]
    proof = json.loads(terminal.read_bytes())
    assert proof["status"] == "passed" and proof["backbone_initialization"]["scheme"] == scheme
    return folder, run, hashlib.sha256(raw).hexdigest()


def operators(configuration, task):
    cfg = GenerationConfig.from_dict(configuration)
    if task in CLASSIFY:
        cfg.temperature, cfg.top_k, cfg.top_p = 1., 50, 1.
    cfg._eos_token_tensor = torch.tensor(cfg.eos_token_id, dtype=torch.long)
    generator = GenerationMixin()
    generator.config = SimpleNamespace(max_position_embeddings=32768)
    processors = generator._get_logits_processor(cfg, input_ids_seq_length=16, device="cpu")
    criteria = generator._get_stopping_criteria(cfg, StoppingCriteriaList())
    assert [type(value).__name__ for value in criteria] == ["MaxLengthCriteria", "EosTokenCriteria"]
    assert criteria[1].eos_token_id.tolist() == cfg.eos_token_id
    return [(type(processor).__name__, vars(processor)) for processor in processors]


def count(folder, task, summary, rows, eos):
    journal = folder / task / "batches.jsonl"
    assert sha256(journal) == summary["journal_sha256"]
    output_files = {str(journal.relative_to(folder)): summary["journal_sha256"]}
    values = []
    for index, shard in enumerate(summary["shards"]):
        path = folder / task / f"chunk_{index:06d}.parquet"
        assert str(path) == shard["path"] and sha256(path) == shard["sha256"]
        table = pq.read_table(path, columns=["traj_id", "generated_token_ids", "stopped_on_eos", "stop_token_id"])
        assert len(table) == shard["rows"]
        output_files[str(path.relative_to(folder))] = shard["sha256"]
        values.extend(table.to_pylist())
    ids = [row["traj_id"] for row in values]
    assert len(ids) == len(set(ids)) == summary["rows"] == rows
    any_extra = final_extra = interior_extra = stopped = 0
    for row in values:
        seq = row["generated_token_ids"]
        assert seq and row["stopped_on_eos"] == (seq[-1] in eos)
        assert row["stop_token_id"] == (seq[-1] if row["stopped_on_eos"] else None)
        assert not set(seq[:-1]).intersection(eos)
        any_extra += EXTRA in seq
        final_extra += seq[-1] == EXTRA
        interior_extra += EXTRA in seq[:-1]
        stopped += row["stopped_on_eos"]
    assert stopped == summary["eos_stopped_samples"]
    return dict(rows=rows, all_additional_token=any_extra, terminal_additional_token=final_extra,
                interior_additional_token=interior_extra, stopped=stopped, file_sha256=output_files), ids


def audit_city(city, rows):
    random_files, random, random_sha = load(city, "random")
    pre_files, pretrained, pretrained_sha = load(city, "pretrained")
    assert pretrained["status"] == "completed" and set(pretrained["tasks"]) == set(ALL_TASKS)
    assert random["val_packet_sha256"] == pretrained["val_packet_sha256"]
    assert random["val_preflight_sha256"] == pretrained["val_preflight_sha256"]
    assert random["fixed_reservation"] == pretrained["fixed_reservation"]
    checked, rank = {}, []
    for task, left in random["tasks"].items():
        right = pretrained["tasks"][task]
        c0, c1 = left["generation_config"], right["generation_config"]
        if task in RANK:
            assert c0 is c1 is None
            rank.append(task)
            continue
        assert c0["eos_token_id"] == SINGLE and c1["eos_token_id"] == DOUBLE
        assert {key for key in c0.keys() | c1.keys() if c0.get(key) != c1.get(key)} == {"eos_token_id"}
        common_ops = operators(c0, task)
        assert common_ops == operators(c1, task)
        r0, ids0 = count(random_files, task, left, rows, SINGLE)
        r1, ids1 = count(pre_files, task, right, rows, DOUBLE)
        assert ids0 == ids1
        checked[task] = dict(random=r0, pretrained=r1, processors=[kind for kind, _ in common_ops],
                             random_outputs_unchanged_with_two_eos=r0["all_additional_token"] == 0)
    pending = sorted(set(ALL_TASKS) - set(random["tasks"]))
    return dict(random_inference=str(random_files), pretrained_inference=str(pre_files),
                random_manifest_snapshot_sha256=random_sha, pretrained_manifest_sha256=pretrained_sha,
                random_inference_status=random["status"], emitted_tasks=checked,
                ranking_tasks_without_generation=sorted(rank), pending_tasks=pending)


assert __version__ == "4.57.6"
assert not torch.cuda.is_available()
torch.set_num_threads(1)
source = Path(inspect.getsourcefile(GenerationMixin))
receipt = dict(kind="stage4_h4_backbone_shared_eos_audit", status="passed", split="validation", seed=42,
               git_revision=revision(), test_dispatch_allowed=False, gpu_hours=0, inference_model_calls=0,
               additional_token=EXTRA, unified_eos=DOUBLE, transformers_version=__version__,
               generation_utils_sha256=sha256(source),
               results={city: audit_city(city, rows) for city, rows in CITY_POPULATION.items()})
print(json.dumps(receipt, sort_keys=True))
