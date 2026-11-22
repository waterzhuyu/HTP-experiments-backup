#!/usr/bin/env python3
"""Move the certified Chengdu factor adapter and its blind validation inputs to 3090s."""

import argparse
from datetime import datetime, timezone
import json
import shlex
import subprocess

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, ROOT, remote

PLAN = REMOTE_CHECKS + r"""
folder = Path('artifacts/runs/chengdu/stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1_sft')
terminal = Path('artifacts/checks/stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1_sft_terminal.json')
corpus = Path('artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1')
preflights = {
    'chengdu': (Path('artifacts/diagnostics/stage3_e2_chengdu_factors_qwen_eval_preflight_seed42_20261122_attempt2/run.json'),
                'd2433c8c64754e01c92cdc9dcf0f3744b7cb61a04c1857bf7547d58c370a5636', 2605),
    'porto': (Path('artifacts/checks/stage3_e2_chengdu_to_porto_factors_cross_city_preflight_seed42_20261122_attempt1/run.json'),
              'ddea8bec59a0343d683c39541a7fc398a214eb8aabe5d3d4fa53db5beb508aa5', 2422),
}
sft_sha = 'ca42fa17ee27c2db1d61867ca1a4aa477006ea1f8d9bcd54a0282c4a8897f2a9'
terminal_sha = 'c93b22343821691ffb3746751b6333f8a624a85e2e18a61249660b297194dd04'
corpus_sha = 'c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26'
send, existing = {}, {}

def checked(name, expected, inventory):
    name = str(name)
    if name in inventory and inventory[name] != expected:
        raise ValueError('Conflicting file fingerprints: ' + name)
    path = regular(name) if inventory is send else Path(name)
    if not path.is_absolute() or not path.is_file() or path.resolve() != path or digest(path) != expected:
        raise ValueError('Different or unavailable source input: ' + name)
    inventory[name] = expected
    return path

def need(record, **fields):
    if any(record.get(key) != value for key, value in fields.items()):
        raise ValueError('Unexpected E2 certificate or manifest fields')

run = json.loads(checked(folder/'run.json', sft_sha, send).read_bytes())
proof = json.loads(checked(terminal, terminal_sha, send).read_bytes())
need(run, status='completed', mode='full', representation='factors', domain='chengdu',
     seed=42, completed_epochs=2, optimizer_steps=1616, test_dispatch_allowed=False,
     corpus=str(root/corpus), corpus_sha256=corpus_sha, adapter=str(root/folder/'adapter'))
need(proof, kind='stage3_e2_pilot10_qwen_route_sft_terminal', status='passed',
     source_run_sha256=sft_sha, source_domain='chengdu', representation='factors', seed=42,
     sft_run=str(root/folder), corpus=str(root/corpus), corpus_sha256=corpus_sha, test_dispatch_allowed=False)
need(proof['training_audit'], verified_updates=1616, checkpoints_verified=5,
     final_adapter_equals_epoch2=True, adapter_tensors=393)
need(proof['synthetic_cache_probe'], finite_logits=True)
adapter = folder/'adapter'
actual = {p.name for p in (root/adapter).iterdir()}
if actual != set(run['adapter_sha256']):
    raise ValueError('Incomplete or extra adapter export')
for name, expected in sorted(run['adapter_sha256'].items()):
    path = checked(adapter/name, expected, send)
    if proof['artifact_sha256'].get(str(path)) != expected:
        raise ValueError('Adapter inventory differs from independent training terminal')

checked(root/corpus/'run.json', corpus_sha, existing)
for name, expected in run['base_model_files_sha256'].items():
    p = Path('/workspace/guozuyu/htp_models/Qwen3-1.7B')/name
    if p.parent != Path('/workspace/guozuyu/htp_models/Qwen3-1.7B'):
        raise ValueError('Expected only existing frozen Qwen checkpoint files')
    checked(p, expected, existing)
for city, (name, digest_expected, count) in preflights.items():
    record = json.loads(checked(name, digest_expected, send).read_bytes())
    need(record, status='completed', operation='preflight',
        all_ods_reachable=True, od_reachable_within_horizon=count, test_dispatch_allowed=False,
        corpus_sha256=corpus_sha, seed=42)
    if city == 'porto':
        need(record['contract'], source_domain='chengdu', target_domain='porto',
             requested=count, representation='factors', horizon=256, max_new_tokens=1027)
    else:
        need(record, domain='chengdu', requested=count, representation='factors', horizon=256, max_new_tokens=1027)
    for path, expected in sorted(record['source_sha256'].items()):
        p = Path(path)
        if p.is_relative_to(root/corpus/'vocabularies'):
            rel = p.relative_to(root/corpus/'vocabularies')
            if len(rel.parts) != 3 or rel.parts[:2] not in (('chengdu','factors'), ('porto','factors')):
                raise ValueError('Unexpected factor vocabulary source')
            checked(p.relative_to(root), expected, send)
        else:
            # All other inputs were already present for the raw arm. Restrict this check to static
            # maps and existing public OD, corpus, and selected-population manifests.
            permitted = ((p.is_relative_to(root/'artifacts') and p.name in {
                'validation_conditions.npz', 'validation_traj_ids.npy', 'run.json'})
                or (p.is_relative_to('/workspace/guozuyu/htp_data/traj_data') and p.name in {
                    'edge_info.csv', 'edge_graph.csv'} and p.parent.name == 'rn'))
            if not permitted:
                raise ValueError('Unexpected non-public validation dependency: ' + path)
            checked(p, expected, existing)
print(json.dumps(dict(files=send, required_existing=existing, sft_run=str(folder),
    terminal=str(terminal), source_run_sha256=sft_sha, terminal_sha256=terminal_sha,
    source_bytes=sum(regular(name).stat().st_size for name in send),
    required_git=[run['git_revision'],proof['git_revision']], test_dispatch_allowed=False)))
"""

DEST = REMOTE_CHECKS + r"""
import subprocess

plan = json.loads(sys.argv[1])
for revision in plan['required_git']:
    subprocess.run(['git', 'cat-file', '-e', revision+'^{commit}'], check=True)
for name, expected in plan['required_existing'].items():
    p = Path(name)
    if not p.is_file() or p.resolve() != p or digest(p) != expected:
        raise ValueError('Existing backup dependency differs: ' + name)
missing = []
for name, expected in plan['files'].items():
    p = root/name
    if p.exists() or p.is_symlink():
        if digest(regular(name)) != expected:
            raise ValueError('Different backup artifact already exists: ' + name)
    else:
        missing.append(name)
print(json.dumps(missing))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Authenticate both hosts without copying")
    args = parser.parse_args()
    raw = remote("4090s", ["python3", "-c", PLAN], capture_output=True, text=True).stdout
    plan = json.loads(raw)
    missing = json.loads(remote("3090s", ["python3", "-c", DEST, raw], capture_output=True, text=True).stdout)
    if len(missing) != len(set(missing)) or not set(missing).issubset(plan["files"]):
        raise ValueError("Unexpected list of missing factor inference inputs")
    if not args.check and missing:
        payload = json.dumps(dict(files={name: plan["files"][name] for name in missing}))
        cmd = "cd " + shlex.quote(ROOT) + " && " + shlex.join(
            ["tar", "--verbatim-files-from", "--no-recursion", "-cf", "-", "--", *missing])
        with subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", "4090s", cmd], stdout=subprocess.PIPE) as src:
            try:
                remote("3090s", ["python3", "-c", RECEIVE, payload], stdin=src.stdout)
            finally:
                src.stdout.close()
            if src.wait() != 0:
                raise RuntimeError("Factor inference transfer failed")
    plan.update(status="planned" if args.check else "verified", required_existing_count=len(plan.pop("required_existing")),
                missing_count=len(missing), verified_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
