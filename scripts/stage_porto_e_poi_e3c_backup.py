#!/usr/bin/env python3
"""Stage the two certified E3-c next-road models and check their original VAL inputs."""

import argparse
import json
from pathlib import Path

from transfer_stage2_portable_val import REMOTE_CHECKS
from watch_e2_chengdu_raw import exists
from watch_e2_porto_west_raw_east import MISSING, inventory, transfer
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned


PREFIX = 'stage3_porto_e_poi_pilot10'
CORPUS = f'artifacts/stage3_tasks/{PREFIX}_pairs_seed42_20261122_attempt1'
CORPUS_SHA = 'd9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8'
VERIFICATION = f'artifacts/checks/{PREFIX}_pairs_seed42_20261122_attempt1_verified.json'
VERIFICATION_SHA = 'bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d'
LAYOUT = '095165c69316bf514f94bcf56b737008e1572f3c928eec4b4ff72199a863cb0f'
SOURCES = {
    'masked': (
        'e584fead461eca87ca9fcd3527a4934e834e8eaf65308befcd215f427a652953',
        'eded382146b1abecb42263cfe85007c5bde5ed4c0068d81aa89a83d76a9b8a7c',
        '211ba29d97085051d1b6cf1770de1087cf7a6da867828d28ec858d41541341d1',
    ),
    'poi': (
        'ae999663e65d62a9835ffd10a661e7e915477941655d5aee7de0bf85bbc7af32',
        'c251ce1ca9b83996177e93d3647e142f7c2570342c1ba993b3d1c4a73bbcda14',
        '422bb0ca4eedfe72ad6c81e135e924ae3de582dd47116b0d2647e8c89c4fe66f',
    ),
}
GIVEN_SFT_SHA = '180121640d4e4f90fdf9c3d6368231551ef64b8a7c8df268dc8d6553b6d33b01'
GIVEN_TERMINAL_SHA = '93ebe8f13c6eb6eb126d610e3e7cccb916c738f73386c5dab18ea89ebf599d1e'
GIVEN_PREFLIGHT_SHA = '0d398579463e0a4d3816b2732edeb4b65096c9dd615643fe30e6d086d36f4a89'
GIVEN_LAYOUT_SHA = 'b758f88854d7059c0d36c35e228e362a634555e8a65b71b807abc24303a9f027'
GIVEN_STEM = f'{PREFIX}_given_route_poi_math_3090s_seed42'
GIVEN_FIT = f'artifacts/runs/porto/{GIVEN_STEM}_sft_attempt1'
GIVEN_TERMINAL = f'artifacts/checks/{GIVEN_STEM}_sft_terminal_attempt1.json'
GIVEN_PREFLIGHT = f'artifacts/checks/{PREFIX}_given_route_poi_val_preflight_seed42_20261122_attempt1/run.json'
GIVEN_READINESS = f'artifacts/checks/{PREFIX}_given_route_poi_4090s_ready_seed42_20261126_attempt1.json'

GIVEN_PLAN = REMOTE_CHECKS + r"""
sft, terminal, ssha, tsha, corpus_sha, verification_sha = sys.argv[1:]
files = {sft + '/run.json': ssha, terminal: tsha}
run = json.loads(regular(sft + '/run.json').read_bytes())
proof = json.loads(regular(terminal).read_bytes())
scope = dict(task='given_route', arm='poi', seed=42, corpus_sha256=corpus_sha, test_dispatch_allowed=False)
if (any(run.get(k) != v or proof.get(k) != v for k, v in scope.items())
        or run.get('status') != 'completed' or proof.get('status') != 'passed'
        or run.get('optimizer_steps') != 1606 or proof.get('source_run_sha256') != ssha
        or run.get('verification_sha256') != verification_sha):
    raise ValueError('Expected the original certified Porto given-route POI fit')
for name, sha in run['adapter_sha256'].items():
    if Path(name).name != name:
        raise ValueError('Expected a flat adapter export')
    files[sft + '/adapter/' + name] = sha
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Porto given-route production artifact differs: ' + name)
print(json.dumps(dict(files=files)))
"""

PLAN = REMOTE_CHECKS + r"""
arm, corpus, verification, sft, terminal, preflight, sft_sha, terminal_sha, preflight_sha = sys.argv[1:]
files = {sft + '/run.json': sft_sha, terminal: terminal_sha, preflight: preflight_sha}
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Original E-POI source proof differs at: '+name)
original = json.loads(regular(preflight).read_bytes())
for name, sha in original['source_sha256'].items():
    path = Path(name)
    if path.is_relative_to(root / 'artifacts'):
        rel = str(path.relative_to(root))
        if not (rel in (corpus + '/run.json', verification,
                    'artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1/validation_traj_ids.npy')
                or path.is_relative_to(root / corpus / 'tokenizer')
                or path.is_relative_to(root / corpus / 'next_road' / arm / 'validation')):
            raise ValueError('Unexpected non-public VAL input: '+rel)
        files[rel] = sha
for name, sha in json.loads(regular(sft + '/run.json').read_bytes())['adapter_sha256'].items():
    if Path(name).name != name:
        raise ValueError('Expected flat adapter export')
    files[sft + '/adapter/' + name] = sha
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Primary E-POI artifact differs: '+name)
print(json.dumps(dict(files=files)))
"""
CHECK = r"""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from htp_reproduction.common import dump_json, revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e_poi_pilot10_eval import corpus_context, execute, restored

torch.set_num_threads(1)
task, target, steps, arm, corpus, csha, verification, vsha, sft, ssha, terminal, tsha, preflight, psha, out = sys.argv[1:]
args = SimpleNamespace(operation='preflight', task=task, arm=arm, corpus=owned(Path(corpus)),
    corpus_sha256=csha, verification=owned(Path(verification)), verification_sha256=vsha,
    sft_run=owned(Path(sft)), sft_sha256=ssha, terminal=owned(Path(terminal)), terminal_sha256=tsha)
e = Evidence()
original = e.record(owned(Path(preflight)))
if e.hashes[str(owned(Path(preflight)))] != psha or Path(out).exists():
    raise ValueError('Original preflight differs or readiness output already exists')
result = {}
execute(args, result, e)
if any(original[k] != value for k, value in result.items()):
    raise ValueError('Actual VAL differs from the original public requests')
_, _, _, tok = corpus_context(args, e)
model, trained = restored(args, e, tok)
ids = torch.tensor([tok.encode('Trajectory:', add_special_tokens=False)
    + tok.convert_tokens_to_ids(['<road_0>', '<a_0>', '<b_0>', '<dur_0>'])])
with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
    probe = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
if (probe.logits.shape != (1, ids.shape[1], len(tok)) or not torch.isfinite(probe.logits).all()
        or probe.past_key_values is None or probe.past_key_values.get_seq_length() != ids.shape[1]):
    raise ValueError('Certified Porto E-POI adapter failed the synthetic CPU cache probe')
if trained['optimizer_steps'] != int(steps):
    raise ValueError('Training steps differ from the independent terminal')
e.recheck()
dump_json(Path(out), dict(kind=f'stage3_e_poi_e3c_{task}_{target}_readiness', status='passed', arm=arm,
    city='porto', variant='E3-c', task=task, seed=42, split='validation', test_dispatch_allowed=False,
    gpu_hours=0, validation_model_calls=0, synthetic_cache_probe_tokens=int(ids.shape[1]), git_revision=revision(),
    source_sha256=e.hashes, train_sha256=ssha, terminal_sha256=tsha, preflight_sha256=psha, **result))
"""


def source(arm):
    stem = f'{PREFIX}_next_road_{arm}_math_4090s_seed42'
    return (f'artifacts/runs/porto/{stem}_sft_attempt1',
            f'artifacts/checks/{stem}_sft_terminal_attempt1.json',
            f'artifacts/checks/{PREFIX}_next_road_{arm}_val_preflight_seed42_20261122_attempt1/run.json')


def checked(arm):
    out = f'artifacts/checks/{PREFIX}_next_road_{arm}_backup_ready_seed42_20261122_attempt1.json'
    ssha, tsha, psha = SOURCES[arm]
    read_expected(BACKUP, out, status='passed', city='porto', variant='E3-c', task='next_road', arm=arm,
                  seed=42, test_dispatch_allowed=False, requested=2422, labeled=2364, prefix_tokens=1093263,
                  validation_layout_sha256=LAYOUT, train_sha256=ssha, terminal_sha256=tsha,
                  preflight_sha256=psha, validation_model_calls=0, verification_sha256=VERIFICATION_SHA)
    return out


def check_given_route_primary():
    return read_expected(PRIMARY, GIVEN_READINESS, kind='stage3_e_poi_e3c_given_route_primary_readiness',
                         status='passed', city='porto', variant='E3-c', task='given_route', arm='poi',
                         seed=42, test_dispatch_allowed=False, requested=2422, labeled=2422,
                         prefix_tokens=1232576, validation_layout_sha256=GIVEN_LAYOUT_SHA,
                         train_sha256=GIVEN_SFT_SHA, terminal_sha256=GIVEN_TERMINAL_SHA,
                         preflight_sha256=GIVEN_PREFLIGHT_SHA, validation_model_calls=0,
                         verification_sha256=VERIFICATION_SHA)


def stage_given_route_primary():
    plan = inventory(BACKUP, GIVEN_PLAN, GIVEN_FIT, GIVEN_TERMINAL, GIVEN_SFT_SHA,
                     GIVEN_TERMINAL_SHA, CORPUS_SHA, VERIFICATION_SHA)
    if digest(PRIMARY, GIVEN_PREFLIGHT) != GIVEN_PREFLIGHT_SHA:
        raise ValueError('Original 4090s public VAL preflight changed')
    missing = inventory(PRIMARY, MISSING, json.dumps(plan))
    transfer(BACKUP, PRIMARY, missing)
    if inventory(PRIMARY, MISSING, json.dumps(plan))['files']:
        raise ValueError('Primary did not publish the complete verified POI assets')
    print(f'given_route/poi: verified {len(plan["files"])} assets; {len(missing["files"])} transferred', flush=True)
    if not exists(PRIMARY, GIVEN_READINESS):
        run_owned(PRIMARY, Path(GIVEN_READINESS).stem, [*CPU, '-c', CHECK, 'given_route', 'primary', '1606',
                  'poi', CORPUS, CORPUS_SHA, VERIFICATION, VERIFICATION_SHA, GIVEN_FIT, GIVEN_SFT_SHA,
                  GIVEN_TERMINAL, GIVEN_TERMINAL_SHA, GIVEN_PREFLIGHT, GIVEN_PREFLIGHT_SHA, GIVEN_READINESS])
    check_given_route_primary()
    print(f'{PRIMARY}: {digest(PRIMARY, GIVEN_READINESS)} {GIVEN_READINESS}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--given-route-primary', action='store_true')
    if parser.parse_args().given_route_primary:
        stage_given_route_primary()
        return
    for arm in SOURCES:
        sft, terminal, preflight = source(arm)
        ssha, tsha, psha = SOURCES[arm]
        plan = inventory(PRIMARY, PLAN, arm, CORPUS, VERIFICATION, sft, terminal, preflight, ssha, tsha, psha)
        missing = inventory(BACKUP, MISSING, json.dumps(plan))
        transfer(PRIMARY, BACKUP, missing)
        print(f'{arm}: checked {len(plan["files"])} hashes, staged {len(missing["files"])} assets', flush=True)
        out = f'artifacts/checks/{PREFIX}_next_road_{arm}_backup_ready_seed42_20261122_attempt1.json'
        if not exists(BACKUP, out):
            run_owned(BACKUP, Path(out).stem, [*CPU, '-c', CHECK, 'next_road', 'backup', '1566', arm, CORPUS, CORPUS_SHA, VERIFICATION,
                VERIFICATION_SHA, sft, ssha, terminal, tsha, preflight, psha, out])
        checked(arm)
        print(f'{BACKUP}: {digest(BACKUP, out)} {out}', flush=True)


if __name__ == '__main__':
    main()
