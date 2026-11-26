#!/usr/bin/env python3
"""Stream completed validation predictions and their paired SFT certificate between GPU hosts."""
import argparse
import datetime
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

ROOT='/workspace/guozuyu/HTP-full-reproduction-20261113'
REMOTE_CHECKS=r"""
import hashlib,json,sys
from pathlib import Path

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

root=Path.cwd()
style_base=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B')
def regular(name):
    rel=Path(name)
    p=root/rel
    if (rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!='artifacts'
            or p.resolve(strict=True)!=p or not p.is_file()):
        raise ValueError('Regular artifact required: '+str(p))
    return p

def paired_terminal(run, sha_key):
    command = run['command']
    terminal = (root / Path(command[command.index('--terminal') + 1])).relative_to(root)
    if terminal.parts[:2] != ('artifacts', 'checks') or terminal.suffix != '.json':
        raise ValueError('Expected a paired SFT terminal receipt')
    path = regular(terminal)
    sha = digest(path)
    if sha != run[sha_key]:
        raise ValueError('Inference terminal fingerprint differs')
    return terminal, sha, json.loads(path.read_bytes())

def batched_shards(folder, manifest, run, rows, shard_size):
    files, total = {}, 0
    for index, shard in enumerate(run['shards']):
        selected = folder / f'predictions/chunk_{index:06d}.parquet'
        count = min(shard_size, rows - total)
        if (count <= 0 or shard['rows'] != count or shard['path'] != str(root / selected)
                or digest(regular(selected)) != shard['sha256']):
            raise ValueError('Prediction shard coverage, path or fingerprint differs')
        total += count
        files[str(selected)] = shard['sha256']
    inventory = {str(p.relative_to(root)) for p in (root / folder).rglob('*')
                 if p.is_file() and p != root / manifest}
    if total != rows or inventory != set(files):
        raise ValueError('Missing or extra prediction artifacts')
    return files
"""

PLAN=REMOTE_CHECKS+r"""
folder=Path(sys.argv[1])
manifest=folder/'run.json'
run_path=regular(manifest)
run=json.loads(run_path.read_bytes())
if (run.get('kind')!='stage2_pilot10_portable_inference' or run.get('status')!='completed'
        or run.get('split')!='validation' or run.get('test_dispatch_allowed') is not False
        or run.get('selected_unique_coverage') is not True
        or run.get('requested_unique_samples')!=run.get('completed_samples')
        or not run.get('completed_samples')):
    raise ValueError('Completed complete portable VAL run required')
terminal=Path(run['verification']).relative_to(root)
terminal_path=regular(terminal)
certificate=json.loads(terminal_path.read_bytes())
terminal_sha=digest(terminal_path)
if (certificate.get('kind')!='stage2_pilot10_portable_sft_terminal'
        or certificate.get('status')!='passed' or terminal_sha!=run['terminal_verification_sha256']
        or certificate.get('source_run_sha256')!=run['source_sft_run_sha256']):
    raise ValueError('Own passed immutable SFT certificate required')
files={str(manifest):digest(run_path),str(terminal):terminal_sha}
expected={'batches.jsonl'}|{f'predictions/chunk_{i:06d}.parquet' for i in range(len(run['shards']))}
if set(run['output_sha256'])!=expected:
    raise ValueError('Unexpected portable inference inventory')
for name,h in run['output_sha256'].items():
    selected=folder/name
    p=regular(selected)
    if digest(p)!=h:
        raise ValueError('Inference output changed: '+str(p))
    files[str(selected)]=h
print(json.dumps(dict(inference=str(folder),verification=str(terminal),
    inference_sha256=files[str(manifest)],sft_verification_sha256=terminal_sha,
    transfer_manifest_sha256=run['transfer_manifest_sha256'],files=files)))
"""

H4_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('H4 inference must own a directory directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
tasks = {'given_route', 'origin_destination', 'destination', 'next_road',
         'travel_type', 'congestion', 'abnormal_stop'}
if (run.get('kind') != 'stage4_pilot10_val_inference' or run.get('status') != 'completed'
        or run.get('split') != 'validation' or run.get('seed') != 42
        or run.get('test_dispatch_allowed') is not False or not run.get('gpu_hours', 0) > 0
        or set(run.get('tasks', {})) != tasks):
    raise ValueError('Completed seven-task H4 GPU validation required')
rows = run['tasks']['given_route']['rows']
if type(rows) is not int or rows <= 0 or run['total_requested_predictions'] != rows * len(tasks):
    raise ValueError('Complete H4 validation population required')

terminal = Path(run['sft_terminal']).relative_to(root)
if terminal.parts[:2] != ('artifacts', 'checks') or terminal.suffix != '.json':
    raise ValueError('H4 inference must own a JSON SFT terminal receipt')
terminal_path = regular(terminal)
terminal_sha = digest(terminal_path)
cert = json.loads(terminal_path.read_bytes())
if (terminal_sha != run['sft_terminal_sha256']
        or cert.get('kind') != 'stage4_pilot10_joint_sft_terminal' or cert.get('status') != 'passed'
        or cert.get('test_dispatch_allowed') is not False
        or any(cert.get(key) != run[key] for key in ('city', 'variant', 'arm', 'seed'))):
    raise ValueError('Own passed H4 SFT terminal required')

train_folder = Path(cert['sft_run']).relative_to(root)
if train_folder.parts[:3] != ('artifacts', 'runs', run['city']) or len(train_folder.parts) != 4:
    raise ValueError('Expected the city-owned real H4 SFT run')
train = train_folder / 'run.json'
train_path = regular(train)
train_sha = digest(train_path)
fit = json.loads(train_path.read_bytes())
if (train_sha != cert['sft_run_sha256'] or fit.get('kind') != 'stage4_pilot10_joint_sft_full'
        or fit.get('status') != 'completed' or fit.get('test_dispatch_allowed') is not False
        or any(fit.get(key) != run[key] for key in ('city', 'variant', 'arm', 'seed'))):
    raise ValueError('Completed certified H4 training manifest needed for paired comparison')

expected = {}
for task in sorted(tasks):
    spec = run['tasks'][task]
    if spec['rows'] != rows:
        raise ValueError('H4 tasks have different validation coverage')
    expected[f'{task}/batches.jsonl'] = spec['journal_sha256']
    for index, shard in enumerate(spec['shards']):
        name = f'{task}/chunk_{index:06d}.parquet'
        if shard['path'] != str(root / folder / name):
            raise ValueError('H4 prediction shard moved from its canonical path')
        expected[name] = shard['sha256']
    if not spec['shards'] or any(type(shard['rows']) is not int or shard['rows'] <= 0 for shard in spec['shards']):
        raise ValueError('Missing H4 prediction records')
    if sum(shard['rows'] for shard in spec['shards']) != rows:
        raise ValueError('Incomplete H4 task prediction shards')

inventory = {str(p.relative_to(root / folder)) for p in (root / folder).rglob('*')
             if p.is_file() and p != run_path}
if expected != run['output_sha256'] or inventory != set(expected):
    raise ValueError('Unexpected H4 inference output inventory or fingerprint')
files = {str(manifest): digest(run_path), str(terminal): terminal_sha, str(train): train_sha}
for name, sha in expected.items():
    selected = folder / name
    if digest(regular(selected)) != sha:
        raise ValueError('H4 prediction output changed: ' + str(selected))
    files[str(selected)] = sha
print(json.dumps(dict(protocol='h4', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    city=run['city'], variant=run['variant'], arm=run['arm'], files=files)))
"""


E4_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('E4 inference must own a directory directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
population = {'chengdu': 2605, 'porto': 2422}
rows = population.get(run.get('city'))
if (rows is None or run.get('kind') != 'stage3_e4_pilot10_eval' or run.get('operation') != 'infer'
        or run.get('status') != 'completed' or run.get('variant') != 'E3-c'
        or run.get('task') not in ('next_road', 'given_route')
        or run.get('arm') not in ('baseline', 'distill', 'distill_weak')
        or run.get('split') != 'validation' or run.get('seed') != 42
        or run.get('test_dispatch_allowed') is not False or run.get('type_evaluation_allowed') is not False
        or run.get('language_request_only') is not True or not run.get('gpu_hours', 0) > 0
        or run.get('requested') != rows or run.get('completed_samples') != rows):
    raise ValueError('Complete GPU E4 inference over the frozen validation population required')

terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
if (cert.get('kind') != 'stage3_e4_pilot10_student_sft_terminal' or cert.get('status') != 'passed'
        or cert.get('test_dispatch_allowed') is not False
        or cert.get('source_run_sha256') != run['source_sft_sha256']
        or any(cert.get(key) != run[key] for key in ('city', 'variant', 'arm', 'seed', 'packet_sha256'))):
    raise ValueError('E4 prediction does not bind its own passed SFT terminal')

files = {str(manifest): digest(run_path), str(terminal): terminal_sha}
files.update(batched_shards(folder, manifest, run, rows, 256))
print(json.dumps(dict(protocol='e4', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    city=run['city'], variant=run['variant'], arm=run['arm'], task=run['task'], files=files)))
"""

E4_E3A_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected a four-task E4 inference directory')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
city, arm = run.get('city'), run.get('arm')
rows = {'chengdu': 2605, 'porto': 2422}.get(city)
tasks = {'given_route': 768, 'next_road': 1, 'congestion': 8, 'abnormal_stop': 8}
expected = dict(kind='stage3_e4_pilot10_e3a_val', status='completed', operation='infer',
                variant='E3-a', split='validation', seed=42, test_dispatch_allowed=False,
                type_evaluation_allowed=False)
if (rows is None or arm not in ('baseline', 'distill', 'distill_weak')
        or any(run.get(k) != v for k,v in expected.items()) or not run.get('gpu_hours',0)>0
        or set(run.get('tasks', {})) != set(tasks)):
    raise ValueError('Expected the complete E4 E3-a four-task GPU inference')
terminal, terminal_sha, cert = paired_terminal(run, 'sft_terminal_sha256')
expected = dict(kind='stage3_e4_pilot10_e3a_student_sft_terminal', status='passed', city=city,
    variant='E3-a', arm=arm, source_run_sha256=run['source_sft_sha256'],
    packet_sha256=run['train_packet_sha256'], seed=42, test_dispatch_allowed=False,
    type_evaluation_allowed=False)
if any(cert.get(k) != v for k,v in expected.items()):
    raise ValueError('E4 predictions must match their certified student')
fit = Path(cert['run']).relative_to(root) / 'run.json'
if fit.parts[:3] != ('artifacts','runs',city) or digest(regular(fit)) != cert['source_run_sha256']:
    raise ValueError('E4 training receipt differs from the scored source')
shared = {}
for key in ('train_packet', 'val_packet'):
    path = Path(run[key]).relative_to(root) / 'run.json'
    sha = run[key+'_sha256']
    if digest(regular(path)) != sha:
        raise ValueError('E4 packet changed: '+str(path))
    shared[str(path)] = sha
outputs = {}
for task, reserve in tasks.items():
    spec = run['tasks'][task]
    if spec['rows'] != rows or spec['reserved_output_tokens'] != reserve or not spec['shards']:
        raise ValueError('Four-task request count or fixed output budget differs')
    outputs[f'{task}/batches.jsonl'] = spec['journal_sha256']
    total = 0
    for index, shard in enumerate(spec['shards']):
        name = f'{task}/chunk_{index:06d}.parquet'
        n = shard['rows']
        if shard['path'] != str(root/folder/name) or type(n) is not int or n <= 0:
            raise ValueError('E4 shard path or count differs')
        outputs[name] = shard['sha256']
        total += n
    if total != rows:
        raise ValueError('E4 task inference is incomplete')
actual = {str(p.relative_to(root/folder)) for p in (root/folder).rglob('*')
          if p.is_file() and p!=run_path}
if outputs != run['output_sha256'] or actual != set(outputs):
    raise ValueError('E4 prediction inventory differs')
files = {str(manifest):digest(run_path),str(terminal):terminal_sha,str(fit):cert['source_run_sha256']}
for name, sha in outputs.items():
    path = folder/name
    if digest(regular(path)) != sha:
        raise ValueError('E4 prediction or journal changed: '+str(path))
    files[str(path)] = sha
print(json.dumps(dict(protocol='e4-e3a',city=city,arm=arm,inference=str(folder),files=files,
    shared=shared,inference_sha256=files[str(manifest)])))
"""

POI_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected Porto E-POI inference directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
variant = run.get('variant')
if variant not in ('E3-a', 'E3-c'):
    raise ValueError('Expected a supported Porto POI tokenizer')
tag = '_e3a' if variant == 'E3-a' else ''
expected = dict(kind=f'stage3_porto_e_poi_pilot10{tag}_eval', operation='infer', status='completed',
                city='porto', variant=variant, seed=42, split='validation', test_dispatch_allowed=False,
                completed_samples=2422)
expected['val_requests' if tag else 'requested'] = 2422
if tag:
    expected['val_support_count'] = {'given_route': 2422, 'next_road': 2364}.get(run.get('task'))
if (any(run.get(k) != value for k, value in expected.items())
        or run.get('task') not in ('next_road', 'given_route') or run.get('arm') not in ('masked', 'poi')
        or not run.get('gpu_hours', 0) > 0
        or (run['task'] == 'given_route' and run.get('max_new_tokens') != 768)):
    raise ValueError('Complete matched Porto E-POI GPU validation required')
terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
keys = ('task', 'arm', 'seed', 'corpus_sha256')
if tag:
    keys += ('city', 'variant', 'verification_sha256')
if (cert.get('kind') != f'stage3_porto_e_poi_pilot10{tag}_sft_terminal' or cert.get('status') != 'passed'
        or cert.get('test_dispatch_allowed') is not False or cert.get('source_run_sha256') != run['sft_sha256']
        or any(cert.get(k) != run[k] for k in keys)):
    raise ValueError('E-POI prediction must retain its own paired SFT terminal')
files = {str(manifest): digest(run_path), str(terminal): terminal_sha}
files.update(batched_shards(folder, manifest, run, 2422, 1024))
shared = {}
if tag:
    preflight = Path(run['preflight']).relative_to(root)
    if preflight.parts[:2] != ('artifacts', 'checks') or len(preflight.parts) != 3:
        raise ValueError('Expected separately verified prompt-only Porto preflight')
    preflight_record = preflight / 'run.json'
    public = preflight / 'public_val.parquet'
    record = regular(preflight_record)
    proof = json.loads(record.read_bytes())
    if digest(record) != run['preflight_sha256'] or digest(regular(public)) != proof['blind_val_sha256']:
        raise ValueError('Frozen Porto POI preflight bytes changed')
    shared = {str(preflight_record): run['preflight_sha256'], str(public): proof['blind_val_sha256']}
print(json.dumps(dict(protocol='poi', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    city=run['city'], variant=run['variant'], arm=run['arm'], task=run['task'], files=files, shared=shared)))
"""

E2_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected an E2 inference directory directly under artifacts/inference')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
if run.get('kind') == 'stage3_e2_pilot10_cross_city_eval':
    contract = run['contract']
    rep, target, source = (contract[k] for k in ('representation', 'target_domain', 'source_domain'))
    rows = 2422
    source_sha = run['sft_run_sha256']
    requested, horizon = contract['requested'], contract['horizon']
    if target != 'porto':
        raise ValueError('Cross-city E2 requires its fixed Porto target')
elif run.get('kind') == 'stage3_e2_pilot10_qwen_route_eval':
    rep, target, source = (run[k] for k in ('representation', 'domain', 'source_domain'))
    rows = {('chengdu', 'chengdu'): 2605, ('porto_west', 'porto_east'): 773}.get((source, target))
    source_sha = run['sft_sha256']
    requested, horizon = run['requested'], run['horizon']
    if rows is None or run['decode'] != 'graph':
        raise ValueError('Expected an approved Chengdu or Porto East graph-constrained target')
else:
    raise ValueError('Expected completed E2 validation')
if ((source, target) not in {('chengdu', 'porto'), ('chengdu', 'chengdu'), ('porto_west', 'porto_east')}
        or rep not in ('raw', 'factors') or requested != rows
        or run.get('operation') != 'infer' or run.get('status') != 'completed'
        or run.get('seed') != 42 or run.get('split') != 'validation'
        or run.get('test_dispatch_allowed') is not False or run.get('completed_requests') != rows
        or not run.get('gpu_hours', 0) > 0 or horizon != 256):
    raise ValueError('Complete fixed-horizon E2 inference required')
terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
expected = dict(kind='stage3_e2_pilot10_qwen_route_sft_terminal', status='passed',
                source_domain=source, representation=rep, source_run_sha256=source_sha,
                corpus_sha256=run['corpus_sha256'], seed=42, test_dispatch_allowed=False)
if any(cert.get(k) != v for k, v in expected.items()):
    raise ValueError('E2 prediction must retain its own trained source adapter receipt')

name = folder / 'predictions.jsonl'
ledger = regular(name)
ledger_sha = digest(ledger)
if ledger_sha != run['predictions_sha256']:
    raise ValueError('E2 predictions differ from their sealed ledger')
with ledger.open() as handle:
    ids = [json.loads(line)['traj_id'] for line in handle]
if (len(ids) != rows or any(type(i) is not int for i in ids)
        or any(left >= right for left, right in zip(ids, ids[1:]))):
    raise ValueError('E2 prediction ledger has missing, duplicate or unordered requests')
inventory = {p for p in (root / folder).rglob('*') if p.is_file()}
if inventory != {run_path, ledger}:
    raise ValueError('Unexpected E2 prediction artifact inventory')
files = {str(manifest): digest(run_path), str(terminal): terminal_sha, str(name): ledger_sha}
print(json.dumps(dict(protocol='e2', inference=str(folder), verification=str(terminal),
    inference_sha256=files[str(manifest)], sft_verification_sha256=terminal_sha,
    source=source, target=target, representation=rep, files=files)))
"""

E5_BASELINE_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected an E5 prediction directory')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
city = run.get('city')
rows = {'chengdu': 2605, 'porto': 2422}.get(city)
expected = dict(kind='stage3_e5_pilot10_val', status='completed', mode='infer', layout='road_only',
                task='given_route', adapter_origin='existing_exact_e3c', split='validation', seed=42,
                requested_unique_samples=rows, completed_samples=rows, full_unique_coverage=True,
                batch_size=16, max_new_tokens=1024, sdpa_backend='math', test_dispatch_allowed=False)
if (rows is None or not run.get('gpu_hours', 0) > 0 or any(run.get(k) != v for k,v in expected.items())):
    raise ValueError('Complete exact E5 road-only generation required')
terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
expected = dict(kind='stage2_pilot10_portable_sft_terminal', status='passed', city=city,
                task='given_route', variant='E3-c', source_run_sha256=run['sft_sha256'],
                test_dispatch_allowed=False)
if any(cert.get(k) != v for k,v in expected.items()):
    raise ValueError('Mismatched frozen E3-c training certificate')
fit = Path(run['sft_run']).relative_to(root) / 'run.json'
preflight = Path(run['preflight']).relative_to(root) / 'run.json'
equiv = Path(f'artifacts/checks/stage3_{city}_e5_road_only_pilot10_given_route_e3c_equivalence_seed42_20261122_attempt1.json')
shared = {str(fit): run['sft_sha256'], str(terminal): terminal_sha,
              str(preflight): run['preflight_sha256'], str(equiv): run['baseline_equivalence_sha256']}
if any(digest(regular(name)) != sha for name,sha in shared.items()):
    raise ValueError('Frozen E5 baseline sources differ')
output = {'batches.jsonl'}
for i, shard in enumerate(run['shards']):
    name = f'predictions/chunk_{i:06d}.parquet'
    count = min(1024, rows-i*1024)
    if (count <= 0 or shard['rows'] != count or shard['path'] != str(root/folder/name)
            or shard['sha256'] != run['output_sha256'].get(name)):
        raise ValueError('E5 shard references differ')
    output.add(name)
actual = {str(path.relative_to(root/folder)) for path in (root/folder).rglob('*')
          if path.is_file() and path != run_path}
if actual != output or set(run['output_sha256']) != output or sum(s['rows'] for s in run['shards']) != rows:
    raise ValueError('E5 prediction files are missing or unexpected')
files = {str(manifest): digest(run_path)}
for name, sha in run['output_sha256'].items():
    path = folder/name
    if digest(regular(path)) != sha:
        raise ValueError('E5 prediction file changed: '+str(path))
    files[str(path)] = sha
print(json.dumps(dict(protocol='e5-baseline', city=city, inference=str(folder),
    inference_sha256=files[str(manifest)], files=files, shared=shared)))
"""

H4_CONDITION_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected a Stage 4 condition inference directory')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
city, task = run.get('city'),run.get('task')
rows = {'chengdu':2605,'porto':2422}.get(city)
expected = dict(kind='stage4_pilot10_condition_shuffle_inference', status='completed',
    variant='E3-a', sft_arm='joint_1_1', split='validation', seed=42, test_dispatch_allowed=False,
    fixed_reservation=768, requested_per_arm=rows)
if (rows is None or task not in ('given_route','origin_destination')
        or any(run.get(k)!=v for k,v in expected.items()) or not run.get('gpu_hours',0)>0
        or set(run.get('arms',{}))!={'original','shuffled'}):
    raise ValueError('Expected complete paired Stage 4 E3-a conditions')
terminal, terminal_sha, cert = paired_terminal(run, 'sft_terminal_sha256')
expected = dict(kind='stage4_pilot10_joint_sft_terminal', status='passed', city=city, arm='joint_1_1',
    variant='E3-a',seed=42,test_dispatch_allowed=False)
if str(root/terminal)!=run['sft_terminal'] or any(cert.get(k)!=v for k,v in expected.items()):
    raise ValueError('The paired conditions require the certified default joint adapter')
fit = Path(cert['sft_run']).relative_to(root) / 'run.json'
if fit.parts[:3]!=('artifacts','runs',city) or digest(regular(fit))!=cert['sft_run_sha256']:
    raise ValueError('The original joint fit manifest changed')
plan_path = Path(run['plan']).relative_to(root) / 'run.json'
plan_record = regular(plan_path)
if digest(plan_record) != run['plan_sha256']:
    raise ValueError('Frozen condition plan changed')
plan=json.loads(plan_record.read_bytes())
if plan['sources']['E3-a']['packet_sha256']!=run['val_packet_sha256']:
    raise ValueError('Different condition VAL packet')
spec = plan['tasks'][task]
if spec['assignment'] != f'{task}.npz':
    raise ValueError('Unexpected condition donor inventory')
assignment=plan_path.parent/spec['assignment']
if digest(regular(assignment)) != spec['assignment_sha256']:
    raise ValueError('Frozen condition donors changed')
shared = {str(plan_path):run['plan_sha256'],str(assignment):spec['assignment_sha256']}
files = {str(manifest):digest(run_path),str(terminal):terminal_sha,str(fit):cert['sft_run_sha256']}
inventory=set()
for arm, result in run['arms'].items():
    expected = spec['variants']['E3-a'][arm]
    if any(result[k]!=expected[k] for k in ('rows','prefix_tokens','padded_input_slots')):
        raise ValueError('Actual condition arm budgets differ from the frozen plan')
    total=0
    for i, item in enumerate(result['shards']):
        name=f'chunk_{i:06d}.parquet'
        path=folder/arm/name
        n=min(256,rows-total)
        if (n<=0 or item['file']!=name or item['rows']!=n
                or digest(regular(path))!=item['sha256']):
            raise ValueError('Condition shard content or order differs')
        total+=n
        inventory.add(str(path))
        files[str(path)]=item['sha256']
    if total!=rows:
        raise ValueError('Condition arm has incomplete predictions')
actual={str(p.relative_to(root)) for p in (root/folder).rglob('*') if p.is_file() and p!=run_path}
if inventory!=actual:
    raise ValueError('Unexpected paired condition outputs')
print(json.dumps(dict(protocol='h4-condition',city=city,task=task,inference=str(folder),files=files,
    shared=shared,inference_sha256=files[str(manifest)])))
"""

STYLE_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected an E-style inference directory')
manifest = folder / 'run.json'
run_path = regular(manifest)
run = json.loads(run_path.read_bytes())
city, arm = run.get('city'), run.get('arm')
rows = {'chengdu': 10420, 'porto': 9688}.get(city)
expected = dict(kind='stage3_e_style_pilot10_inference', status='completed', mode='infer',
                variant='E3-a', requested=rows, completed_samples=rows, seed=42, split='validation',
                proof_no_val_labels=True, test_dispatch_allowed=False, max_new_tokens=768)
if (rows is None or arm not in ('neutral', 'style') or not run.get('gpu_hours', 0) > 0
        or any(run.get(k) != v for k, v in expected.items())):
    raise ValueError('Expected complete E3-a blind style inference')
terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
sft = Path(run['source_sft']).relative_to(root)
if sft.parts[:3] != ('artifacts', 'runs', city) or len(sft.parts) != 4:
    raise ValueError('Expected the matching city E-style SFT run')
expected = dict(kind='stage3_e_style_pilot10_sft_terminal', status='passed', city=city,
                variant='E3-a', arm=arm, sft_run=str(root / sft), source_run_sha256=run['source_sft_sha256'],
                corpus_sha256=run['corpus_sha256'], verification_sha256=run['verification_sha256'],
                seed=42, test_dispatch_allowed=False)
if any(cert.get(k) != v for k, v in expected.items()):
    raise ValueError('E-style inference and SFT receipt differ')
files = batched_shards(folder, manifest, run, rows, 256)
files.update({str(manifest): digest(run_path), str(terminal): terminal_sha})
shared = {}
for path, sha in run['source_sha256'].items():
    absolute = Path(path)
    if absolute.parent == style_base:
        shared[path] = sha
        continue
    relative = absolute.relative_to(root)
    if relative.is_relative_to(sft):
        if digest(regular(relative)) != sha:
            raise ValueError('Recorded SFT source changed: '+path)
        files[str(relative)] = sha
    elif relative != terminal:
        shared[str(relative)] = sha
if files.get(str(sft / 'run.json')) != run['source_sft_sha256']:
    raise ValueError('Inference must bind the completed SFT manifest')
print(json.dumps(dict(protocol='style', city=city, arm=arm, inference=str(folder),
    inference_sha256=files[str(manifest)], shared=shared, files=files)))
"""

EQUANT_PLAN=REMOTE_CHECKS+r"""
folder = Path(sys.argv[1])
if folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3:
    raise ValueError('Expected an owned E-quant prediction folder')
metadata = folder / 'run.json'
run_path = regular(metadata)
run = json.loads(run_path.read_bytes())
city, quantizer = run.get('city'), run.get('quantizer')
rows = {'chengdu': 2605, 'porto': 2422}.get(city)
expected = dict(kind='stage3_equant_pilot10_given_route_inference', status='completed',
                operation='infer', split='validation', task='given_route', variant='E3-a',
                seed=42, data_fraction=.1, test_dispatch_allowed=False,
                selected_unique_coverage=True, requested_unique_samples=rows, completed_samples=rows)
if (rows is None or quantizer not in ('rq', 'vq512', 'fsq512')
        or any(run.get(k) != v for k, v in expected.items()) or not run.get('gpu_hours', 0) > 0):
    raise ValueError('Complete fixed E-quant GPU VAL required')
terminal, terminal_sha, cert = paired_terminal(run, 'terminal_sha256')
sft = Path(run['sft_run']).relative_to(root) / 'run.json'
if sft.parts[:3] != ('artifacts', 'runs', city) or digest(regular(sft)) != run['sft_sha256']:
    raise ValueError('Exact E-quant training manifest required')
fit = json.loads(regular(sft).read_bytes())
expected = dict(city=city, variant='E3-a', quantizer=quantizer, corpus_sha256=run['corpus_sha256'],
                seed=42, test_dispatch_allowed=False)
if (any(fit.get(k) != v or cert.get(k) != v for k, v in expected.items())
        or cert.get('status') != 'passed'
        or cert.get('kind') != 'stage3_equant_pilot10_given_route_sft_terminal'
        or cert.get('source_run_sha256') != run['sft_sha256'] or cert.get('sft_run') != run['sft_run']
        or fit.get('status') != 'completed' or fit.get('mode') != 'full'
        or fit.get('kind') != 'stage3_equant_pilot10_given_route_sft'
        or fit.get('control_corpus_sha256') != run['control_corpus_sha256']):
    raise ValueError('E-quant paired terminal and fitted corpus differ')
shared = {}
for key in ('corpus', 'control_corpus'):
    path = Path(fit[key] or fit['corpus']).relative_to(root) / 'run.json'
    if digest(regular(path)) != fit[key+'_sha256']:
        raise ValueError('Frozen E-quant corpus differs: ' + str(path))
    shared[str(path)] = fit[key+'_sha256']
files = {str(sft): run['sft_sha256'], str(terminal): terminal_sha}
outputs = run['output_sha256']
expected_outputs = {'batches.jsonl'} | {f'predictions/chunk_{i:06d}.parquet' for i in range(len(run['shards']))}
actual = {str(p.relative_to(root / folder)) for p in (root / folder).rglob('*')
          if p.is_file() and p != run_path}
if set(outputs) != expected_outputs or actual != expected_outputs:
    raise ValueError('Incomplete E-quant prediction journal or shard inventory')
total = 0
for index, shard in enumerate(run['shards']):
    name = f'predictions/chunk_{index:06d}.parquet'
    if (shard['path'] != str(root / folder / name) or shard['sha256'] != outputs[name]
            or type(shard['rows']) is not int or shard['rows'] <= 0):
        raise ValueError('E-quant prediction shard scope differs')
    total += shard['rows']
if total != rows:
    raise ValueError('E-quant prediction ledger does not cover complete VAL')
for name, sha in outputs.items():
    rel = folder / name
    if digest(regular(rel)) != sha:
        raise ValueError('E-quant prediction bytes changed: ' + str(rel))
    files[str(rel)] = sha
files[str(metadata)] = digest(run_path)
print(json.dumps(dict(protocol='equant', inference=str(folder), inference_sha256=files[str(metadata)],
    city=city, quantizer=quantizer, validation_rows=rows, sft_sha256=run['sft_sha256'],
    terminal_sha256=terminal_sha, git_revisions=sorted({fit['git_revision'], cert['git_revision'], run['git_revision']}),
    files=files, shared=shared)))
"""

RECEIVE=REMOTE_CHECKS+r"""

import os, shutil, tarfile, tempfile

plan=json.loads(sys.argv[1])
expected=plan['files']
os.umask(0o077)

def destination(name):
    rel=Path(name)
    p=root/rel
    if (rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!='artifacts'
            or p.resolve()!=p or p.is_symlink()):
        raise ValueError('Unexpected transfer destination: '+str(p))
    return p

for name, sha in plan.get('shared', {}).items():
    path = root / name
    if ((Path(name).is_absolute() and path.parent != style_base)
            or path.resolve(strict=True) != path or digest(path) != sha):
        raise ValueError('Shared scoring input differs: '+str(path))

for name, sha in expected.items():
    p=destination(name)
    if p.exists() and digest(regular(name))!=sha:
        raise ValueError('Refusing to replace different destination bytes: '+str(p))

# Verify the entire incoming stream before publishing any new artifact.
with tempfile.TemporaryDirectory(prefix='.val-transfer-',dir=root/'artifacts') as temp:
    staged={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as stream:
        for entry in stream:
            name=entry.name
            if name not in expected or name in staged or not entry.isreg():
                raise ValueError('Unexpected transfer archive member: '+name)
            path=Path(temp)/str(len(staged))
            with stream.extractfile(entry) as source, path.open('xb') as dest:
                shutil.copyfileobj(source,dest)
            if digest(path)!=expected[name]:
                raise ValueError('Incoming artifact differs: '+name)
            staged[name]=path
    if set(staged)!=set(expected):
        raise ValueError('Incomplete transfer archive')
    for name, path in staged.items():
        dest=destination(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            os.link(path,dest)
        except FileExistsError:
            if digest(regular(name))!=expected[name]:
                raise
    for name, sha in expected.items():
        if digest(regular(name))!=sha:
            raise ValueError('Published artifact differs: '+name)
"""


SSH = ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8',
       '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3']


def remote(host,argv,**options):
    command='cd '+shlex.quote(ROOT)+' && '+shlex.join(argv)
    return subprocess.run([*SSH,host,command],check=True,**options)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-run',required=True,help='Relative authoritative artifact path on 3090s')
    parser.add_argument('--protocol', choices=('stage2', 'h4', 'e4', 'poi', 'e2', 'style', 'e5-baseline', 'e4-e3a', 'h4-condition', 'equant'), default='stage2')
    args=parser.parse_args()
    path=PurePosixPath(args.inference_run)
    if (path.is_absolute() or '..' in path.parts or path.parts[:1]!=('artifacts',) or len(path.parts)<3
            or not re.fullmatch(r'[-a-zA-Z0-9_/]+',args.inference_run)):
        parser.error('Expected a relative inference artifact path')
    code = {'stage2': PLAN, 'h4': H4_PLAN, 'e4': E4_PLAN, 'poi': POI_PLAN, 'e2': E2_PLAN, 'style': STYLE_PLAN, 'e5-baseline': E5_BASELINE_PLAN, 'e4-e3a': E4_E3A_PLAN, 'h4-condition': H4_CONDITION_PLAN, 'equant': EQUANT_PLAN}[args.protocol]
    raw=remote('3090s',['python3','-c',code,str(path)],capture_output=True, text=True).stdout
    plan=json.loads(raw)
    source='cd '+shlex.quote(ROOT)+' && '+shlex.join(
        ['tar','--verbatim-files-from','--no-recursion','-cf','-','--',*plan['files']])
    with subprocess.Popen([*SSH,'3090s',source],stdout=subprocess.PIPE) as export:
        try:
            remote('4090s',['python3','-c',RECEIVE,raw],stdin=export.stdout)
        except BaseException:
            # A failed receiver no longer consumes the archive.
            if export.poll() is None:
                export.terminate()
            raise
        finally:
            export.stdout.close()
        if export.wait()!=0:
            raise RuntimeError('Source stream failed')
    plan.update(status='verified',source_host='3090s',destination_host='4090s',
        verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print(json.dumps(plan,indent=2))


if __name__=='__main__':
    main()
