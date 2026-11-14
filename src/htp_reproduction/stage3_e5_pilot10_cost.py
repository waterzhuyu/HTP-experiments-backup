"""Selected10% E5 TRAIN layout costs, never learned codes or a release gate.

Standalone CPU worker only. Existing queues do not dispatch this module.
Verification replays the same deterministic rule implementation from original
selected inputs; it is not an independent implementation of the split rules.
"""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from .common import ROOT, UPSTREAM, dump_json, revision, sha256
from .h1_sources import CITY_COUNTS
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_segments import road_blocks
from .stage2_text import build_shared_tokenizer
from .stage3_e5 import E5Rule, observed_motion, refine_road_blocks


CONFIG = 'configs/stage3_e5_pilot10_cost.json'
VARIANTS = ('road_only', 'fixed8_road', 'rule_gap0s', 'rule_gap15s', 'rule_gap30s', 'rule_gap60s')
KIND = 'stage3_e5_pilot10_train_layout_cost'


def code_paths():
    """Pin the complete local relative-import closure, including lazy imports."""
    todo = [Path(__file__).resolve()]
    found = set()
    package = ROOT/'src/htp_reproduction'
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module] if node.module else [a.name for a in node.names]
                for name in names:
                    dependency = package/(name.replace('.', '/')+'.py')
                    if not dependency.is_file():
                        raise ValueError('Unresolved local source dependency: '+name)
                    todo.append(dependency)
    # Upstream modules are imported through load_upstream/sys.path.
    found.update(UPSTREAM/p for p in ('utils.py', 'model/rqvae.py', 'model/rq_quant.py', 'model/unet.py'))
    found.update(ROOT/p for p in (CONFIG, 'configs/stage3_e5_rules.json', 'pyproject.toml', 'uv.lock'))
    return sorted(str(p.relative_to(ROOT)) for p in found)


def rules_config():
    cfg = json.loads((ROOT/CONFIG).read_text())
    previous = json.loads((ROOT/'configs/stage3_e5_rules.json').read_text())
    if (cfg.get('policy') != POLICY or cfg.get('seed') != 42
            or cfg.get('data_fraction') != .1 or cfg.get('split') != 'train'
            or cfg.get('training_dispatch_allowed') is not False
            or cfg.get('test_dispatch_allowed') is not False
            or cfg.get('full_dispatch_allowed') is not False
            or list(cfg.get('rules', {})) != list(VARIANTS[2:])
            or cfg['rules'] != previous['rules']):
        raise ValueError('Frozen pilot10 TRAIN rule grid required; no new tuned thresholds')
    return cfg, {name:E5Rule(**value) for name,value in cfg['rules'].items()}


def training_population(city, manifest):
    """Authenticate the shared selected TRAIN and pin the current native cache.

    This adapter can be reused by future independent E5 pilot workers. It does
    not call or relax production_dataset/fit_full_e5 and never fits on VAL.
    """
    if city not in CITY_COUNTS:
        raise ValueError('Explicit supported city required')
    dataset = PilotNativeDataset(city, manifest, 'train')
    source = dataset.source
    ids = np.load(dataset.manifest/'train_traj_ids.npy', allow_pickle=False)
    rows = np.load(dataset.manifest/'train_raw_rows.npy', allow_pickle=False)
    if (len(dataset) != CITY_COUNTS[city]['train']//10 or source['city'] != city
            or not np.array_equal(dataset.indices, rows)
            or ids.tolist() != [int(x['traj_id']) for x in dataset.records]
            or source['prepared']['normalization'] != dataset.record['normalization']):
        raise ValueError('Selected TRAIN population/normalization differs')
    cache = ROOT/f'artifacts/stage2_native/{city}_20261114_attempt1'
    cached = source['evidence'].record(cache/'run.json')
    for name,digest in cached['output_sha256'].items():
        source['evidence'].check(cache/name, digest)
    source['evidence'].recheck()
    return dataset, ids


def scan(dataset, expected_ids, rules, progress=None):
    ids = np.asarray(expected_ids)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids)
            or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1])
            or len(dataset) != len(ids) or tuple(rules) != VARIANTS[2:]):
        raise ValueError('Exact canonical selected TRAIN IDs and frozen rule order required')
    n = len(ids)
    arrays = {k:np.zeros(n, dtype=np.int64) for k in
              ('traj_ids', 'raw_rows', 'observed_points', 'zero_dt', 'road_occurrences', 'empty_occurrences')}
    arrays.update(distance_m=np.zeros(n), duration_s=np.zeros(n),
        rq_tuples=np.zeros((n,6), dtype=np.int64), target_tokens=np.zeros((n,6), dtype=np.int64),
        candidate_events=np.zeros((n,4), dtype=np.int64), accepted_events=np.zeros((n,4), dtype=np.int64))
    seen = set()
    for i in range(n):
        row = dataset[i]; r = row['record']; raw = row['raw_row']
        if (type(raw) not in (int,np.int64,np.int32) or int(raw) < 0 or int(raw) in seen
                or int(r['traj_id']) != int(ids[i])):
            raise ValueError('Wrong/repeated selected raw row or canonical trip ID')
        seen.add(int(raw))
        t = np.asarray(r['time_seq'])
        base = road_blocks(r['path'], row['occurrence'], t, variant='E3-c')
        motion = observed_motion(r['gps_seq'], t)
        count = sum(b.count > 0 for b in base)
        counts = [count, sum((b.count+7)//8 for b in base)]
        for j,rule in enumerate(rules.values()):
            blocks,events = refine_road_blocks(base, t, motion['incoming_speed_mps'], rule=rule)
            accepted = sum(e['accepted'] for e in events)
            nonempty = sum(b.count > 0 for b in blocks)
            if nonempty != count+accepted or sum(b.count for b in blocks) != len(t):
                raise ValueError('Rule partition changed original point support')
            arrays['candidate_events'][i,j] = len(events)
            arrays['accepted_events'][i,j] = accepted
            counts.append(nonempty)
        arrays['traj_ids'][i] = ids[i]; arrays['raw_rows'][i] = raw
        arrays['observed_points'][i] = len(t)
        arrays['distance_m'][i] = motion['interval_m'].sum()
        arrays['duration_s'][i] = float(t[-1]-t[0])
        arrays['zero_dt'][i] = motion['zero_time_intervals']
        arrays['road_occurrences'][i] = len(base)
        arrays['empty_occurrences'][i] = sum(b.count == 0 for b in base)
        arrays['rq_tuples'][i] = counts
        arrays['target_tokens'][i] = 3+2*len(base)+arrays['empty_occurrences'][i]+5*np.asarray(counts)
        if progress is not None and ((i+1)%4096 == 0 or i+1 == n):
            progress(i+1)
    return arrays


def statistics(values):
    x = np.asarray(values)
    return dict(sum=int(x.sum()), mean=float(x.mean()), min=int(x.min()), max=int(x.max()),
                quantiles={str(q):float(np.quantile(x,q)) for q in (.5,.9,.95,.99)})


def summarize(arrays):
    km = float(arrays['distance_m'].sum()/1000)
    if not np.isfinite(km) or km <= 0:
        raise ValueError('Positive total selected TRAIN distance required')
    costs, tuples = arrays['target_tokens'], arrays['rq_tuples']
    return dict(selected_unique_coverage=len(arrays['traj_ids']),
        total_observed_points=int(arrays['observed_points'].sum()), total_distance_km=km,
        zero_dt_intervals=int(arrays['zero_dt'].sum()),
        zero_distance_trips=int(np.count_nonzero(arrays['distance_m']==0)),
        layouts={name:dict(rq_tuples=statistics(tuples[:,j]), target_tokens=statistics(costs[:,j]),
            corpus_tokens_per_km=float(costs[:,j].sum()/km),
            target_ratio_to_road_only=float(costs[:,j].sum()/costs[:,0].sum()),
            trips_equal_road_only=int(np.count_nonzero(costs[:,j]==costs[:,0])),
            added_blocks=int((tuples[:,j]-tuples[:,0]).sum())) for j,name in enumerate(VARIANTS)})


def tokenizer_proof(model, num_roads):
    tokenizer,vocab = build_shared_tokenizer(model, num_roads)
    symbols = vocab['added_tokens']
    if tokenizer.encode(''.join(symbols), add_special_tokens=False) != [tokenizer.convert_tokens_to_ids(x) for x in symbols]:
        raise ValueError('All shared adjacent symbols must be atomic')
    if len(tokenizer.encode('<|im_end|>', add_special_tokens=False)) != 1:
        raise ValueError('Atomic EOS required')
    # Never read model weight files. These are the original base token semantics.
    hashes = {str(p.resolve()):sha256(p) for p in Path(model).iterdir()
              if p.suffix in {'.json','.txt','.model','.jinja'}}
    if not hashes:
        raise ValueError('Pinned base tokenizer files required')
    return dict(alphabet_adjacency_verified=len(symbols), vocabulary_size=len(tokenizer), hashes=hashes)


def provenance(dataset, model, names):
    proof = tokenizer_proof(model, dataset.source['cfg']['num_roads'])
    evidence = dataset.source['evidence']
    for p,digest in proof['hashes'].items():
        evidence.check(p,digest)
    evidence.recheck()
    return dict(source_sha256=evidence.hashes.copy(), tokenizer_proof=proof,
        source_code_sha256={p:sha256(ROOT/p) for p in names})


def check_pins(record, *, producer=False):
    if set(record['source_code_sha256']) != set(code_paths()):
        raise ValueError('Exact source closure inventory required')
    for mapping,base in ((record['source_sha256'],None),(record['source_code_sha256'],ROOT)):
        for name,digest in mapping.items():
            p = Path(name) if base is None else base/name
            if sha256(p) != digest:
                raise ValueError('Pinned source changed: '+name)
            if producer and base is not None:
                data = subprocess.check_output(['git','show',record['git_revision']+':'+name],cwd=ROOT)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError('Producer Git source differs: '+name)


def build(args, out, record):
    cfg,rules = rules_config()
    ds,ids = training_population(args.city, args.manifest)
    record.update(provenance(ds, args.model, code_paths()), rules=cfg,
        selected_train_rows=len(ds), selected_train_normalization=ds.record['normalization'],
        population_manifest=str(ds.manifest), population_manifest_sha256=sha256(ds.manifest/'run.json'),
        variants=list(VARIANTS), tokenizer_base=str(Path(args.model).resolve()),
        token_formula='3 + 2*road_occurrences + empty_occurrences + 5*nonempty_blocks (includes EOS)',
        model_execution='none: layout costs only; no RQ/LLM forward, learned codes, loss or updates',
        fixed8_interpretation='fixed8 within-road layout under the same duration grammar; not a trained E3-b model',
        budget_scope='target grammar counts only; no prompt/padding/compute/SFT budget equality',
        source_scope='selected TRAIN rows; inherited parent files may be hashed/read, no VAL/TEST cost rows')
    dump_json(out/'run.json', record)
    def progress(n):
        record['processed_rows']=n; dump_json(out/'run.json',record)
    arrays = scan(ds, ids, rules, progress)
    record['summary'] = summarize(arrays)
    np.savez_compressed(out/'train_layout_costs.npz', **arrays)
    record['output_sha256']={'train_layout_costs.npz':sha256(out/'train_layout_costs.npz')}
    ds.source['evidence'].recheck(); check_pins(record)


def verify(args):
    path = owned(args.run); before = sha256(path/'run.json')
    r = json.loads((path/'run.json').read_text())
    required = dict(kind=KIND,status='completed',city=args.city,seed=42,population_policy=POLICY,
        data_fraction=.1,device='cpu',cpu_threads=1,full_dispatch_allowed=False,
        test_dispatch_allowed=False,training_dispatch_allowed=False,actual_budget_matched=False,
        formal_hypothesis_result=False,variants=list(VARIANTS),experiment_id=path.name,
        population_manifest=str(owned(args.manifest)),tokenizer_base=str(Path(args.model).resolve()))
    if any(type(r.get(k)) is not type(v) or r[k] != v for k,v in required.items()):
        raise ValueError('Own explicit completed pilot10 TRAIN audit required')
    if r.get('population_manifest_sha256') != sha256(owned(args.manifest)/'run.json'):
        raise ValueError('Explicit population differs')
    check_pins(r, producer=True)
    files={str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()}
    if files != {'run.json','train_layout_costs.npz'} or set(r.get('output_sha256',{})) != {'train_layout_costs.npz'}:
        raise ValueError('Exact cost output inventory required')
    if sha256(path/'train_layout_costs.npz') != r['output_sha256']['train_layout_costs.npz']:
        raise ValueError('Cost arrays changed')
    cfg,rules=rules_config(); ds,ids=training_population(args.city,args.manifest)
    if (r.get('rules') != cfg or r.get('selected_train_rows') != len(ds)
            or r.get('processed_rows') != len(ds)
            or r.get('selected_train_normalization') != ds.record['normalization']
            or provenance(ds,args.model,code_paths()) != {k:r[k] for k in ('source_sha256','tokenizer_proof','source_code_sha256')}):
        raise ValueError('Source/normalization/tokenizer provenance differs')
    replay=scan(ds,ids,rules)
    with np.load(path/'train_layout_costs.npz',allow_pickle=False) as saved:
        if set(saved.files) != set(replay):
            raise ValueError('Cost array inventory differs')
        for name,value in replay.items():
            if saved[name].dtype != value.dtype or not np.array_equal(saved[name],value):
                raise ValueError('Original selected input replay differs: '+name)
    if r.get('summary') != summarize(replay):
        raise ValueError('Recomputed selected summaries differ')
    ds.source['evidence'].recheck(); check_pins(r,producer=True)
    if sha256(path/'run.json') != before:
        raise ValueError('Producer manifest changed')
    return dict(source_run=str(path),producer_git=r['git_revision'],producer_run_sha256=before,
        selected_train_rows=len(ds),all_cost_arrays_replayed=True,
        limitation='Same deterministic rule code replay, not independent rule implementation; no trained E5, distortion, fairness gate or quality.')


def owned(path):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Artifacts must remain in authoritative remote workspace')
    return p


@contextmanager
def cpu_slot():
    p=ROOT/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['build','verify'],required=True)
    parser.add_argument('--city',choices=list(CITY_COUNTS),required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--model',default='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    parser.add_argument('--run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or (a.mode=='verify') != (a.run is not None):
        parser.error('Empty CUDA visibility; --run required exactly for verify')
    torch.set_num_threads(1)
    git=revision(); output=owned(a.output)
    if 'pilot10' not in output.name:
        parser.error('Independent pilot10 output ID required')
    with cpu_slot():
        output.mkdir(parents=True,exist_ok=False); start=time.monotonic()
        r=dict(experiment_id=output.name,kind=KIND if a.mode=='build' else KIND+'_verification',
            status='running',city=a.city,seed=42,population_policy=POLICY,data_fraction=.1,
            device='cpu',cpu_threads=1,gpu_hours=0,git_revision=git,
            full_dispatch_allowed=False,test_dispatch_allowed=False,training_dispatch_allowed=False,
            actual_budget_matched=False,formal_hypothesis_result=False,
            started_utc=datetime.now(timezone.utc).isoformat(),
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            source_code_sha256={p:sha256(ROOT/p) for p in code_paths()})
        dump_json(output/'run.json',r)
        try:
            if a.mode=='build':
                build(a,output,r); r['status']='completed'
            else:
                r.update(verify(a)); r['status']='passed'
        except BaseException:
            r.update(status='failed',error=traceback.format_exc()); raise
        finally:
            r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat())
            dump_json(output/'run.json',r)


if __name__=='__main__':
    main()
