"""Construct OD task text/shards using checked public conditions and native answers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import write_split
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_od_conditions import OD_FIELDS
from .stage4_pilot10_od_contract import CITY_VIEW, supervised_row

VARIANTS = ('E3-a', 'E3-b', 'E3-c')


def artifact_for(category, name):
    return ROOT / 'artifacts' / category / name


def load_conditions(folder, manifest, city, digest, ev):
    folder, manifest = owned(folder), owned(manifest)
    ev.check(folder/'run.json', digest)
    r = json.loads((folder/'run.json').read_text())
    kind = 'stage4_pilot10_origin_destination_conditions'
    if (r.get('status') != 'completed' or r.get('kind') != kind or r.get('city') != city
            or r.get('population_manifest') != str(manifest) or r.get('population_policy') != POLICY
            or r.get('data_fraction') != .1 or r.get('seed') != 42 or r.get('test_dispatch_allowed') is not False
            or tuple(r.get('feature_columns', ())) != OD_FIELDS or set(r.get('splits', {})) != set(SPLITS)):
        raise ValueError('Own exact fixed 10% public OD conditions required')
    entry = ROOT/'src/htp_reproduction/stage4_pilot10_od_conditions.py'
    verify_code(r, ev, paths=code_paths(entry))
    source = r['source_sha256']
    ev.check(manifest/'run.json', source[str(manifest/'run.json')])
    values, n = {}, r['num_roads']
    if set(r['output_sha256']) != {s+'_conditions.npz' for s in SPLITS}:
        raise ValueError('Unexpected condition outputs')
    for split in SPLITS:
        path = manifest/(split+'_traj_ids.npy')
        ev.check(path, source[str(path.resolve())])
        canonical = np.load(path, allow_pickle=False)
        name = split+'_conditions.npz'
        ev.check(folder/name, r['output_sha256'][name])
        with np.load(folder/name, allow_pickle=False) as pdata:
            if set(pdata.files) != set(OD_FIELDS):
                raise ValueError('OD source must carry exactly the public condition fields')
            arrays = tuple(pdata[k] for k in OD_FIELDS)
        ids, a, b, seconds, week = arrays
        if (not np.array_equal(ids, canonical) or any(x.shape != canonical.shape for x in arrays)
                or any(x.dtype.kind not in 'iu' for x in arrays[:4]) or week.dtype != np.bool_
                or np.any((a < 0) | (a >= n) | (b < 0) | (b >= n) | (seconds < 0) | (seconds >= 86400))
                or r['splits'][split]['trips'] != len(canonical)):
            raise ValueError('Frozen OD population/condition values differ')
        values[split] = arrays
    return values, n


def audited_native(city, variant, counts, num_roads, ev):
    stem = f"stage2_{city}_{variant.lower().replace('-', '')}_pilot10_full_native_encoding"
    terminal = artifact_for('checks', stem + '_terminal_seed42_attempt1.json')
    directory = artifact_for('stage2_encoded', stem + '_seed42_attempt1')
    t = ev.record(terminal)
    required = dict(kind='stage2_pilot10_encoding_terminal_verification', status='passed', city=city,
                    variant=variant, view='full_native', seed=42, counts=counts,
                    test_dispatch_allowed=False)
    if any(t.get(k) != v for k,v in required.items()) or Path(t['encoded']).resolve() != directory:
        raise ValueError('Passed Stage2 own native code verification required')
    ev.check(directory/'run.json', t['encoded_manifest_sha256'])
    metadata = json.loads((directory/'run.json').read_text())
    if (metadata['status'] != 'completed' or metadata['model_provenance'] != t['model_provenance']
            or metadata['counts'] != counts or metadata['num_roads'] != num_roads
            or metadata['selected_unique_coverage'] != sum(counts.values())):
        raise ValueError('Own native-code terminal file/coverage differs')
    return directory, metadata, terminal


def audited_qwen_tokenizer(city, variant, counts, ev):
    stem = f"stage2_{city}_{variant.lower().replace('-', '')}_pilot10_given_route_corpus"
    terminal = artifact_for('checks', stem + '_terminal_seed42_attempt1.json')
    directory = artifact_for('stage2_tasks', stem + '_seed42_attempt1')
    t = ev.record(terminal)
    required = dict(kind='stage2_pilot10_task_terminal_verification', status='passed', city=city,
                    variant=variant, task='given_route', seed=42, counts=counts,
                    test_dispatch_allowed=False)
    if any(t.get(k) != v for k,v in required.items()) or Path(t['corpus']).resolve() != directory:
        raise ValueError('Previously verified shared Qwen tokenizer required')
    ev.check(directory/'run.json', t['source_run_sha256'])
    r = json.loads((directory/'run.json').read_text())
    config = {name: h for name,h in r['output_sha256'].items() if name.startswith('tokenizer/')}
    root = directory/'tokenizer'
    if (not config or set(config) != {str(p.relative_to(directory)) for p in root.iterdir() if p.is_file()}):
        raise ValueError('Shared tokenizer inventory differs')
    for name,h in config.items():
        ev.check(directory/name, h)
        if t['verified_artifact_sha256'].get(str((directory/name).resolve())) != h:
            raise ValueError('Shared tokenizer file does not match the previous terminal audit')
    ev.check(directory/'shared_vocabulary.json', r['output_sha256']['shared_vocabulary.json'])
    vocab = json.loads((directory/'shared_vocabulary.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    if (len(tokenizer) != vocab['vocabulary_size'] or tokenizer.convert_tokens_to_ids(vocab['added_tokens']) != vocab['added_ids']
            or tokenizer.eos_token != '<|im_end|>'):
        raise ValueError('Shared Qwen token IDs or EOS differ')
    return tokenizer, r['context_capacity'], str(root), vocab


def rows_for_split(folder, metadata, split, conditions, *, city, variant, num_roads, evidence):
    pos, count = 0, len(conditions[0])
    local = metadata['splits'][split]
    if local['status'] != 'completed' or local['expected'] != count:
        raise ValueError('Incomplete frozen source split')
    for i, chunk in enumerate(local['chunks']):
        path = folder/split/f'chunk_{i:06d}.jsonl'
        if Path(chunk['path']).resolve() != path:
            raise ValueError('Unexpected native target shard path')
        evidence.check(path, chunk['sha256'])
        with path.open() as stream:
            source = [json.loads(line) for line in stream]
        if len(source) != min(count-pos, 2048) or len(source) != chunk['rows']:
            raise ValueError('Native target chunk shape differs')
        rows = [supervised_row(city, item, row, variant=variant, num_roads=num_roads)
                for item,row in zip(zip(*(a[pos:pos+len(source)] for a in conditions), strict=True), source, strict=True)]
        pos += len(rows)
        for k in range(0, len(rows), 1024):
            yield rows[k:k+1024]
    if pos != count:
        raise ValueError('Native answer/OD condition identity join must cover every requested ID')


def execute(a, out, r):
    ev = Evidence()
    public, size = load_conditions(a.conditions, a.manifest, a.city, a.conditions_sha256, ev)
    ids = {s: arrays[0] for s,arrays in public.items()}
    counts = {s:len(v) for s,v in ids.items()}
    folder, metadata, terminal = audited_native(a.city, a.variant, counts, size, ev)
    tokenizer, capacity, tok_path, vocab = audited_qwen_tokenizer(a.city, a.variant, counts, ev)
    shared_source = dict(ids=ids, counts=counts)
    r.update(counts=counts, num_roads=size, native_code_terminal=str(terminal), target_model=metadata['model_provenance'],
             state='tokenizing', tokenizer=tok_path, context_capacity=capacity, vocabulary_size=vocab['vocabulary_size'])
    dump_json(out/'run.json', r)
    for split in SPLITS:
        def progress(state):
            r['splits'][split] = state
            dump_json(out/'run.json',r)
        batches = rows_for_split(folder,metadata,split,public[split],city=a.city,variant=a.variant,
                                 num_roads=size,evidence=ev)
        result = write_split(batches,source=shared_source,split=split,task='origin_destination',
                             tokenizer=tokenizer,capacity=capacity,folder=out/split,progress=progress)
        if result['status_counts'] != {'full_native':counts[split]}:
            raise ValueError('OD record count or failure denominator changed')
    ev.recheck()
    r.update(output_sha256={str(p.relative_to(out)):sha256(p) for p in out.glob('*/*.parquet')},
             source_sha256=ev.hashes, selected_unique_coverage=sum(counts.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=CITY_VIEW, required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    for field in ['manifest','conditions','output']:
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--conditions-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU-only Qwen tokenization')
    git, out = revision(), owned(a.output)
    files = sorted(set(code_paths(__file__)) | {'third_party/htp/stage3_traj_generation.py'})
    hashes = {name:sha256(ROOT/name) for name in files}
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    r = dict(kind='stage4_pilot10_origin_destination_corpus',status='running',state='authenticate',city=a.city,variant=a.variant,
        seed=42,population_policy=POLICY,data_fraction=.1,conditions=str(owned(a.conditions)),conditions_sha256=a.conditions_sha256,
        population_manifest=str(owned(a.manifest)),test_dispatch_allowed=False,formal_hypothesis_result=False,gpu_hours=0,
        source_code_sha256=hashes,git_revision=git,started_utc=datetime.now(timezone.utc).isoformat(),splits={},
        prompt_fields='City and fixed cadence, original start/end road IDs, observed local departure clock and weekday/weekend',
        answer_fields='Full original route plus verified own E3 pattern codes; no coordinate or reference timestamp answer',
        loss_boundary='Only assistant answer + EOS supervised; no prompt labels or truncation',
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        execute(a,out,r)
        if any(sha256(ROOT/name)!=d for name,d in hashes.items()):
            raise ValueError('OD corpus code changed')
        r.update(status='completed',state='completed')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(out/'run.json',r)


if __name__ == '__main__':
    main()
