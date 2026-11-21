"""Check every OD example and its Qwen answer boundary against immutable sources."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_task_corpus import summarize_lengths, tokenize_rows
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_od_corpus import audited_native, audited_qwen_tokenizer, load_conditions, rows_for_split

ROAD_IN_PROMPT = re.compile(r'<road_([0-9]+)>')


def checksum_prompt(hash_, row):
    prefix = row['input_ids'][:row['prefix_tokens']]
    hash_.update(np.asarray([row['traj_id'], len(prefix)], dtype='<i8').tobytes())
    hash_.update(np.asarray(prefix, dtype='<i8').tobytes())


def verify(a, evidence):
    root = owned(a.corpus)
    record = evidence.record(root/'run.json')
    if (record.get('kind') != 'stage4_pilot10_origin_destination_corpus' or record.get('status') != 'completed'
            or record.get('state') != 'completed' or record.get('seed') != 42 or record.get('population_policy') != POLICY
            or record.get('test_dispatch_allowed') is not False
            or evidence.hashes[str(root/'run.json')] != a.corpus_sha256 or set(record.get('splits', {})) != set(SPLITS)):
        raise ValueError('Own completed fixed pilot OD corpus required')
    entry = ROOT/'src/htp_reproduction/stage4_pilot10_od_corpus.py'
    verify_code(record, evidence, paths=sorted(set(code_paths(entry)) | {'third_party/htp/stage3_traj_generation.py'}))
    city, variant = record['city'], record['variant']
    conditions, num_roads = load_conditions(record['conditions'],record['population_manifest'],city,record['conditions_sha256'],evidence)
    counts = {s:len(x[0]) for s,x in conditions.items()}
    native, metadata, _ = audited_native(city,variant,counts,num_roads,evidence)
    tokenizer, capacity, path, vocab = audited_qwen_tokenizer(city,variant,counts,evidence)
    if (counts != record['counts'] or num_roads != record['num_roads'] or path != record['tokenizer']
            or capacity != record['context_capacity'] or vocab['vocabulary_size'] != record['vocabulary_size']
            or sum(counts.values()) != record['selected_unique_coverage']):
        raise ValueError('Context, road vocabulary or selected split size differs')
    output_paths = {str(p.relative_to(root)) for p in root.glob('*/*.parquet')}
    if output_paths != set(record['output_sha256']) or sorted(p.name for p in root.iterdir()) != ['run.json','train','validation']:
        raise ValueError('Unexpected corpus output inventory')
    splits = {}
    for role in SPLITS:
        split = record['splits'][role]
        n = 0
        lengths = {'prefix':[],'target':[],'context':[]}
        stream = rows_for_split(native,metadata,role,conditions[role],city=city,variant=variant,
                                num_roads=num_roads,evidence=evidence)
        prefix_digest = hashlib.sha256()
        for i,(gold,shard) in enumerate(zip(stream,split['shards'],strict=True)):
            path = root/role/f'chunk_{i:06d}.parquet'
            if Path(shard['path']).resolve() != path or record['output_sha256'][str(path.relative_to(root))] != shard['sha256']:
                raise ValueError('Unexpected training shard dependency')
            evidence.check(path,shard['sha256'])
            stored = pq.read_table(path).to_pylist()
            if len(stored) != shard['rows'] or stored != tokenize_rows(tokenizer,gold,max_context=capacity):
                raise ValueError('Supervised fields differ from the independently reloaded inputs')
            for k,row in enumerate(stored):
                endpoint = (int(conditions[role][1][n+k]), int(conditions[role][2][n+k]))
                prompt_roads = tuple(int(j) for j in ROAD_IN_PROMPT.findall(row['prompt']))
                if prompt_roads != endpoint or row['input_ids'][-1] != tokenizer.eos_token_id:
                    raise ValueError('Non-OD road field or missing assistant EOS')
                checksum_prompt(prefix_digest,row)
                lengths['prefix'].append(row['prefix_tokens'])
                lengths['target'].append(row['target_tokens'])
                lengths['context'].append(len(row['input_ids']))
            n += len(stored)
        stats = {k:summarize_lengths(values) for k,values in lengths.items()}
        if n != counts[role] or n != split['samples'] or stats != split['token_lengths']:
            raise ValueError('Coverage or token statistics differ')
        splits[role] = dict(samples=n, ordered_prompt_token_sha256=prefix_digest.hexdigest(),
                            token_lengths=stats,total_target_tokens=sum(lengths['target']))
    evidence.recheck()
    return record, splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--corpus-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    out, git = owned(a.output), revision()
    if out.exists():
        raise FileExistsError(out)
    evidence=Evidence()
    r, splits=verify(a,evidence)
    cert=dict(kind='stage4_pilot10_od_corpus_verification',status='passed',city=r['city'],variant=r['variant'],
        source_run=str(owned(a.corpus)),source_run_sha256=a.corpus_sha256, verified_utc=datetime.now(timezone.utc).isoformat(),
        git_revision=git, seed=42,gpu_hours=0,source_sha256=evidence.hashes,splits=splits,
        scope='Full text/Qwen boundary/source-byte replay of the selected cohort. No training, generated coordinates or quality.',
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out,cert)
    print(json.dumps(dict(city=r['city'],variant=r['variant'],sha256=sha256(out),splits=splits)),flush=True)


if __name__ == '__main__':
    main()
