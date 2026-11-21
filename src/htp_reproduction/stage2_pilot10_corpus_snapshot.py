"""Inventory the already certified E3 pilot10 token corpora for a second host."""
import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_task_corpus import TASKS, verify_code
from .verify_stage2_pilot10_task_corpus import SOURCES as TERMINAL_SOURCES

CITIES = ('chengdu', 'porto')
VARIANTS = ('E3-a', 'E3-b', 'E3-c')
SPLITS = ('train', 'validation')
KINDS = 'e3_pilot10_certified_task_transfer'
EXPECTED_COUNTS = {'chengdu': (51653, 2605), 'porto': (51377, 2422)}


def require_fields(record, fields):
    for key, value in fields.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f'Unexpected {key}: {record.get(key)!r}')


def add_file(files, path, expected=None):
    resolved = path.resolve(strict=True)
    if path != resolved or not resolved.is_relative_to(ROOT/'artifacts') or not path.is_file():
        raise ValueError(f'Noncanonical task artifact: {path}')
    digest = sha256(path)
    name = str(path.relative_to(ROOT))
    if ((expected is not None and digest != expected)
            or (name in files and files[name] != digest)):
        raise ValueError(f'Artifact checksum differs: {path}')
    files[name] = digest
    return digest


def safe_child(parent, name):
    path = parent/name
    if Path(name).is_absolute() or '..' in Path(name).parts or not path.is_relative_to(parent):
        raise ValueError(f'Nonlocal task output: {name}')
    return path


def inspect_task(files, evidence, city, variant, task):
    counts = dict(zip(SPLITS, EXPECTED_COUNTS[city], strict=True))
    variant_slug = variant.lower().replace('-', '')
    prefix = f'stage2_{city}_{variant_slug}_pilot10_{task}_corpus'
    folder = ROOT/'artifacts/stage2_tasks'/f'{prefix}_seed42_attempt1'
    producer_path = folder/'run.json'
    terminal_path = ROOT/'artifacts/checks'/f'{prefix}_terminal_seed42_attempt1.json'
    run = json.loads(producer_path.read_bytes())
    terminal = json.loads(terminal_path.read_bytes())
    fixed = dict(city=city, variant=variant, task=task, counts=counts, seed=42,
                 data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False,
                 full_dispatch_allowed=False, formal_hypothesis_result=False,
                 selected_unique_coverage=sum(counts.values()))
    require_fields(run, dict(**fixed, status='completed', experiment_id=folder.name))
    require_fields(terminal, dict(**fixed, status='passed',
        kind='stage2_pilot10_task_terminal_verification', corpus=str(folder),
        source_git_revision=run['git_revision'], source_experiment_id=folder.name,
        model_provenance=run['model_provenance']))
    verify_code(run, evidence)
    verify_code(terminal, evidence, TERMINAL_SOURCES)
    add_file(files, producer_path, terminal['source_run_sha256'])
    add_file(files, terminal_path)

    population_dir = ROOT/'artifacts/pilot10'/f'stage234_{city}_pilot10_population_seed42_attempt1'
    require_fields(run, dict(population_manifest=str(population_dir)))
    source = terminal['verified_artifact_sha256']
    population_path = population_dir/'run.json'
    add_file(files, population_path, source[str(population_path)])
    population = json.loads(population_path.read_bytes())
    require_fields(population, dict(status='completed', policy=POLICY, city=city, seed=42,
        fraction=.1, test_dispatch_allowed=False, train_validation_user_overlap=0))
    if set(run['splits']) != set(SPLITS) or set(terminal['splits']) != set(SPLITS):
        raise ValueError('Expected TRAIN and VAL only')
    for name, digest in run['output_sha256'].items():
        path = safe_child(folder, name)
        if not (path.relative_to(folder).parts[0] in (*SPLITS, 'tokenizer') or name == 'shared_vocabulary.json'):
            raise ValueError(f'Unexpected task artifact {name}')
        if source[str(path)] != digest:
            raise ValueError(f'Producer and certificate disagree: {path}')
        add_file(files, path, digest)

    totals = {}
    for split in SPLITS:
        info = run['splits'][split]
        certificate = terminal['splits'][split]
        require_fields(certificate, dict(rows=counts[split], selected_unique_coverage=True,
            all_text_and_tokens_rebuilt=True, all_answer_boundaries_verified=True,
            status_counts=info['status_counts'],token_lengths=info['token_lengths']))
        ids_path = population_dir/f'{split}_traj_ids.npy'
        add_file(files, ids_path, population['output_sha256'][ids_path.name])
        if source[str(ids_path)] != files[str(ids_path.relative_to(ROOT))]:
            raise ValueError('Certified population differs')
        expected_ids = np.load(ids_path,allow_pickle=False)
        if len(expected_ids)!=counts[split] or np.any(np.diff(expected_ids)<=0):
            raise ValueError('Canonical population ID order differs')
        actual_ids = []
        target = 0
        context = 0
        for shard in info['shards']:
            path = Path(shard['path'])
            if path.parent != folder/split or files.get(str(path.relative_to(ROOT))) != shard['sha256']:
                raise ValueError(f'Unexpected shard path or checksum: {path}')
            table = pq.read_table(path, columns=['traj_id','prefix_tokens','target_tokens'])
            if table.num_rows != shard['rows']:
                raise ValueError(f'Unexpected shard row count: {path}')
            actual_ids.extend(table['traj_id'].to_pylist())
            p = table['prefix_tokens'].to_numpy()
            t = table['target_tokens'].to_numpy()
            if np.any(p<1) or np.any(t<1) or np.any(p+t>run['context_capacity']):
                raise ValueError(f'Invalid certified token lengths: {path}')
            context += int((p+t).sum())
            target += int(t.sum())
        if not np.array_equal(actual_ids, expected_ids):
            raise ValueError(f'Canonical shard IDs differ for {folder.name}/{split}')
        totals[split] = dict(rows=len(actual_ids),supervised_tokens=target,context_tokens=context)
    return dict(experiment_id=folder.name,city=city,variant=variant,task=task,
        corpus=str(folder.relative_to(ROOT)),terminal=str(terminal_path.relative_to(ROOT)),
        corpus_git=run['git_revision'], terminal_git=terminal['git_revision'],split_totals=totals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'artifacts/portable_sft'):
        ap.error('Dedicated portable_sft output required')
    git = revision()
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True,exist_ok=False)
    record = dict(kind=KINDS,status='running',git_revision=git,host=socket.gethostname(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        started_utc=utc,seed=42,data_fraction=.1,train_validation_only=True,gpu_hours=0)
    dump_json(output/'run.json',record)
    try:
        files = {}
        evidence = Evidence()
        tasks = [inspect_task(files,evidence,*x) for x in itertools.product(CITIES,VARIANTS,sorted(TASKS))]
        dump_json(output/'transfer_manifest.json',dict(kind=KINDS,git_revision=git,tasks=tasks,files=files))
        record.update(status='completed',tasks=tasks,files=len(files),
            bytes=sum((ROOT/n).stat().st_size for n in files),
            manifest_sha256=sha256(output/'transfer_manifest.json'),
            limitation='Retains historical terminal evidence and freshly verifies actual token outputs, IDs and token budgets. No training or additional GPS data.')
    except BaseException as error:
        record.update(status='failed',error=repr(error))
        raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        dump_json(output/'run.json',record)


if __name__ == '__main__':
    main()
