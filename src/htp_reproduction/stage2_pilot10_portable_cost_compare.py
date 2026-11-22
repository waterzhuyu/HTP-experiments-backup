"""Compare physical TRAIN visits and measured given-route VAL costs for two layouts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_inference_core import BATCH_SIZE
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_inference import SOURCES as INFERENCE_SOURCES
from .stage2_pilot10_prediction_source import audit_batch_journal
from .stage2_pilot10_task_corpus import verify_code
from .stage3_e5_pilot10_training import code_paths
from .verify_stage2_pilot10_portable_sft import SOURCES as TERMINAL_SOURCES


FIELDS = ['traj_id', 'prefix_tokens', 'generated_tokens', 'stopped_on_eos',
          'hit_generation_cap', 'given_route']
COSTS = ('train_answer_tokens_per_epoch', 'generated_tokens', 'prefix_tokens',
         'prefill_padded_slots', 'incremental_decode_slots_upper_bound', 'inference_seconds')


def require(record, expected):
    if any(type(record.get(k)) is not type(v) or record[k] != v for k,v in expected.items()):
        raise ValueError('Unexpected scope or pairing: ' + str(expected))


def arm(path, digest, evidence):
    path = owned(path)
    manifest = path/'run.json'
    evidence.check(manifest, digest)
    r = evidence.record(manifest)
    require(r, dict(kind='stage2_pilot10_portable_inference', status='completed', seed=42,
                    split='validation', task='given_route', batch_size=BATCH_SIZE, data_fraction=.1,
                    selected_unique_coverage=True, population_policy=POLICY, test_dispatch_allowed=False))
    verify_code(r, evidence, INFERENCE_SOURCES)
    terminal = owned(r['verification'])
    evidence.check(terminal, r['terminal_verification_sha256'])
    cert = evidence.record(terminal)
    require(cert, dict(kind='stage2_pilot10_portable_sft_terminal', status='passed', seed=42, task=r['task'],
                       city=r['city'], variant=r['variant'], source_run_sha256=r['source_sft_run_sha256'],
                       test_dispatch_allowed=False))
    verify_code(cert, evidence, TERMINAL_SOURCES)
    train = cert['training_audit']
    require(train, dict(all_step_and_epoch_traj_id_orders_verified=True, final_adapter_equals_epoch2=True,
                        optimizer_layout_verified=True))
    journal = path/'batches.jsonl'
    evidence.check(journal, r['output_sha256'][journal.name])
    rows, inventory = [], {'batches.jsonl'}
    for i, item in enumerate(r['shards']):
        name = f'predictions/chunk_{i:06d}.parquet'
        target = path/name
        require(item, dict(path=str(target), sha256=r['output_sha256'][name]))
        evidence.check(target, item['sha256'])
        table = pq.read_table(target, columns=FIELDS)
        if table.num_rows != item['rows']:
            raise ValueError('Prediction shard does not match its terminal row count')
        rows.extend(table.to_pylist())
        inventory.add(name)
    ids = np.asarray([row['traj_id'] for row in rows], dtype=np.int64)
    if (len(ids) != r['requested_unique_samples'] or len(ids) != r['completed_samples']
            or np.any(np.diff(ids) <= 0) or inventory != set(r['output_sha256'])):
        raise ValueError('All fixed VAL requests are required in canonical order')
    audit = audit_batch_journal(journal, r, rows)
    audit['limitation'] = 'Only saved counts, stop flags, IDs and physical batch journals were checked.'
    prefill = decode = 0
    per_batch = []
    for i in range(0, len(rows), BATCH_SIZE):
        chunk = rows[i:i+BATCH_SIZE]
        width = max(x['prefix_tokens'] for x in chunk)
        longest = max(x['generated_tokens'] for x in chunk)
        prefill += len(chunk)*width
        # The first new token is predicted by the prefill output itself.
        decode += len(chunk)*(longest-1)
        per_batch.append([len(chunk), width, longest])
    costs = dict(train_visits=train['canonical_train_visits'], train_updates=train['verified_updates'],
                 train_answer_tokens_per_epoch=train['supervised_tokens_per_epoch'],
                 train_canonical_ids_sha256=train['canonical_traj_ids_sha256'],
                 generated_tokens=r['generated_tokens'], prefix_tokens=sum(x['prefix_tokens'] for x in rows),
                 prefill_padded_slots=prefill, incremental_decode_slots_upper_bound=decode,
                 inference_seconds=r['inference_seconds'], eos=r['eos_stopped_samples'],
                 capped=r['generation_cap_samples'], peak_allocated_mib=r['peak_allocated_mib'],
                 inference_run_sha256=digest, terminal_sha256=r['terminal_verification_sha256'],
                 physical_gpu=r['gpu'], batch_sequence_widths=per_batch, journal_audit=audit)
    reference = [(x['traj_id'], x['given_route']) for x in rows]
    return r, costs, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('baseline','candidate'):
        p.add_argument('--' + field, type=Path, required=True)
        p.add_argument('--' + field + '-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = owned(args.output)
    git = revision()
    started = datetime.now(timezone.utc)
    evidence = Evidence()
    a, baseline, ar = arm(args.baseline, args.baseline_sha256, evidence)
    b, candidate, br = arm(args.candidate, args.candidate_sha256, evidence)
    matched = ('city','task','batch_size','seed','generation_config','transfer_manifest_sha256','sdpa_backend')
    require(b, {k:a[k] for k in matched})
    if a['variant'] != 'E3-a' or b['variant'] not in ('E3-b','E3-c') or ar != br:
        raise ValueError('Identical given-route requests and a baseline/changed layout are required')
    evidence.recheck()
    counts = ('train_visits','train_updates','train_canonical_ids_sha256')
    same_train = all(baseline[k] == candidate[k] for k in counts)
    result = dict(kind='stage2_pilot10_portable_cost_comparison', status='completed', git_revision=git,
                  city=a['city'], task=a['task'], seed=42, data_fraction=.1, test_dispatch_allowed=False,
                  quality_labels_read=False, formal_hypothesis_result=False, same_physical_training_population_and_updates=same_train,
                  same_supervised_token_budget=baseline['train_answer_tokens_per_epoch'] == candidate['train_answer_tokens_per_epoch'],
                  same_cap=a['max_new_tokens'] == b['max_new_tokens'], max_new_tokens=a['max_new_tokens'],
                  requested=len(ar), arms={a['variant']:baseline,b['variant']:candidate},
                  candidate_over_baseline={k:candidate[k]/baseline[k] for k in COSTS},
                  convention='Padding slots reconstructed from saved batch maxima. Incremental slots are a cache-work proxy, not measured FLOPs. '
                             'Times are recorded generation calls and may reflect different physical devices or concurrent load. '
                             'Training token denominators are from each independently verified optimizer journal.',
                  started_utc=started.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256=evidence.hashes, source_code_sha256={k:sha256(ROOT/k) for k in code_paths(__file__)},
                  command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    out.touch(exist_ok=False)
    dump_json(out,result)
    print(json.dumps(dict(city=result['city'], requested=len(ar), arms=list(result['arms']),
                          candidate_over_baseline=result['candidate_over_baseline'], sha256=sha256(out))), flush=True)


if __name__ == '__main__':
    main()
