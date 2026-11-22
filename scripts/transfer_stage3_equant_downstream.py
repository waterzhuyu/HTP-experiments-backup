#!/usr/bin/env python3
"""Release a fitted E-quant candidate's given-route corpus for backup Qwen training."""

import argparse
import json

from transfer_stage2_portable_val import RECEIVE, REMOTE_CHECKS, remote
from transfer_stage3_e4_features import MISSING, import_revision, stream


PLAN = REMOTE_CHECKS + r"""
city, method, candidate, distortion, fit, control, control_sha = sys.argv[1:]
candidate, distortion, fit, control = map(Path, (candidate, distortion, fit, control))
models = {}
files = {}
for folder in (candidate, distortion, fit):
    path = folder / 'run.json'
    models[folder] = json.loads(regular(path).read_bytes())
    files[str(path)] = digest(regular(path))
own, audit, native = (models[folder] for folder in (candidate, distortion, fit))
scope = dict(status='completed', city=city, variant='E3-a', seed=42, test_dispatch_allowed=False)
for record, contract in (
    (own, dict(kind='stage3_equant_pilot10_given_route_corpus', quantizer=method, task='given_route')),
    (native, dict(kind='stage3_equant_pilot10_training', quantizer=method, completed_epochs=100, optimizer_steps=2600)),
    (audit, dict(kind='stage3_equant_pilot10_rate_distortion', method=method, split='validation')),
):
    if any(record.get(name) != value for name, value in (scope | contract).items()):
        raise ValueError('Completed exact E-quant candidate inputs required')
if (not native['gpu_hours'] > 0 or audit['model_provenance'] != native
        or own['model_provenance'] != dict(method=method, producer=str(root / fit), run_sha256=files[str(fit / 'run.json')])
        or own['population_manifest'] != native['manifest']):
    raise ValueError('Candidate, native quality audit, and fit differ')
rq_path = control / 'run.json'
rq = json.loads(regular(rq_path).read_bytes())
if (digest(regular(rq_path)) != control_sha or rq['quantizer'] != 'rq'
        or any(rq.get(k) != v for k, v in scope.items())
        or own['counts'] != rq['counts']
        or any(own['splits'][s]['public_prefix_sha256'] != rq['splits'][s]['public_prefix_sha256']
               for s in ('train', 'validation'))):
    raise ValueError('An exact matched E-quant RQ control is required')
for name, sha in own['output_sha256'].items():
    path = candidate / name
    if path.parts[len(candidate.parts)] not in ('tokenizer', 'train', 'validation', 'shared_vocabulary.json'):
        raise ValueError('Unexpected file in scoped candidate corpus: ' + str(path))
    if digest(regular(path)) != sha:
        raise ValueError('Immutable candidate artifact differs: ' + str(path))
    files[str(path)] = sha
for split in ('train', 'validation'):
    ids = Path(own['population_manifest']) / (split + '_traj_ids.npy')
    files[str(ids.relative_to(root))] = own['source_sha256'][str(ids)]
    if digest(regular(ids.relative_to(root))) != files[str(ids.relative_to(root))]:
        raise ValueError('Canonical population IDs differ')
print(json.dumps(dict(candidate_sha256=files[str(candidate/'run.json')],
    git_revision=own['git_revision'], files=files)))
"""

VERIFY = r"""
from pathlib import Path
import sys
from types import SimpleNamespace

from htp_reproduction.common import dump_json, revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_equant_pilot10_generate import prepare_population
from htp_reproduction.stage3_equant_pilot10_sft import data_inputs

city, method, candidate, sha, control, control_sha, output = sys.argv[1:]
output = owned(output)
if output.exists():
    raise FileExistsError(output)
ev = Evidence()
a = SimpleNamespace(corpus=owned(candidate), corpus_sha256=sha, control_corpus=owned(control),
                    control_corpus_sha256=control_sha, mode='preflight')
record = dict(corpus=str(a.corpus), corpus_sha256=sha, control_corpus=str(a.control_corpus),
              control_corpus_sha256=control_sha)
data_inputs(a, record, ev)
candidate, rq, cap, population, tokenizer = prepare_population(record, ev)
train, validation, steps = {'chengdu': (51653, 2605, 1616), 'porto': (51377, 2422, 1606)}[city]
if (candidate['quantizer'] != method or rq['quantizer'] != 'rq' or cap != 256 or
        record['city'] != city or record['budget']['samples'] != train or
        record['budget']['total_updates'] != steps or
        sum(len(batch) for batch in population.batches()) != validation):
    raise ValueError('3090s E-quant full TRAIN or VAL preflight differs')
ev.recheck()
dump_json(output, dict(kind='stage3_equant_candidate_backup_readiness', status='passed', seed=42, city=city,
    quantizer=method, candidate_sha256=sha, control_corpus_sha256=control_sha,
    training_rows=train, validation_rows=validation, optimizer_steps_planned=steps,
    cap=cap, model_calls=0, test_dispatch_allowed=False, gpu_hours=0, git_revision=revision(),
    source_sha256=ev.hashes))
"""


def transfer(city, method, candidate, distortion, fit, control, control_sha, receipt):
    plan = json.loads(remote('4090s', ['python3', '-c', PLAN, city, method, candidate, distortion, fit, control,
                                       control_sha], text=True, capture_output=True).stdout)
    import_revision(plan['git_revision'])
    missing = json.loads(remote('3090s', ['python3', '-c', MISSING, json.dumps(plan['files'])],
                                text=True, capture_output=True).stdout)
    if missing:
        stream(['tar', '--verbatim-files-from', '--no-recursion', '-cf', '-', '--', *missing],
               ['python3', '-c', RECEIVE, json.dumps(dict(files=missing))])
    cmd = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
           'TOKENIZERS_PARALLELISM=false', 'nice', '-n', '10', 'ionice', '-c', '3', 'uv', 'run', '--frozen',
           'python', '-c', VERIFY, city, method, candidate, plan['candidate_sha256'], control, control_sha, receipt]
    remote('3090s', cmd)
    print(json.dumps(dict(receipt=receipt, candidate_sha256=plan['candidate_sha256'], files_transferred=len(missing))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('city', choices=('chengdu', 'porto'))
    parser.add_argument('method', choices=('vq512', 'fsq512'))
    for name in ('candidate', 'distortion', 'fit', 'control', 'control_sha', 'receipt'):
        parser.add_argument(name)
    a = parser.parse_args()
    transfer(a.city, a.method, a.candidate, a.distortion, a.fit, a.control, a.control_sha, a.receipt)


if __name__ == '__main__':
    main()
