"""Build matched given-route Qwen corpora for RQ, VQ512 and FSQ512."""

import argparse
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, SPLITS, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import BASE_MODEL, certified_train_inputs
from .stage2_pilot10_task_corpus import pin, write_split
from .stage2_segments import point_block_ids, road_blocks
from .stage2_task_corpus import SCHEMA, original_route
from .stage2_text import length_bits
from .stage3_e5_pilot10_training import code_paths
from .stage3_equant_emitted import build_quantizer_control_tokenizer, code_answer, single_code_support
from .stage3_equant_pilot10_eval import load_arm
from .stage3_equant_pilot10_train import METHODS, VARIANTS


KIND = 'stage3_equant_pilot10_given_route_corpus'


@torch.inference_mode()
def encode_native(item, model, cfg, variant):
    record = item['record']
    n = len(record['gps_seq'])
    geo = cfg['mbr']
    lower = torch.tensor([geo['min_lon'], geo['min_lat']], dtype=torch.float32)
    span = torch.tensor([geo['max_lon'], geo['max_lat']], dtype=torch.float32) - lower
    points = torch.tensor(np.asarray(record['gps_seq']), dtype=torch.float32)
    if (points.shape != (n, 2) or n == 0 or not torch.isfinite(points).all()
            or not torch.isfinite(span).all() or torch.any(span <= 0)):
        raise ValueError('Valid native observations and inherited MBR required')
    x = ((points - lower) / span)[None]
    sizes = torch.tensor([n], dtype=torch.long)
    if variant == 'E3-a':
        encoded, counts, _, mask = model.encoder(x, sizes)
        quant, codes, _, _ = model.rq_quant(model.rq_pre_quant_linear(encoded[mask]))
        if counts.tolist() != [(n + 7) // 8] or len(codes) != counts.item():
            raise ValueError('Original stride support changed')
        options = dict(length_bits=length_bits(n))
    else:
        blocks = road_blocks(record['path'], item['occurrence'], record['time_seq'], variant=variant)
        block_ids = torch.from_numpy(point_block_ids(blocks, n))[None]
        output = model.encode(x, sizes, block_ids)
        quant, codes = output['quant'], output['codes']
        if len(codes) != sum(block.count > 0 for block in blocks):
            raise ValueError('Original road-block support changed')
        options = dict(blocks=blocks)
    if not torch.isfinite(quant).all():
        raise ValueError('Nonfinite frozen quantizer output')
    answer = code_answer(codes.numpy(), variant=variant, num_roads=cfg['num_roads'], **options)
    return answer, codes.numpy()


def tasks(corpus, split, variant, model, native):
    paths = corpus.record['splits'][split]['shards']
    offset = 0
    for shard in paths:
        path = owned(shard['path'])
        corpus.evidence.check(path, shard['sha256'])
        table = pq.read_table(path)
        if table.schema != SCHEMA or table.num_rows != shard['rows']:
            raise ValueError('Original certified task corpus shard changed')
        rows = []
        for row in table.to_pylist():
            trip = row['traj_id']
            if row['match_status'] != 'full_native' or '<q_' in row['prompt']:
                raise ValueError('Unexpected public input in the original given-route task')
            answer = row['answer']
            if model is not None:
                item = native[offset]
                cfg = native.source['cfg']
                record = item['record']
                route = np.asarray(record['path']).tolist()
                if int(record['traj_id']) != trip or original_route(row['prompt'], cfg['num_roads']) != route:
                    raise ValueError('Candidate native support differs from the public condition')
                answer, codes = encode_native(item, model, cfg, variant)
                support = single_code_support(dict(traj_id=trip, answer_text=answer, given_route=route,
                    stopped_on_eos=True, hit_generation_cap=False), variant=variant,
                    num_roads=cfg['num_roads'], cadence_seconds=10 if corpus.record['city'] == 'chengdu' else 15)
                if not np.array_equal(support['codes'], codes):
                    raise ValueError('Serialized one-column codes differ from the frozen encoder')
            rows.append(dict(traj_id=trip, prompt=row['prompt'], answer=answer, match_status='full_native'))
            offset += 1
        yield rows


def audit_public(corpus, split, state, quantizer, evidence):
    """Compare only public tokens and the immutable split; keep targets out of this check."""
    digest = hashlib.sha256()
    old = corpus.record['splits'][split]['shards']
    for source, artifact in zip(old, state['shards'], strict=True):
        a = pq.read_table(source['path'], columns=['traj_id', 'prefix_tokens', 'input_ids', 'target_tokens'])
        evidence.check(artifact['path'], artifact['sha256'])
        b = pq.read_table(artifact['path'], columns=a.column_names)
        for x, y in zip(a.to_pylist(), b.to_pylist(), strict=True):
            n = x['prefix_tokens']
            if (x['traj_id'] != y['traj_id'] or n != y['prefix_tokens']
                    or x['input_ids'][:n] != y['input_ids'][:n]):
                raise ValueError('Original public prompt or split changed')
            if quantizer == 'rq' and x != y:
                raise ValueError('Shared extended vocabulary changed the RQ control token IDs')
            digest.update(np.asarray([x['traj_id'], n, *x['input_ids'][:n]], dtype='<u8').tobytes())
    return digest.hexdigest()


def execute(a, r):
    inputs = {}
    opts = SimpleNamespace(city=a.city, variant=a.variant, task='given_route',
                           snapshot=a.snapshot, snapshot_sha256=a.snapshot_sha256)
    corpus, _, old_tokenizer, _ = certified_train_inputs(opts, inputs)
    evidence = corpus.evidence
    src = dict(ids=corpus.source['ids'], counts=corpus.record['counts'])
    tokenizer, vocabulary = build_quantizer_control_tokenizer(BASE_MODEL, corpus.record['num_roads'])
    if len(old_tokenizer) + 512 != len(tokenizer) or old_tokenizer.eos_token_id != tokenizer.eos_token_id:
        raise ValueError('Pair vocabulary changed existing size or EOS')
    tokenizer.save_pretrained(a.output/'tokenizer')
    dump_json(a.output/'shared_vocabulary.json', vocabulary)
    a.manifest = owned(inputs['population_manifest'])
    a.tokenizer = owned(inputs['tokenizer_run'])
    model = None
    train = None
    proof = inputs['model_provenance']
    if a.quantizer != 'rq':
        train = PilotNativeDataset(a.city, a.manifest, 'train')
        model, method, _ = load_arm(a, train.source, src['ids']['validation'])
        if method != a.quantizer:
            raise ValueError('Completed quantizer run differs from the requested arm')
        pin(evidence, train.source['evidence'].hashes)
        proof = dict(method=method, producer=str(a.equant_run), run_sha256=a.equant_sha256)
    r.update(original_task_run_sha256=inputs['source_task_run_sha256'], counts=src['counts'],
             num_roads=corpus.record['num_roads'], context_capacity=corpus.record['context_capacity'],
             model_provenance=proof, population_manifest=str(a.manifest),
             base_model=str(BASE_MODEL), vocabulary_size=len(tokenizer), task='given_route', splits={})
    for split in SPLITS:
        native = train if split == 'train' else (
            PilotNativeDataset(a.city, a.manifest, split) if model is not None else None)

        def progress(state):
            r['splits'][split] = state
            dump_json(a.output/'run.json', r)

        state = write_split(tasks(corpus, split, a.variant, model, native), source=src, split=split,
                           task='given_route', tokenizer=tokenizer, capacity=r['context_capacity'],
                           folder=a.output/split, progress=progress)
        if native is not None:
            pin(evidence, native.source['evidence'].hashes)
        state['public_prefix_sha256'] = audit_public(corpus, split, state, a.quantizer, evidence)
        print(json.dumps(dict(split=split, samples=state['samples'], tokens=state['token_lengths'],
                              public_prefix_sha256=state['public_prefix_sha256'])), flush=True)
    evidence.recheck()
    r.update(source_sha256=evidence.hashes,
             output_sha256={str(p.relative_to(a.output)): sha256(p) for p in a.output.rglob('*')
                            if p.is_file() and p != a.output/'run.json'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    p.add_argument('--variant', required=True, choices=VARIANTS)
    p.add_argument('--quantizer', required=True, choices=('rq', *METHODS))
    for name in ('snapshot', 'output', 'equant-run'):
        p.add_argument('--' + name, required=name != 'equant-run', type=owned)
    p.add_argument('--snapshot-sha256', required=True)
    p.add_argument('--equant-sha256')
    a = p.parse_args()
    candidate = a.quantizer != 'rq'
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or candidate != bool(a.equant_run)
            or candidate != bool(a.equant_sha256)):
        p.error('CPU only; VQ and FSQ require their own completed training run and SHA')
    torch.set_num_threads(1)
    code = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    a.output.mkdir(parents=True, exist_ok=False)
    r = dict(kind=KIND, status='running', city=a.city, variant=a.variant, quantizer=a.quantizer,
             seed=42, data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False,
             gpu_hours=0, source_code_sha256=code, git_revision=revision(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output/'run.json', r)
    try:
        execute(a, r)
        if any(sha256(ROOT / path) != digest for path, digest in code.items()):
            raise ValueError('Quantizer corpus source changed')
        r['status'] = 'completed'
    except BaseException as error:
        r.update(status='failed', error=repr(error))
        raise
    finally:
        dump_json(a.output/'run.json', r)


if __name__ == '__main__':
    main()
