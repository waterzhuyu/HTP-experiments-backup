"""Run frozen Porto POI models on public VAL prompts and score saved outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, set_seed

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage2_generation_decode import EmittedDecoder
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import (
    BATCH_SIZE, DESTINATION_SCHEMA, GENERATION_SCHEMA, destination_batch, generate_batch, generation_config,
    write_prediction_shard,
)
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_pilot10_prediction_source import validate_destination_row, validate_raw_row
from .stage2_pilot10_task_corpus import pin
from .stage2_sft_source import load_adapter_exact
from .stage2_task_corpus import original_route
from .stage3_e2_pilot10_route_eval import prompt_batch
from .stage3_e2_pilot10_route_sft import bind_base
from .stage3_e_poi_pilot10_pairs import ARMS, KIND as CORPUS_KIND, TASKS
from .stage3_e_poi_pilot10_sft import utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_next_road import next_road_accuracy
from .verify_stage3_e2_pilot10_route_sft import restore_model
from .verify_stage3_e_poi_pilot10_pairs import KIND as PAIR_PROOF
from .verify_stage3_e_poi_pilot10_sft import KIND as TERMINAL_KIND, adapter_assets, trained_run


KIND = 'stage3_porto_e_poi_pilot10_eval'
HORIZON = 768
KEYS = ('traj_id', 'prefix_tokens', 'match_status')


def corpus_context(a, e):
    e.check(a.corpus / 'run.json', a.corpus_sha256)
    c = e.record(a.corpus / 'run.json')
    e.check(a.verification, a.verification_sha256)
    v = e.record(a.verification)
    if (c.get('kind') != CORPUS_KIND or c.get('status') != 'completed' or c.get('city') != 'porto'
            or c.get('variant') != 'E3-c' or c.get('seed') != 42 or c.get('test_dispatch_allowed') is not False
            or v.get('kind') != PAIR_PROOF or v.get('status') != 'passed' or v.get('checked_corpus') != str(a.corpus)
            or v.get('checked_run_sha256') != a.corpus_sha256):
        raise ValueError('Exact independently replayed Porto paired corpus required')
    verify_code(v, e, paths=code_paths(ROOT / 'src/htp_reproduction/verify_stage3_e_poi_pilot10_pairs.py'))
    ids_file = owned(Path(c['population'])) / 'validation_traj_ids.npy'
    e.check(ids_file, c['source_sha256'][str(ids_file)])
    val = np.load(ids_file, allow_pickle=False)
    for name, digest in c['output_sha256'].items():
        if name.startswith('tokenizer/'):
            e.check(a.corpus / name, digest)
    tok = AutoTokenizer.from_pretrained(a.corpus / 'tokenizer', local_files_only=True, trust_remote_code=False)
    if len(tok) != c['vocab_size'] or tok.eos_token_id != 151645 or tok.eos_token_id != tok.pad_token_id:
        raise ValueError('Fixed shared Porto tokenizer required')
    return c, v, val, tok


def public_requests(a, c, v, canonical, e):
    supported = c['results'][a.task]['validation']
    records = supported['arms'][a.arm]
    output = []
    for partition in ('shards', 'unsupported_shards'):
        for f in records[partition]:
            path = Path(f['path']).resolve()
            name = str(path.relative_to(a.corpus))
            if f['sha256'] != c['output_sha256'][name] or f['sha256'] != v['source_sha256'][str(path)]:
                raise ValueError('Unverified validation shard')
            e.check(path, f['sha256'])
            cols = [*KEYS, 'input_ids']
            if a.task == 'given_route':
                cols.append('prompt')
            table = pq.read_table(path, columns=cols)
            if table.num_rows != f['rows']:
                raise ValueError('Unexpected public validation row count')
            for row in table.to_pylist():
                prefix = row['input_ids'][:row['prefix_tokens']]
                if not prefix or (partition == 'unsupported_shards' and len(prefix) != len(row['input_ids'])):
                    raise ValueError('Missing actual input prefix')
                record = {k: row[k] for k in KEYS}
                record.update(prefix=prefix, has_label=(partition == 'shards'))
                if a.task == 'given_route':
                    record['given_route'] = original_route(row['prompt'], c['num_roads'])
                output.append(record)
    output.sort(key=lambda row: row['traj_id'])
    if ([r['traj_id'] for r in output] != canonical.tolist()
            or sum(r['has_label'] for r in output) != supported['summary']['eligible']):
        raise ValueError('POI public validation must retain every canonical ID')
    return output


def packed_batch(batch, eos, device):
    inp, mask = prompt_batch([(row['traj_id'], 0, 0, row['prefix']) for row in batch], eos, device)
    return dict(input_ids=inp, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).masked_fill(mask==0, 0),
                traj_ids=[r['traj_id'] for r in batch])


def restored(a, e, tok):
    trained = trained_run(a.sft_run, a.sft_sha256, e)
    e.check(a.terminal, a.terminal_sha256)
    terminal = e.record(a.terminal)
    expected = dict(kind=TERMINAL_KIND, status='passed', source_run_sha256=a.sft_sha256, sft_run=str(a.sft_run),
                    corpus=str(a.corpus), corpus_sha256=a.corpus_sha256, task=a.task, arm=a.arm, seed=42,
                    test_dispatch_allowed=False)
    if (any(terminal.get(k) != value for k, value in expected.items())
            or terminal.get('training_audit', {}).get('final_adapter_equals_epoch2') is not True
            or not terminal.get('synthetic_cache_probe', {}).get('finite_logits')):
        raise ValueError('Exact passed full E-POI adapter terminal required')
    verify_code(terminal, e, paths=code_paths(ROOT/'src/htp_reproduction/verify_stage3_e_poi_pilot10_sft.py'))
    if bind_base(e) != trained['base_model_files_sha256']:
        raise ValueError('Porto base files differ from certified model')
    weights, exported, vocab = adapter_assets(a.sft_run, trained, e)
    if (exported.backend_tokenizer.to_str() != tok.backend_tokenizer.to_str()
            or terminal['artifact_sha256'][str(a.sft_run/'adapter'/'adapter_model.safetensors')]
            != e.hashes[str(a.sft_run/'adapter'/'adapter_model.safetensors')]):
        raise ValueError('Full inference tokenizer or adapter differs from the exact Porto proof')
    return load_adapter_exact(restore_model(trained, vocab), weights), trained


def infer(a, c, rows, tok, r, e):
    generative = a.task == 'given_route'
    schema = GENERATION_SCHEMA if generative else DESTINATION_SCHEMA
    road_ids = tok.convert_tokens_to_ids([f'<road_{i}>' for i in range(c['num_roads'])])
    if len(set(road_ids)) != c['num_roads']:
        raise ValueError('All original Porto road symbol IDs required')
    folder = a.output / 'predictions'
    folder.mkdir()
    r.update(shards=[], sft_sha256=a.sft_sha256, terminal_sha256=a.terminal_sha256)
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        model, trained = restored(a, e, tok)
        r['training_pairing'] = {k: trained[k] for k in ('eligible_train_ids_sha256',
            'complete_epoch_samplers', 'per_epoch_context_tokens', 'per_epoch_target_tokens', 'optimizer_steps')}
        idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        r['_gpu_clock'] = time.monotonic()
        model = model.to(device)
        cfg = generation_config(model, tok, HORIZON) if generative else None
        if cfg is not None:
            r.update(generation_config=cfg.to_dict(), max_new_tokens=HORIZON)
        dump_json(a.output/'run.json', r)
        pending = []
        for i in range(0, len(rows), BATCH_SIZE):
            examples = rows[i:i+BATCH_SIZE]
            batch = packed_batch(examples, tok.pad_token_id, device)
            set_seed(42+i//BATCH_SIZE)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                raw = generate_batch(model, batch, cfg) if generative else destination_batch(model, batch, road_ids)
            for j, example in enumerate(examples):
                out = {k: example[k] for k in KEYS}
                if generative:
                    out.update(raw[j], given_route=example['given_route'])
                    tokens = out['generated_token_ids']
                    out['answer_text'] = tok.decode(tokens[:-1] if out['stopped_on_eos'] else tokens,
                        skip_special_tokens=False, clean_up_tokenization_spaces=False)
                else:
                    out.update({k: v[j] for k,v in raw.items()})
                pending.append(out)
            r['completed_samples'] = i + len(examples)
            if len(pending) == 1024 or r['completed_samples'] == len(rows):
                name = f'chunk_{len(r["shards"]):06d}.parquet'
                path = folder / name
                write_prediction_shard(path, pending, schema)
                r['shards'].append(dict(path=str(path), rows=len(pending), sha256=sha256(path)))
                pending = []
            if i % 256 == 0:
                dump_json(a.output/'run.json', r)


def authenticated_outcomes(a, c, e, requests, tok):
    e.check(a.predictions/'run.json', a.predictions_sha256)
    r = e.record(a.predictions/'run.json')
    expected = dict(kind=KIND, operation='infer', status='completed', city='porto', task=a.task, arm=a.arm,
                    corpus_sha256=a.corpus_sha256, verification_sha256=a.verification_sha256, seed=42,
                    validation_layout_sha256=layout_digest(requests), split='validation', test_dispatch_allowed=False, completed_samples=len(requests))
    if any(r.get(k) != v for k,v in expected.items()):
        raise ValueError('Exact independently bound completed Porto prediction arm required')
    verify_code(r, e, paths=code_paths(__file__))
    generative = a.task == 'given_route'
    schema = GENERATION_SCHEMA if generative else DESTINATION_SCHEMA
    rows = []
    if generative and r['max_new_tokens'] != HORIZON:
        raise ValueError('Shared evaluation cap differs')
    for i, f in enumerate(r['shards']):
        path = a.predictions / 'predictions' / f'chunk_{i:06d}.parquet'
        if f['path'] != str(path):
            raise ValueError('Different Porto prediction shard path')
        e.check(path, f['sha256'])
        t = pq.read_table(path)
        if t.num_rows != f['rows'] or not t.schema.equals(schema, check_metadata=False):
            raise ValueError('Unexpected Porto prediction schema')
        rows.extend(t.to_pylist())
    for row, original in zip(rows, requests, strict=True):
        if any(row[k] != original[k] for k in KEYS):
            raise ValueError('Prediction and public Porto validation ID/prefix drift')
        if generative:
            if row['given_route'] != original['given_route']:
                raise ValueError('Model must use only the public given route')
            validate_raw_row(row, tok, r)
        else:
            validate_destination_row(row, c['num_roads'])
    return rows, r


def next_scores(c, requests, outcomes, canonical, e):
    argv = c['command']
    proof = owned(Path(argv[argv.index('--next-road-terminal')+1]))
    e.check(proof, c['source_sha256'][str(proof)])
    u = e.record(proof)
    label_path, = [Path(p) for p in u['source_sha256']
                   if 'stage4_porto_pilot10_next_road_' in p and p.endswith('/validation_labels.npz')]
    e.check(label_path, u['source_sha256'][str(label_path)])
    with np.load(label_path, allow_pickle=False) as labels:
        exact = {key: labels[key] for key in ('traj_ids','road_ids','selected_input_sha256')}
    if (not np.array_equal(exact['traj_ids'], canonical)
            or list(exact['road_ids'] >= 0) != [r['has_label'] for r in requests]):
        raise ValueError('Reference eligibility differs from replayed Porto public labels')
    return next_road_accuracy(exact, canonical, exact['selected_input_sha256'],
                              [r['top_road_ids'] for r in outcomes], c['num_roads'],
                              np.asarray([r['match_status'] != 'matched' for r in requests]))


def generation_scores(a, c, outcomes, canonical, e):
    argv = c['command']
    old = owned(Path(argv[argv.index('--given-route')+1])) / 'run.json'
    e.check(old, c['source_sha256'][str(old)])
    given = e.record(old)
    pop = owned(Path(c['population']))
    model, source, proof = load_terminal_pilot10(Path(given['tokenizer_run']), city='porto',
                                                variant='E3-c', manifest_path=pop)
    if (proof != given['model_provenance'] or source['normalization_fit_scope'] != 'selected TRAIN only'
            or not np.array_equal(source['ids']['validation'], canonical)):
        raise ValueError('Frozen Porto E3-c tokenizer or VAL changed')
    pin(e, source['evidence'].hashes)
    path = source['data']/'rn/edge_info.csv'
    e.check(path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(path)
    decoder = EmittedDecoder(model, roads, source['cfg']['mbr'], source['prepared']['normalization'],
                             variant='E3-c', city='porto')
    # The emitted decoder receives only predicted tokens and public route; true GPS stays here.
    emitted_gps = [decode_row(row, decoder) for row in outcomes]
    refs = reference_rows(source, 'validation')
    return score_generated_population(refs, emitted_gps, roads, 'porto')


def layout_digest(rows):
    snapshot = [[r['traj_id'], r['prefix_tokens'], r['match_status'], r['has_label']] for r in rows]
    return hashlib.sha256(json.dumps(snapshot, separators=(',', ':')).encode()).hexdigest()


def execute(a, r, e):
    c, v, canonical, tok = corpus_context(a, e)
    rows = public_requests(a, c, v, canonical, e)
    r.update(requested=len(rows), labeled=sum(q['has_label'] for q in rows),
             prefix_tokens=sum(q['prefix_tokens'] for q in rows),
             verification_sha256=a.verification_sha256, validation_layout_sha256=layout_digest(rows))
    if a.operation == 'infer':
        infer(a, c, rows, tok, r, e)
    elif a.operation == 'score':
        outcomes, proof = authenticated_outcomes(a, c, e, rows, tok)
        metrics = (next_scores(c, rows, outcomes, canonical, e) if a.task == 'next_road'
                   else generation_scores(a, c, outcomes, canonical, e))
        dump_json(a.output/'metrics.json', metrics)
        r.update(metrics=metrics, metrics_sha256=sha256(a.output/'metrics.json'),
                 predictions_sha256=a.predictions_sha256, source_sft_sha256=proof['sft_sha256'],
                 training_pairing=proof['training_pairing'])
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation', choices=('preflight','infer','score'), required=True)
    for k in ('corpus','verification','output','sft-run','terminal','predictions'):
        p.add_argument('--'+k, type=Path, required=k in ('corpus','verification','output'))
    for k in ('corpus-sha256','verification-sha256','sft-sha256','terminal-sha256','predictions-sha256'):
        p.add_argument('--'+k, required=k in ('corpus-sha256','verification-sha256'))
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    gpu = a.operation == 'infer'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != (str(a.gpu) if gpu else ''):
        p.error('Explicit CUDA visibility required')
    if gpu and (a.gpu is None or not all((a.sft_run,a.sft_sha256,a.terminal,a.terminal_sha256))):
        p.error('Inference requires its exact fully certified weights')
    if a.operation == 'score' and not (a.predictions and a.predictions_sha256):
        p.error('End-to-end scoring requires completely saved predictions')
    for k in ('corpus','verification','output','sft_run','terminal','predictions'):
        if getattr(a,k) is not None:
            setattr(a,k,owned(getattr(a,k)))
    torch.set_num_threads(2 if gpu else 1)
    git = revision()
    hashes = {f:sha256(ROOT/f) for f in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    r = dict(kind=KIND,status='running',operation=a.operation,city='porto',task=a.task,arm=a.arm,variant='E3-c',
             seed=42,split='validation',test_dispatch_allowed=False,git_revision=git,started_utc=utcnow(),
             corpus_sha256=a.corpus_sha256,source_code_sha256=hashes,
             decoding='Native given-route decoder or stable next-road ranking over all original Porto roads.',
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    e = Evidence()
    try:
        execute(a,r,e)
        if any(sha256(ROOT/f)!=h for f,h in hashes.items()):
            raise ValueError('Porto evaluation code changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock=r.pop('_gpu_clock',None)
        r.update(finished_utc=utcnow(),gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
