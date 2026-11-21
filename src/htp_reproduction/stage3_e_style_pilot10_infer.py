"""Generate both E-style arms on certified blind VAL prompts with per-row random streams."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import socket
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage2_inference_core import (BATCH_SIZE, GENERATION_POLICY, GENERATION_SCHEMA, emitted_tokens,
                                   generation_config, write_prediction_shard)
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_eval import prompt_batch
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e_style_pilot10_pairs as pairs
from . import stage3_e_style_pilot10_sft as sft
from .stage3_e5_pilot10_training import code_paths
from .verify_stage3_e2_pilot10_route_sft import restore_model
from .verify_stage3_e_poi_pilot10_sft import adapter_assets
from . import verify_stage3_e_style_pilot10_pairs as pair_check
from . import verify_stage3_e_style_pilot10_sft as terminal_check

KIND = 'stage3_e_style_pilot10_inference'
HORIZON = 768
SAMPLING = {k: GENERATION_POLICY[k] for k in ('temperature', 'top_k', 'top_p')}
SCHEMA = GENERATION_SCHEMA.append(pa.field('replicate', pa.int8())).append(
    pa.field('assigned_code', pa.int8())).append(pa.field('generation_seed', pa.int64()))


def categorical_choice(logits, u, *, temperature, top_k, top_p):
    """Sample the temperature/top-k distribution after nucleus truncation."""
    values, tokens = torch.topk(logits.float(), k=min(top_k, logits.shape[1]), dim=-1, sorted=True)
    torch._assert_async(torch.isfinite(values[:, 0]).all(), 'Nonfinite maximum style generation logit')
    prob = torch.softmax(values / temperature, dim=-1)
    cdf = prob.cumsum(dim=-1)
    keep = cdf - prob < top_p
    mass = (prob * keep).sum(dim=-1)
    index = (cdf <= (u * mass)[:, None]).sum(dim=-1).minimum(keep.sum(dim=-1)-1)
    return tokens.gather(1, index[:, None])


class PerRequestSampler(LogitsProcessor):
    """Force one token sampled from the exact per-request CPU RNG stream each step."""

    def __init__(self, seeds, capacity, prompt_width, device):
        self.uniforms = torch.stack([
            torch.rand(capacity, generator=torch.Generator(device='cpu').manual_seed(seed))
            for seed in seeds
        ]).to(device)
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_width
        tokens = categorical_choice(scores, self.uniforms[:, step], **SAMPLING)
        return torch.full_like(scores, -torch.inf).scatter_(1, tokens, 0.)


def corpus_context(a, e):
    c = pairs.checked_record(a.corpus/'run.json', a.corpus_sha256, e)
    pairs.require(c, dict(kind=pairs.KIND, status='completed', task='given_route', data_fraction=.1,
                          seed=pairs.SEED, test_dispatch_allowed=False))
    receipt = pairs.checked_record(a.verification, a.verification_sha256, e)
    pairs.require(receipt, dict(kind=pair_check.KIND, status='passed', checked_run=str(a.corpus),
                               checked_run_sha256=a.corpus_sha256, city=c['city'], variant=c['variant'],
                               seed=pairs.SEED, test_dispatch_allowed=False))
    verify_code(receipt, e, sources=code_paths(pair_check.__file__))
    tokenizer, neutral_id, style_ids = pair_check.lexical_setup(a.corpus, c, e)
    if tokenizer.eos_token_id != tokenizer.pad_token_id:
        raise ValueError('Common left-pad/EOS setting required')
    ids_path = owned(Path(c['population_manifest']))/'validation_traj_ids.npy'
    e.check(ids_path, receipt['source_sha256'][str(ids_path)])
    ids = pairs.canonical_ids(ids_path.parent, 'validation', e)
    return c, receipt, tokenizer, neutral_id, style_ids, ids


def public_requests(a, c, proof, neutral_id, style_ids, ids, e, *, arm):
    rows, seen = [], []
    layout = hashlib.sha256()
    for shard in c['validation']['shards']:
        path = owned(Path(shard['path']))
        if (shard['sha256'] != c['output_sha256'][str(path.relative_to(a.corpus))]
                or shard['sha256'] != proof['source_sha256'][str(path)]):
            raise ValueError('Style prompt shard is outside independent verification')
        e.check(path, shard['sha256'])
        table = pq.read_table(path)
        if table.num_rows != shard['rows'] or table.schema != pairs.VAL_FIELDS:
            raise ValueError('Unexpected blind style request schema')
        for record in table.to_pylist():
            trip, route, prefix, slot, codes, seeds = (record[k] for k in pairs.VAL_FIELDS.names)
            if (not route or not 0 <= slot < len(prefix) or prefix[slot] != neutral_id
                    or prefix.count(neutral_id) != 1 or len(prefix)+HORIZON > c['context_capacity']
                    or len(set(codes)) != pairs.REPLICATES or len(set(seeds)) != pairs.REPLICATES
                    or any(not 0 <= val < len(style_ids) for val in codes)):
                raise ValueError('Unsupported style run layout')
            seen.append(trip)
            layout.update(np.asarray([trip, len(route), len(prefix), slot, *codes, *seeds], dtype='<i8').tobytes())
            layout.update(np.asarray(route+prefix, dtype='<i4').tobytes())
            for replicate, (code, seed) in enumerate(zip(codes, seeds, strict=True)):
                tokens = prefix.copy()
                if arm == 'style':
                    tokens[slot] = style_ids[code]
                rows.append(dict(traj_id=trip, given_route=route, prefix=tokens, prefix_tokens=len(tokens),
                                 replicate=replicate, assigned_code=code, generation_seed=seed))
    if seen != ids.tolist() or len(rows) != proof['validation']['requests_per_arm']:
        raise ValueError('Expected all four blind replicas per frozen VAL trip')
    return rows, layout.hexdigest()


def restored(a, c, tok, e):
    proof = pairs.checked_record(a.terminal, a.terminal_sha256, e)
    expected = dict(kind=terminal_check.KIND, status='passed', sft_run=str(a.sft_run),
                    source_run_sha256=a.sft_sha256, city=c['city'], variant=c['variant'], arm=a.arm,
                    corpus=str(a.corpus), corpus_sha256=a.corpus_sha256, verification=str(a.verification),
                    verification_sha256=a.verification_sha256, seed=pairs.SEED, test_dispatch_allowed=False)
    pairs.require(proof, expected)
    if (proof['training_audit'].get('final_adapter_equals_epoch2') is not True
            or proof['synthetic_cache_probe'].get('finite_logits') is not True):
        raise ValueError('Complete independent terminal audit required for generation')
    verify_code(proof, e, sources=code_paths(terminal_check.__file__))
    trained = pairs.checked_record(a.sft_run/'run.json', a.sft_sha256, e)
    pairs.require(trained, dict(kind=sft.KIND, status='completed', mode='full', city=c['city'],
                               variant=c['variant'], arm=a.arm, corpus_sha256=a.corpus_sha256,
                               verification_sha256=a.verification_sha256, test_dispatch_allowed=False))
    if bind_base(e) != trained['base_model_files_sha256']:
        raise ValueError('Base weights differ from verified training')
    weights, exported, vocab = adapter_assets(a.sft_run, trained, e)
    if (exported.backend_tokenizer.to_str() != tok.backend_tokenizer.to_str()
            or exported.special_tokens_map != tok.special_tokens_map
            or e.hashes[str(a.sft_run/'adapter'/'adapter_model.safetensors')] !=
            proof['source_sha256'][str(a.sft_run/'adapter'/'adapter_model.safetensors')]):
        raise ValueError('Restored training adapter or tokenizer differs from verified artifact')
    model = load_adapter_exact(restore_model(trained, vocab), weights)
    return model, trained


@torch.inference_mode()
def generated(model, batch, config, tokenizer, device):
    inputs, masks = prompt_batch([(r['traj_id'], 0, 0, r['prefix']) for r in batch],
                                 tokenizer.pad_token_id, device)
    seeds = [r['generation_seed'] for r in batch]
    logits = LogitsProcessorList([PerRequestSampler(seeds, config.max_new_tokens, inputs.shape[1], device)])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        result = model.generate(input_ids=inputs, attention_mask=masks, generation_config=config,
                                logits_processor=logits, logits_to_keep=1, do_sample=False,
                                temperature=1., top_k=50, top_p=1.).sequences
    width = inputs.shape[1]
    if result.shape[0] != len(batch) or not torch.equal(result[:, :width], inputs):
        raise ValueError('Style inference sequence/prompt identity changed')
    for row, ids in zip(batch, result[:, width:].cpu().tolist(), strict=True):
        output = emitted_tokens(ids, eos_ids=config.eos_token_id, pad_id=config.pad_token_id,
                                capacity=config.max_new_tokens)
        serial = output['generated_token_ids']
        text = tokenizer.decode(serial[:-1] if output['stopped_on_eos'] else serial,
                                skip_special_tokens=False, clean_up_tokenization_spaces=False)
        yield dict({k: v for k, v in row.items() if k != 'prefix'}, **output,
                   match_status='full_native', answer_text=text)


def infer(a, c, tok, rows, r, e):
    model, trained = restored(a, c, tok, e)
    r['training_pairing'] = {k: trained[k] for k in (
        'data_order', 'complete_epoch_samplers', 'training_token_accounting',
        'paired_layout_and_answer_sha256', 'base_model_files_sha256', 'optimizer_steps')}
    inherited = generation_config(model, tok, HORIZON)
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                              return_dict_in_generate=True, max_new_tokens=HORIZON,
                              eos_token_id=inherited.eos_token_id, pad_token_id=inherited.pad_token_id,
                              bos_token_id=inherited.bos_token_id)
    r.update(generation_config=config.to_dict(), max_new_tokens=HORIZON, shards=[],
             source_sft=str(a.sft_run), source_sft_sha256=a.sft_sha256, terminal_sha256=a.terminal_sha256)
    folder = a.output/'predictions'
    folder.mkdir()
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        r['_gpu_clock'] = time.monotonic()
        r['device'] = torch.cuda.get_device_name(device)
        model = model.to(device)
        dump_json(a.output/'run.json', r)
        pending = []
        for cursor in range(0, len(rows), BATCH_SIZE):
            batch = rows[cursor:cursor+BATCH_SIZE]
            pending.extend(generated(model, batch, config, tok, device))
            r['completed_samples'] = cursor+len(batch)
            if len(pending) == 256 or r['completed_samples'] == len(rows):
                path = folder/f'chunk_{len(r["shards"]):06d}.parquet'
                write_prediction_shard(path, pending, SCHEMA)
                r['shards'].append(dict(path=str(path), rows=len(pending), sha256=sha256(path)))
                pending = []
                dump_json(a.output/'run.json', r)
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'infer'), required=True)
    parser.add_argument('--arm', choices=pairs.ARMS, required=True)
    parser.add_argument('--gpu', type=int)
    for name in ('corpus', 'verification', 'output', 'sft-run', 'terminal'):
        parser.add_argument('--'+name, type=Path, required=name not in ('sft-run','terminal'))
    for name in ('corpus-sha256', 'verification-sha256', 'sft-sha256', 'terminal-sha256'):
        parser.add_argument('--'+name, required=name in ('corpus-sha256','verification-sha256'))
    a = parser.parse_args()
    cpu = a.mode == 'preflight'
    fit_args = ('gpu', 'sft_run', 'terminal', 'sft_sha256', 'terminal_sha256')
    if (cpu and any(getattr(a, name) is not None for name in fit_args)
            or not cpu and any(getattr(a, name) is None for name in fit_args)):
        parser.error('Adapter, terminal receipt and GPU must be supplied only for inference')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != ('' if cpu else str(a.gpu)):
        parser.error('Explicit empty or exact physical GPU visibility required')
    for field in ('corpus', 'verification', 'output', 'sft_run', 'terminal'):
        if getattr(a, field) is not None:
            setattr(a, field, owned(getattr(a, field)))
    torch.set_num_threads(1 if cpu else 2)
    git = revision()
    sources = {name: sha256(ROOT/name) for name in code_paths(__file__)}
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    e = Evidence()
    r = dict(kind=KIND, status='running', mode=a.mode, arm=a.arm, split='validation', seed=pairs.SEED,
             corpus=str(a.corpus), corpus_sha256=a.corpus_sha256, verification=str(a.verification),
             verification_sha256=a.verification_sha256, git_revision=git, test_dispatch_allowed=False,
             proof_no_val_labels=True, data_fraction=.1, sampling=SAMPLING, batch_size=BATCH_SIZE,
             host=socket.gethostname(), gpu=a.gpu, source_code_sha256=sources,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json', r)
    try:
        c, receipt, tok, neutral, style, ids = corpus_context(a, e)
        rows, digest = public_requests(a, c, receipt, neutral, style, ids, e, arm=a.arm)
        r.update(city=c['city'], variant=c['variant'], requested=len(rows), requested_trips=len(ids),
                 max_new_tokens=HORIZON, public_layout_sha256=digest,
                 max_prefix=max(row['prefix_tokens'] for row in rows), endpoint_leakage_gate_passed=
                 c['endpoint_leakage_gate_passed'])
        if not cpu:
            infer(a, c, tok, rows, r, e)
        e.recheck()
        if any(sha256(ROOT/name) != h for name, h in sources.items()):
            raise ValueError('Style inference code changed')
        r.update(status='completed', source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock', None)
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 elapsed_seconds=time.monotonic()-started,
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json', r)


if __name__ == '__main__':
    main()
