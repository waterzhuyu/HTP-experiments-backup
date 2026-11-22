"""E2 zero-shot Chengdu-to-Porto route transfer with frozen public endpoints."""

import argparse
from collections import Counter
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage2_inference_core import emitted_tokens
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import required
from .stage2_sft_source import load_adapter_exact
from . import stage3_e2_pilot10_route_eval as route_eval
from .stage3_e2_pilot10_route_corpus import REPRESENTATIONS, alphabet
from .stage3_e2_pilot10_route_sft import bind_base, utcnow
from .stage3_e2_pilot10_content import legal
from .stage3_e2_route_grammar import RouteAlphabet
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import verify_stage3_e2_pilot10_route_sft as sft_verify


KIND = 'stage3_e2_pilot10_cross_city_eval'
SOURCE_CITY, TARGET_CITY = 'chengdu', 'porto'
HORIZON = route_eval.HORIZON


def contexts(args, evidence):
    import copy

    corpus = route_eval.checked_corpus(args, evidence)
    target = route_eval.canonical_rows(args, corpus, evidence)
    target_tokenizer = route_eval.target_tokenizer(args, corpus, evidence)
    source_args = copy.copy(args)
    source_args.domain = SOURCE_CITY
    source_tokenizer = route_eval.target_tokenizer(source_args, corpus, evidence)
    target_symbols = alphabet(args.representation, len(target.graph))
    target_ids = target_tokenizer.convert_tokens_to_ids(target_symbols)
    if source_tokenizer.convert_tokens_to_ids(target_symbols) != target_ids:
        raise ValueError('Source tokenizer cannot express the complete target route alphabet')
    if (len(set(target_ids)) != len(target_symbols)
            or any(i == source_tokenizer.unk_token_id for i in target_ids)
            or source_tokenizer.eos_token_id != target_tokenizer.eos_token_id
            or source_tokenizer.pad_token_id != target_tokenizer.pad_token_id):
        raise ValueError('Unique shared target symbols and termination IDs required')
    pairing = corpus['domains'][TARGET_CITY]['pairing']['validation']
    prompt_sha = pairing['prefix_sha256']
    requests = route_eval.examples(source_tokenizer, target, prompt_sha)
    if requests != route_eval.examples(target_tokenizer, target, prompt_sha):
        raise ValueError('Public target prompt IDs differ with the source tokenizer')
    grammar = RouteAlphabet(source_tokenizer, args.representation, target.factors, target.graph)
    budget = HORIZON * grammar.width + 3
    if any(len(x[3]) + budget > corpus['max_context'] for x in requests):
        raise ValueError('Target query would exceed the source context budget')
    contract = dict(source_domain=SOURCE_CITY, target_domain=TARGET_CITY, requested=len(requests),
                    public_prompt_sha256=prompt_sha, target_road_count=len(target.graph),
                    target_route_symbols=len(target_ids), source_vocabulary_size=len(source_tokenizer),
                    target_vocabulary_size=len(target_tokenizer), max_new_tokens=budget,
                    horizon=HORIZON, representation=args.representation,
                    raw_numeric_id_transfer=args.representation == 'raw')
    return corpus, target, source_tokenizer, requests, grammar, contract


def bind_source_adapter(args, tokenizer, evidence):
    trained = sft_verify.check_run(args.sft_run, args.sft_sha256, evidence)
    required(trained, dict(domain=SOURCE_CITY, representation=args.representation,
                           corpus=str(args.corpus), corpus_sha256=args.corpus_sha256))
    evidence.check(args.terminal, args.terminal_sha256)
    proof = json.loads(args.terminal.read_bytes())
    required(proof, dict(kind=sft_verify.TERMINAL_KIND, status='passed', seed=42,
                         source_domain=SOURCE_CITY, representation=args.representation,
                         corpus=str(args.corpus), corpus_sha256=args.corpus_sha256,
                         sft_run=str(args.sft_run), source_run_sha256=args.sft_sha256,
                         test_dispatch_allowed=False))
    if (proof['training_audit']['final_adapter_equals_epoch2'] is not True
            or proof['synthetic_cache_probe']['finite_logits'] is not True):
        raise ValueError('Exact independently reloaded source adapter required')
    verify_code(proof, evidence, paths=code_paths(sft_verify.__file__))
    if bind_base(evidence) != trained['base_model_files_sha256']:
        raise ValueError('Source base differs from its training contract')
    adapter, exported, vocab = sft_verify.load_final_adapter(args.sft_run, trained, evidence)
    if exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str():
        raise ValueError('Exported model tokenizer differs from frozen source vocabulary')
    for path in (args.sft_run / 'run.json', args.sft_run / 'adapter' / 'adapter_model.safetensors',
                 args.sft_run / 'adapter' / 'tokenizer.json'):
        if evidence.hashes[str(path)] != proof['artifact_sha256'][str(path)]:
            raise ValueError('Source adapter differs from its terminal receipt')
    return trained, adapter, vocab


def infer(args, tokenizer, requests, grammar, evidence, record):
    evidence.check(args.preflight, args.preflight_sha256)
    proof = json.loads(args.preflight.read_bytes())
    required(proof, dict(kind=KIND, status='completed', operation='preflight',
                         corpus_sha256=args.corpus_sha256, conditions_sha256=args.conditions_sha256,
                         contract=record['contract'], all_ods_reachable=True,
                         test_dispatch_allowed=False))
    verify_code(proof, evidence, paths=code_paths(__file__))
    trained, adapter, vocab = bind_source_adapter(args, tokenizer, evidence)
    record.update(sft_run_sha256=args.sft_sha256, terminal_sha256=args.terminal_sha256,
                  preflight_sha256=args.preflight_sha256, completed_requests=0)
    with claim_gpus([args.gpu]), sdpa_kernel(SDPBackend.MATH):
        record['launch_idle_recheck'] = idle_unreserved(args.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        record['_gpu_start'] = time.monotonic()
        model = load_adapter_exact(sft_verify.restore_model(trained, vocab), adapter).to(device)
        ledger = args.output / 'predictions.jsonl'
        with ledger.open('x') as stream:
            batch_size = route_eval.BATCH_SIZE
            for i in range(0, len(requests), batch_size):
                batch = requests[i:i+batch_size]
                generated = route_eval.generate_batch(model, grammar, batch, True, device)
                for (trip, start, end, _), tokens in zip(batch, generated, strict=True):
                    stream.write(json.dumps(dict(traj_id=trip, origin=start, destination=end, **tokens)) + '\n')
                stream.flush()
                record['completed_requests'] += len(batch)
                if not i or record['completed_requests'] % 32 == 0:
                    dump_json(args.output / 'run.json', record)
        record['predictions_sha256'] = sha256(ledger)


def score(args, corpus, target, grammar, requests, evidence, record):
    path = args.predictions / 'run.json'
    evidence.check(path, args.predictions_sha256)
    pred = json.loads(path.read_bytes())
    required(pred, dict(kind=KIND, operation='infer', status='completed',
                        contract=record['contract'], completed_requests=len(requests),
                        corpus_sha256=args.corpus_sha256, conditions_sha256=args.conditions_sha256,
                        test_dispatch_allowed=False))
    verify_code(pred, evidence, paths=code_paths(__file__))
    ledger = args.predictions / 'predictions.jsonl'
    evidence.check(ledger, pred['predictions_sha256'])
    truth = route_eval.load_truth(target, corpus, evidence)
    totals, stops, counts = Counter(), Counter(), []
    out = args.output / 'route_scores.jsonl'
    with ledger.open() as stream, out.open('x') as scored:
        for line, (trip, start, end, _) in zip(stream, requests, strict=True):
            row = json.loads(line)
            if (row['traj_id'], row['origin'], row['destination']) != (trip, start, end):
                raise ValueError('Cross-city prediction ID or public endpoint mismatch')
            reference = truth[trip]
            if (reference[0], reference[-1]) != (start, end) or not legal(reference, target.graph):
                raise ValueError('Target reference violates the public map contract')
            tokens = row['generated_token_ids']
            emitted = emitted_tokens(tokens, eos_ids=[grammar.eos], pad_id=grammar.eos,
                                     capacity=record['contract']['max_new_tokens'])
            if any(row[k] != v for k, v in emitted.items()):
                raise ValueError('Recorded token length or EOS differs')
            grammar.request(start, end, HORIZON, constrain=True).allowed(tokens)
            route = grammar.decode(tokens, start, end)
            prediction = dict(traj_id=trip, origin=start, destination=end, route=route)
            values = route_eval.outcome_metrics(prediction, reference, target)
            if route and not values['valid_route']:
                raise ValueError('Graph-constrained route violates target map or endpoints')
            status = 'decoded' if route else ('token_cap' if emitted['hit_generation_cap'] else 'invalid')
            stops[status] += 1
            counts.append(len(tokens))
            totals.update({k: v for k, v in values.items() if v is not None})
            scored.write(json.dumps(dict(prediction, status=status, metrics=values)) + '\n')
    n = len(requests)
    decoded = totals['reached']
    metrics = dict(validation_trips=n, decoded_over_all=decoded/n,
                   legal_over_all=totals['topology']/n, endpoints_over_all=totals['endpoints']/n,
                   legal_and_endpoints_over_all=totals['valid_route']/n, exact_over_all=totals['exact']/n,
                   road_occurrence_f1=totals['road_f1']/n, directed_transition_f1=totals['transition_f1']/n,
                   route_length_mae_m_decoded=totals['metres_mae']/decoded if decoded else None,
                   road_count_mae_decoded=totals['hop_mae']/decoded if decoded else None,
                   mean_generated_tokens=float(np.mean(counts)), max_generated_tokens=max(counts))
    record.update(counts=dict(stops), metrics=metrics, route_scores_sha256=sha256(out),
                  source_inference_sha256=args.predictions_sha256)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation', required=True, choices=('preflight', 'infer', 'score'))
    p.add_argument('--representation', required=True, choices=REPRESENTATIONS)
    for field in ('corpus', 'conditions', 'output', 'sft-run', 'terminal', 'preflight', 'predictions'):
        p.add_argument('--' + field, type=owned, required=field in ('corpus', 'conditions', 'output'))
    for field in ('corpus', 'conditions', 'sft', 'terminal', 'preflight', 'predictions'):
        p.add_argument('--' + field + '-sha256', required=field in ('corpus', 'conditions'))
    p.add_argument('--gpu', type=int)
    args = p.parse_args()
    args.domain = TARGET_CITY
    use_gpu = args.operation == 'infer'
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != (str(args.gpu) if use_gpu else '')
            or (use_gpu and (args.gpu is None or args.gpu < 0 or not all(
                (args.preflight, args.preflight_sha256, args.sft_run, args.sft_sha256,
                 args.terminal, args.terminal_sha256))))
            or (args.operation == 'score' and not (args.predictions and args.predictions_sha256))):
        p.error('Use independent receipts for inference/scoring and exact device visibility')
    torch.set_num_threads(2 if use_gpu else 1)
    args.output.mkdir(parents=True, exist_ok=False)
    code = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    record = dict(kind=KIND, operation=args.operation, status='running', seed=42, split='validation',
                  data_fraction=0.1, corpus_sha256=args.corpus_sha256,
                  conditions_sha256=args.conditions_sha256, test_dispatch_allowed=False,
                  scope='Train in Chengdu only; Porto public endpoints and static graph at inference; no GPS decoder.',
                  gpu=args.gpu, git_revision=revision(), source_code_sha256=code, started_utc=utcnow(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(args.output / 'run.json', record)
    evidence = Evidence()
    try:
        corpus, target, tokenizer, requests, grammar, contract = contexts(args, evidence)
        record['contract'] = contract
        if args.operation == 'infer':
            infer(args, tokenizer, requests, grammar, evidence, record)
        elif args.operation == 'score':
            score(args, corpus, target, grammar, requests, evidence, record)
        else:
            reachable = sum(grammar.request(start, end, HORIZON).allowed([grammar.open]) != [grammar.eos]
                            for _, start, end, _ in requests)
            record.update(od_reachable_within_horizon=reachable, all_ods_reachable=reachable==len(requests),
                          validation_model_calls=0)
        evidence.recheck()
        if any(sha256(ROOT / path) != sha for path, sha in code.items()):
            raise ValueError('Cross-city evaluator source changed')
        record.update(status='completed', source_sha256=evidence.hashes)
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        start = record.pop('_gpu_start', None)
        record.update(finished_utc=utcnow(), gpu_hours=(time.monotonic()-start)/3600 if start is not None else 0)
        dump_json(args.output / 'run.json', record)


if __name__ == '__main__':
    main()
