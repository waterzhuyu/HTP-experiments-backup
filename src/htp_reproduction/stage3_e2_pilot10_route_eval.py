"""Generate Qwen E2 routes from public OD, and score the frozen VAL separately."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, GenerationConfig

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_inference_core import emitted_tokens
from .stage2_pilot10_model_source import owned
from .stage2_sft_source import load_adapter_exact
from .stage2_text import assistant_prefix
from .stage3_e2_pilot10_content import legal, network, read_routes
from .stage3_e2_pilot10_od_routes import route_scores
from .stage3_e2_pilot10_route_corpus import KIND as CORPUS_KIND, REPRESENTATIONS, alphabet, public_prompt
from .stage3_e2_pilot10_route_sft import DOMAINS, bind_artifact, bind_base, utcnow
from .stage3_e2_route_grammar import RouteAlphabet
from .stage3_e5_pilot10_training import code_paths, verify_code
from .verify_stage3_e2_pilot10_route_sft import (
    TERMINAL_KIND, check_run, load_final_adapter, restore_model,
)


KIND = 'stage3_e2_pilot10_qwen_route_eval'
HORIZON = 256
BATCH_SIZE = 4
REGIONS = {'porto_west': -1, 'porto_east': 1}


def checked_corpus(a, e):
    e.check(a.corpus / 'run.json', a.corpus_sha256)
    result = e.record(a.corpus / 'run.json')
    if any(result.get(k) != v for k, v in dict(kind=CORPUS_KIND, status='completed', seed=42,
            data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False).items()):
        raise ValueError('Own completed E2 paired corpus required')
    return result


def pinned_source(path, corpus, e):
    path = path.resolve()
    e.check(path, corpus['source_sha256'][str(path)])
    return path


def load_region(a, corpus, e, number):
    region_run, = [Path(path) for path in corpus['source_sha256']
                   if Path(path).name == 'run.json'
                   and Path(path).parent.name.startswith('stage3_e2_pilot10_porto_d5_regions_')]
    folder = owned(region_run.parent)
    e.check(region_run, corpus['source_sha256'][str(region_run)])
    r = e.record(region_run)
    if (r.get('kind') != 'stage3_e2_pilot10_porto_d5_regions' or r.get('status') != 'completed'
            or r.get('test_dispatch_allowed') is not False):
        raise ValueError('Exact frozen D5 target-region manifest required')
    road_path = folder / 'road_region.npy'
    id_path = folder / (a.domain.split('_')[-1] + '_validation_ids.npy')
    for p in (road_path, id_path):
        e.check(p, r['output_sha256'][p.name])
    road_regions = np.load(road_path, allow_pickle=False)
    ids = np.load(id_path, allow_pickle=False)
    if road_regions.shape != (number,) or not np.isin(road_regions, [-1, 0, 1]).all():
        raise ValueError('D5 road graph population differs')
    return road_regions == REGIONS[a.domain], ids


def canonical_rows(a, corpus, e):
    city = corpus['domains'][a.domain]['city']
    folder = a.conditions
    e.check(folder / 'run.json', a.conditions_sha256)
    c = e.record(folder / 'run.json')
    want = dict(kind='stage4_pilot10_origin_destination_conditions', status='completed', city=city, seed=42,
                data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False,
                feature_columns=['traj_ids', 'origin_road', 'destination_road', 'local_second', 'weekend'])
    if any(c.get(k) != v for k, v in want.items()):
        raise ValueError('Own frozen public endpoint conditions required')
    pop = owned(Path(c['population_manifest']))
    pinned_source(pop / 'run.json', corpus, e)
    p = e.record(pop / 'run.json')
    static = Path(p['source_data']).resolve()
    for name in ('rn/edge_info.csv', 'rn/edge_graph.csv'):
        pinned_source(static / name, corpus, e)
    roads = pd.read_csv(static / 'rn/edge_info.csv', usecols=['length', 'bearing'])
    edges = pd.read_csv(static / 'rn/edge_graph.csv', usecols=['from_edge_id', 'to_edge_id'])
    factors, _, graph = network(roads, edges.to_numpy())
    number = len(factors)
    ids_file = pop / 'validation_traj_ids.npy'
    pinned_source(ids_file, corpus, e)
    canonical = np.load(ids_file, allow_pickle=False)
    name = 'validation_conditions.npz'
    e.check(folder / name, c['output_sha256'][name])
    with np.load(folder / name, allow_pickle=False) as arrays:
        # No stored answer, interior path, GPS, per-trip target length or TRAIN rows are loaded here.
        ids, origins, destinations = (arrays[k] for k in ('traj_ids', 'origin_road', 'destination_road'))
    if (not np.array_equal(ids, canonical) or not len(ids) or not np.all(np.diff(ids) > 0)
            or any(x.shape != ids.shape or x.dtype.kind not in 'iu'
                   or np.any((x < 0) | (x >= number)) for x in (origins, destinations))):
        raise ValueError('Complete canonical public VAL endpoint identities required')
    selected = canonical
    mask = np.ones(number, dtype=bool)
    if a.domain in REGIONS:
        mask, selected = load_region(a, corpus, e, number)
        graph = [{j for j in links if mask[j]} if mask[i] else set() for i, links in enumerate(graph)]
        idx = np.searchsorted(ids, selected)
        if (not len(selected) or not np.all(np.diff(selected) > 0) or np.any(idx >= len(ids))
                or not np.array_equal(ids[idx], selected)
                or not mask[origins[idx]].all() or not mask[destinations[idx]].all()):
            raise ValueError('D5 VAL IDs or endpoints differ from the frozen domain')
        origins, destinations = origins[idx], destinations[idx]
    return SimpleNamespace(city=city, pop=pop, static=static, canonical=canonical, ids=selected,
                           origins=origins, destinations=destinations, factors=factors, graph=graph,
                           lengths=roads['length'].to_numpy(), road_support=mask)


def target_tokenizer(a, corpus, e):
    ref = corpus['vocabularies'][corpus['domains'][a.domain]['city'] + '/' + a.representation]
    folder = Path(ref['path']).resolve()
    prefix = str(folder.relative_to(a.corpus)) + '/'
    for key in corpus['output_sha256']:
        if key.startswith(prefix):
            bind_artifact(a.corpus, a.corpus / key, corpus, e)
    return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def examples(tokenizer, context, expected_sha):
    texts = [assistant_prefix(public_prompt(context.city, int(a), int(b)))
             for a, b in zip(context.origins, context.destinations, strict=True)]
    ids = tokenizer(texts, add_special_tokens=True)['input_ids']
    digest = hashlib.sha256()
    result = []
    for i, a, b, prompt in zip(context.ids, context.origins, context.destinations, ids, strict=True):
        digest.update(np.asarray([i, len(prompt), *prompt], dtype='<u8').tobytes())
        result.append((int(i), int(a), int(b), prompt))
    if digest.hexdigest() != expected_sha:
        raise ValueError('Regenerated public prefix IDs disagree with the paired-Corpus VAL digest')
    return result


def prompt_batch(batch, eos, device):
    width = max(len(row[3]) for row in batch)
    inputs = [[eos] * (width-len(row[3])) + row[3] for row in batch]
    masks = [[0] * (width-len(row[3])) + [1] * len(row[3]) for row in batch]
    return torch.tensor(inputs, dtype=torch.long, device=device), torch.tensor(masks, dtype=torch.long, device=device)


@torch.inference_mode()
def generate_batch(model, grammar, batch, constrained, device, horizon=HORIZON):
    inputs, masks = prompt_batch(batch, grammar.eos, device)
    width = inputs.shape[1]
    state = [grammar.request(a, b, horizon, constrain=constrained) for _, a, b, _ in batch]

    def permitted(row, sequence):
        return state[row].allowed(sequence[width:].tolist())

    cap = grammar.width * horizon + 3
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=cap, pad_token_id=grammar.eos,
                              eos_token_id=grammar.eos, use_cache=True, return_dict_in_generate=True)
    output = model.generate(input_ids=inputs, attention_mask=masks, generation_config=config,
                            prefix_allowed_tokens_fn=permitted, logits_to_keep=1)
    seq = output.sequences
    if not torch.equal(seq[:, :width], inputs):
        raise ValueError('Model output does not preserve exactly the input prefix')
    return [emitted_tokens(row, eos_ids=[grammar.eos], pad_id=grammar.eos, capacity=cap)
            for row in seq[:, width:].cpu().tolist()]


def verified_adapter(a, e):
    trained = check_run(a.sft_run, a.sft_sha256, e)
    e.check(a.terminal, a.terminal_sha256)
    proof = e.record(a.terminal)
    expected = dict(kind=TERMINAL_KIND, status='passed', source_run_sha256=a.sft_sha256, sft_run=str(a.sft_run),
                    source_domain=trained['domain'], representation=a.representation, corpus=str(a.corpus),
                    corpus_sha256=a.corpus_sha256, seed=42, test_dispatch_allowed=False)
    if (any(proof.get(k) != v for k, v in expected.items())
            or proof.get('training_audit', {}).get('final_adapter_equals_epoch2') is not True
            or not proof.get('synthetic_cache_probe', {}).get('finite_logits')):
        raise ValueError('Exact independently verified E2 adapter required')
    domains = (trained['domain'], a.domain)
    if domains[0] != domains[1] and set(domains) != set(REGIONS):
        raise ValueError('E2 scope is in-domain or the D5 opposite Porto region')
    verify_code(proof, e, paths=code_paths(ROOT / 'src/htp_reproduction/verify_stage3_e2_pilot10_route_sft.py'))
    if bind_base(e) != trained['base_model_files_sha256']:
        raise ValueError('Inference base model differs from verified SFT')
    adapter, exported, vocab = load_final_adapter(a.sft_run, trained, e)
    for p in (a.sft_run / 'run.json', a.sft_run / 'adapter' / 'adapter_model.safetensors',
              a.sft_run / 'adapter' / 'tokenizer.json'):
        if proof['artifact_sha256'].get(str(p)) != e.hashes[str(p)]:
            raise ValueError('Terminal and current adapter source differ')
    return trained, adapter, exported, vocab


def infer(a, ctx, grammar, requests, record, e, tokenizer):
    trained, adapter, exported, vocab = verified_adapter(a, e)
    if (exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or vocab['added_tokens'] != alphabet(a.representation, len(ctx.graph))):
        raise ValueError('Source checkpoint cannot express the target E2 alphabet')
    record.update(sft_run=str(a.sft_run), sft_sha256=a.sft_sha256, terminal=str(a.terminal),
                  terminal_sha256=a.terminal_sha256, source_domain=trained['domain'])
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        record['launch_idle_recheck'] = idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        record['_gpu_clock'] = time.monotonic()
        model = load_adapter_exact(restore_model(trained, vocab), adapter).to(device)
        dump_json(a.output / 'run.json', record)
        output = a.output / 'predictions.jsonl'
        with output.open('x') as f:
            for i in range(0, len(requests), BATCH_SIZE):
                batch = requests[i:i+BATCH_SIZE]
                generated = generate_batch(model, grammar, batch, a.decode == 'graph', device)
                for (trip, start, end, _), x in zip(batch, generated, strict=True):
                    f.write(json.dumps(dict(traj_id=trip, origin=start, destination=end, **x)) + '\n')
                f.flush()
                record['completed_requests'] = min(i+BATCH_SIZE, len(requests))
                if not i or record['completed_requests'] % 32 == 0:
                    dump_json(a.output / 'run.json', record)
        record['predictions_sha256'] = sha256(output)


def load_truth(ctx, corpus, e):
    path = ctx.pop / 'validation_raw_rows.npy'
    pinned_source(path, corpus, e)
    rows = np.load(path, allow_pickle=False)[np.searchsorted(ctx.canonical, ctx.ids)]
    raw = ctx.static / 'traj.parquet'
    pinned_source(raw, corpus, e)
    return read_routes(raw, dict(validation=dict(raw_rows=rows, traj_ids=ctx.ids)), len(ctx.graph))['validation']


def outcome_metrics(record, reference, ctx):
    predicted, a, b = record['route'], record['origin'], record['destination']
    row = route_scores(reference, predicted, ctx.lengths)
    row['topology'] = int(predicted is not None and ctx.road_support[predicted].all()
                          and legal(predicted, ctx.graph))
    row['endpoints'] = int(predicted is not None and (predicted[0], predicted[-1]) == (a, b))
    row['valid_route'] = row['topology'] * row['endpoints']
    return row


def score(a, corpus, ctx, grammar, requests, record, e):
    e.check(a.predictions / 'run.json', a.predictions_sha256)
    r = e.record(a.predictions / 'run.json')
    expect = dict(kind=KIND, status='completed', operation='infer', domain=a.domain, decode=a.decode,
                  representation=a.representation, corpus_sha256=a.corpus_sha256,
                  conditions_sha256=a.conditions_sha256, requested=len(requests), completed_requests=len(requests),
                  horizon=HORIZON, test_dispatch_allowed=False)
    if any(r.get(k) != v for k, v in expect.items()):
        raise ValueError('Exact own completed E2 inference required')
    verify_code(r, e, paths=code_paths(__file__))
    ledger = a.predictions / 'predictions.jsonl'
    e.check(ledger, r['predictions_sha256'])
    truth = load_truth(ctx, corpus, e)
    total, tokens, statuses = Counter(), [], Counter()
    with ledger.open() as stream, (a.output / 'route_scores.jsonl').open('x') as results:
        for line, (trip, start, end, _) in zip(stream, requests, strict=True):
            row = json.loads(line)
            if (row['traj_id'], row['origin'], row['destination']) != (trip, start, end):
                raise ValueError('Predicted row identity differs from the frozen public VAL request')
            target = truth[trip]
            if (target[0], target[-1]) != (start, end) or not legal(target, ctx.graph):
                raise ValueError('Stored VAL reference violates the public target identity')
            raw_tokens = row['generated_token_ids']
            emitted = emitted_tokens(raw_tokens, eos_ids=[grammar.eos], pad_id=grammar.eos,
                                     capacity=HORIZON * grammar.width + 3)
            if any(row[k] != v for k, v in emitted.items()):
                raise ValueError('Frozen generation length or EOS receipt differs')
            grammar.request(start, end, HORIZON, constrain=a.decode == 'graph').allowed(raw_tokens)
            route = grammar.decode(raw_tokens, start, end)
            predicted = dict(traj_id=trip, origin=start, destination=end, route=route)
            values = outcome_metrics(predicted, target, ctx)
            if a.decode == 'graph' and route and not values['valid_route']:
                raise ValueError('Graph-valid generation returned a route outside its public conditions')
            status = ('decoded' if route is not None else
                      ('token_cap' if emitted['hit_generation_cap'] else 'invalid_structure_or_no_lift'))
            statuses[status] += 1
            tokens.append(len(raw_tokens))
            total.update({k: v for k, v in values.items() if v is not None})
            results.write(json.dumps(dict(predicted, status=status, metrics=values)) + '\n')
    n = len(requests)
    meters = total['metres_mae'] / total['reached'] if total['reached'] else None
    hops = total['hop_mae'] / total['reached'] if total['reached'] else None
    record.update(source_domain=r['source_domain'], prediction_sha256=a.predictions_sha256,
                  counts=dict(statuses), metrics=dict(validation_trips=n, decoded_over_all=total['reached']/n,
                      legal_over_all=total['topology']/n, endpoints_over_all=total['endpoints']/n,
                      legal_and_endpoints_over_all=total['valid_route']/n, exact_over_all=total['exact']/n,
                      road_occurrence_f1=total['road_f1']/n, directed_transition_f1=total['transition_f1']/n,
                      route_length_mae_m_decoded=meters, road_count_mae_decoded=hops,
                      mean_generated_tokens=float(np.mean(tokens)), max_generated_tokens=max(tokens)),
                  route_scores_sha256=sha256(a.output / 'route_scores.jsonl'))


def execute(a, r, e):
    corpus = checked_corpus(a, e)
    ctx = canonical_rows(a, corpus, e)
    tokenizer = target_tokenizer(a, corpus, e)
    pairing = corpus['domains'][a.domain]['pairing']['validation']
    requests = examples(tokenizer, ctx, pairing['prefix_sha256'])
    grammar = RouteAlphabet(tokenizer, a.representation, ctx.factors, ctx.graph)
    r.update(city=ctx.city, requested=len(requests), validation_prompt_sha256=pairing['prefix_sha256'],
             max_prompt_tokens=max(len(row[3]) for row in requests), max_new_tokens=HORIZON*grammar.width+3)
    if r['max_prompt_tokens'] + r['max_new_tokens'] > corpus['max_context']:
        raise ValueError('Protocol cap exceeds the fixed Qwen context capacity')
    if a.operation == 'infer':
        infer(a, ctx, grammar, requests, r, e, tokenizer)
    elif a.operation == 'score':
        score(a, corpus, ctx, grammar, requests, r, e)
    else:
        # Only the public endpoints and static graph are consumed in this CPU preflight.
        reachable = 0
        for _, start, end, _ in requests:
            request = grammar.request(start, end, HORIZON)
            reachable += int(request.allowed([grammar.open]) != [grammar.eos])
        r.update(od_reachable_within_horizon=reachable, all_ods_reachable=reachable==len(requests))
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation', choices=('preflight', 'infer', 'score'), required=True)
    for f in ('corpus', 'conditions', 'output', 'sft-run', 'terminal', 'predictions'):
        p.add_argument('--' + f, type=Path, required=f in {'corpus', 'conditions', 'output'})
    for f in ('corpus-sha256', 'conditions-sha256', 'sft-sha256', 'terminal-sha256', 'predictions-sha256'):
        p.add_argument('--' + f, required=f in {'corpus-sha256', 'conditions-sha256'})
    p.add_argument('--domain', choices=DOMAINS, required=True)
    p.add_argument('--representation', choices=REPRESENTATIONS, required=True)
    p.add_argument('--decode', choices=('graph','syntax'), required=True)
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    gpu = a.operation == 'infer'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != (str(a.gpu) if gpu else ''):
        p.error('Exact CUDA visibility required')
    if gpu and not all((a.sft_run, a.sft_sha256, a.terminal, a.terminal_sha256, a.gpu is not None)):
        p.error('Inference requires its independently verified trained adapter and GPU')
    if a.operation == 'score' and not (a.predictions and a.predictions_sha256):
        p.error('Score requires the complete real inference receipt')
    for f in ('corpus', 'conditions', 'output', 'sft_run', 'terminal', 'predictions'):
        if getattr(a, f) is not None:
            setattr(a, f, owned(getattr(a, f)))
    torch.set_num_threads(2 if gpu else 1)
    git = revision()
    hashes = {f: sha256(ROOT / f) for f in code_paths(__file__)}
    a.output.mkdir(parents=True, exist_ok=False)
    r = dict(kind=KIND, operation=a.operation, status='running', git_revision=git, source_code_sha256=hashes,
             domain=a.domain, representation=a.representation, decode=a.decode, gpu=a.gpu, seed=42,
             split='validation', test_dispatch_allowed=False, started_utc=utcnow(), horizon=HORIZON,
             cap_rule='Fixed 256 road occurrences before generation, same physical horizon; EOS after end control',
             corpus_sha256=a.corpus_sha256, conditions_sha256=a.conditions_sha256,
             scope='Route-only E2. No GPS decoding. Inference receives only static target map and public endpoints.',
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output / 'run.json', r)
    e = Evidence()
    try:
        execute(a, r, e)
        if any(sha256(ROOT / f) != h for f, h in hashes.items()):
            raise ValueError('E2 evaluation code changed during run')
        r.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock', None)
        r.update(finished_utc=utcnow(), gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
