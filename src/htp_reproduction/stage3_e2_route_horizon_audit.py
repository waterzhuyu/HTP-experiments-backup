"""Audit E2 graph-constrained stopping decisions from the actual emitted VAL stream."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_inference_core import emitted_tokens
from .stage2_pilot10_model_source import owned
from . import stage3_e2_pilot10_route_eval as runner
from .stage3_e2_pilot10_content import legal
from .stage3_e2_pilot10_od_routes import route_scores
from .stage3_e2_route_grammar import RouteAlphabet
from .stage3_e5_pilot10_training import code_paths, verify_code

KIND = 'stage3_e2_pilot10_graph_horizon_audit'


def matched_routes(row, grammar, reference, lengths, horizon):
    """Replay each boundary and evaluate the first graph-legal close counterfactual."""
    ids = row['generated_token_ids']
    flags = emitted_tokens(ids, eos_ids=[grammar.eos], pad_id=grammar.eos,
                           capacity=horizon*grammar.width+3)
    if any(row[k] != value for k,value in flags.items()):
        raise ValueError('Recorded raw token or stop metadata differs')
    a, b = row['origin'], row['destination']
    state = grammar.request(a, b, horizon)
    shortest = state.distance.get(a)
    first_stop = chosen_stop = None
    offered_count = 0
    stop_choices = None
    for i in range(1, len(ids), grammar.width):
        options = state.allowed(ids[:i])
        if grammar.close in options:
            step = (i-1)//grammar.width
            if first_stop is None:
                first_stop = i
            if ids[i] == grammar.close:
                chosen_stop, stop_choices = step, options
            else:
                offered_count += 1
    state.allowed(ids)
    actual = grammar.decode(ids, a, b)
    if chosen_stop is not None:
        if actual is None or len(actual) != chosen_stop:
            raise ValueError('Graph-close contract and decoded road occurrences differ')
        if stop_choices == [grammar.close]:
            category = 'forced_horizon_close' if chosen_stop == horizon else 'forced_dead_end_close'
        else:
            category = 'selected_close_with_continuation'
    elif flags['hit_generation_cap']:
        category = 'token_cap_without_eos'
    else:
        category = 'eos_without_route_close'
    if first_stop is None:
        prefix_route = None
    else:
        prefix_route = grammar.decode(ids[:first_stop]+[grammar.close,grammar.eos], a, b)
        if prefix_route is None:
            raise ValueError('Replay made close available but produced no graph lift')
    for path in (actual,prefix_route):
        if path is not None and ((path[0],path[-1]) != (a,b) or not legal(path,grammar.graph)):
            raise ValueError('Decoded or counterfactual route violates public graph/OD')
    values = dict(traj_id=row['traj_id'], status=category,
                  generated_road_count=len(actual) if actual is not None else None,
                  reference_road_count=len(reference), reference_revisit_occurrences=len(reference)-len(set(reference)),
                  shortest_road_count=shortest+1 if shortest is not None else None,
                  earliest_close_road_count=len(prefix_route) if prefix_route is not None else None,
                  closable_prefixes_skipped=offered_count,
                  generated_revisit_occurrences=len(actual)-len(set(actual)) if actual is not None else None,
                  generated_repeat_transitions=len(actual)-1-len(set(zip(actual,actual[1:])))
                  if actual is not None else None,
                  resolved_destination_already_visited=b in actual[:-1] if actual is not None else None,
                  generic_stopped_on_eos=flags['stopped_on_eos'],
                  generic_hit_generation_cap=flags['hit_generation_cap'],
                  emitted=route_scores(reference,actual,lengths),
                  first_allowed_close_counterfactual=route_scores(reference,prefix_route,lengths))
    return values


def summary(rows):
    def mean(name):
        values = [r[name] for r in rows if r[name] is not None]
        return float(np.mean(values)) if values else None
    def quality(field):
        entries = [r[field] for r in rows]
        covered = [r for r in entries if r['reached']]
        return dict(coverage=len(covered)/len(entries), exact_over_all=float(np.mean([r['exact'] for r in entries])),
                    road_f1=float(np.mean([r['road_f1'] for r in entries])),
                    transition_f1=float(np.mean([r['transition_f1'] for r in entries])),
                    road_count_mae_decoded=float(np.mean([r['hop_mae'] for r in covered])) if covered else None,
                    length_mae_m_decoded=float(np.mean([r['metres_mae'] for r in covered])) if covered else None)
    ratios = [r['generated_road_count']/r['reference_road_count'] for r in rows
              if r['generated_road_count'] is not None]
    return dict(rows=len(rows), stop_types=dict(Counter(r['status'] for r in rows)),
                generic_eos=sum(r['generic_stopped_on_eos'] for r in rows),
                generic_token_cap=sum(r['generic_hit_generation_cap'] for r in rows),
                generated_mean_road_count=mean('generated_road_count'),
                reference_mean_road_count=mean('reference_road_count'),
                shortest_mean_road_count=mean('shortest_road_count'),
                generated_over_reference_road_count_median=float(np.median(ratios)) if ratios else None,
                first_legal_close_mean_road_count=mean('earliest_close_road_count'),
                generated_mean_road_revisits=mean('generated_revisit_occurrences'),
                reference_mean_road_revisits=mean('reference_revisit_occurrences'),
                generated_mean_transition_repeats=mean('generated_repeat_transitions'),
                first_close_earlier=sum(r['closable_prefixes_skipped'] > 0 for r in rows),
                resolved_destination_previously_visited=sum(r['resolved_destination_already_visited'] is True for r in rows),
                emitted=quality('emitted'), first_allowed_close_counterfactual=quality('first_allowed_close_counterfactual'))


def execute(a, e, out, r):
    meta_path = a.inference/'run.json'
    meta_bytes = meta_path.read_bytes()
    raw = json.loads(meta_bytes)
    for field, expected in dict(kind=runner.KIND, operation='infer', seed=42, split='validation',
                                decode='graph', horizon=runner.HORIZON, test_dispatch_allowed=False).items():
        if raw.get(field) != expected:
            raise ValueError('Expected actual E2 graph VAL route inference: ' + field)
    if raw.get('status') not in ('running', 'completed') or (a.mode == 'terminal' and raw['status'] != 'completed'):
        raise ValueError('Audit requires a running snapshot or completed terminal stream')
    verify_code(raw, e, paths=code_paths(runner.__file__))
    a.domain = raw['domain']
    a.representation = raw['representation']
    a.corpus_sha256 = raw['corpus_sha256']
    a.conditions_sha256 = raw['conditions_sha256']
    ledger = (a.inference/'predictions.jsonl').read_bytes()
    if not ledger.endswith(b'\n'):
        if a.mode == 'terminal':
            raise ValueError('Terminal JSONL ended on a partial row')
        ledger = ledger[:ledger.rfind(b'\n')+1]
    stream_digest = hashlib.sha256(ledger).hexdigest()
    rows = [json.loads(line) for line in ledger.splitlines()]
    if not 0 < len(rows) <= raw['requested']:
        raise ValueError('A nonempty ordered prediction prefix is required')
    if a.mode == 'terminal' and (stream_digest != raw['predictions_sha256']
                                 or len(rows) != raw['requested'] or raw['completed_requests'] != len(rows)):
        raise ValueError('Terminal evaluation stream is not complete and immutable')
    (out/'inference_run_snapshot.json').write_bytes(meta_bytes)
    (out/'inference_prefix.jsonl').write_bytes(ledger)
    c = runner.checked_corpus(a, e)
    ctx = runner.canonical_rows(a, c, e)
    tok = runner.target_tokenizer(a, c, e)
    pairing = c['domains'][a.domain]['pairing']['validation']['prefix_sha256']
    requests = runner.examples(tok, ctx, pairing)
    if len(requests) != raw['requested'] or pairing != raw['validation_prompt_sha256']:
        raise ValueError('Public OD request protocol differs from recorded inference')
    grammar = RouteAlphabet(tok,a.representation,ctx.factors,ctx.graph)
    truth = runner.load_truth(ctx,c,e)
    scores = []
    with (out/'audit_rows.jsonl').open('x') as f:
        for row, (trip,a0,b0,_) in zip(rows,requests[:len(rows)],strict=True):
            if (row['traj_id'],row['origin'],row['destination']) != (trip,a0,b0):
                raise ValueError('Prediction prefix does not exactly match canonical public VAL order')
            reference = truth[trip]
            if (reference[0],reference[-1]) != (a0,b0) or not legal(reference,ctx.graph):
                raise ValueError('Reference violates its frozen VAL conditions')
            values = matched_routes(row,grammar,reference,ctx.lengths,runner.HORIZON)
            scores.append(values)
            f.write(json.dumps(values,allow_nan=False)+'\n')
    forced = [x for x in scores if x['status']=='forced_horizon_close']
    rest = [x for x in scores if x['status']!='forced_horizon_close']
    e.recheck()
    if a.mode == 'terminal' and (sha256(meta_path) != hashlib.sha256(meta_bytes).hexdigest()
                                 or sha256(a.inference/'predictions.jsonl') != stream_digest):
        raise ValueError('Terminal inference changed during readback')
    r.update(domain=a.domain, representation=a.representation, inference_git=raw['git_revision'],
             inference_status_at_snapshot=raw['status'], requested=raw['requested'], audited=len(scores),
             journal_completion_at_snapshot=raw.get('completed_requests'),
             terminal_population_verified=a.mode=='terminal',
             source_inference_run_sha256=hashlib.sha256(meta_bytes).hexdigest(),
             source_prefix_sha256=stream_digest, source_sha256=e.hashes.copy(),
             output_sha256={p.name:sha256(p) for p in out.iterdir() if p.name!='run.json'},
             all=summary(scores), forced_horizon=summary(forced) if forced else None,
             other=summary(rest) if rest else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('snapshot','terminal'),required=True)
    for name in ('inference','corpus','conditions','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Route-horizon audit takes empty CUDA visibility')
    for name in ('inference','corpus','conditions','output'):
        setattr(a,name,owned(getattr(a,name)))
    git=revision()
    hashes={path:sha256(ROOT/path) for path in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    r=dict(kind=KIND,status='running',mode=a.mode,scope='Diagnostic only; fixed original token outputs and static graph',
           inference=str(a.inference),git_revision=git,seed=42,split='validation',device='cpu',gpu_hours=0,
           test_dispatch_allowed=False,started_utc=started,source_code_sha256=hashes,
           counterfactual='Truncate original emissions at first graph-legal close, append close and EOS without model rerun',
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    try:
        execute(a,Evidence(),a.output,r)
        if any(sha256(ROOT/path)!=digest for path,digest in hashes.items()):
            raise ValueError('Route horizon audit source changed')
        r['status']='completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['ended_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
