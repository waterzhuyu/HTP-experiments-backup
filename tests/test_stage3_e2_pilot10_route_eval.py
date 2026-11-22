from types import SimpleNamespace

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from htp_reproduction.stage3_e2_pilot10_route_corpus import alphabet
from htp_reproduction.stage3_e2_pilot10_route_eval import generate_batch, outcome_metrics
from htp_reproduction.stage3_e2_route_grammar import RouteAlphabet


def test_qwen_generation_respects_real_mask_callback_with_different_eos_lengths():
    tokens = {token: i for i, token in enumerate(alphabet('raw', 4), start=1)}
    tokenizer = SimpleNamespace(
        eos_token_id=0,
        convert_tokens_to_ids=lambda token: [tokens[x] for x in token] if isinstance(token, list) else tokens[token])
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=24, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=32, eos_token_id=0, pad_token_id=0))
    model.eval()
    grammar = RouteAlphabet(tokenizer, 'raw', [(0, 0, 0, 0)]*4, [{1}, {2}, {3}, set()])
    batch = [(10, 0, 2, [11, 12, 13]), (42, 1, 1, [14, 15]), (33, 2, 0, [16, 17])]
    emitted = generate_batch(model, grammar, batch, True, torch.device('cpu'), horizon=4)
    assert [grammar.decode(x['generated_token_ids'], a, b) for x, (_, a, b, _) in zip(emitted, batch)] == [
        [0, 1, 2], [1], None]
    assert all(x['stopped_on_eos'] and not x['hit_generation_cap'] for x in emitted)
    assert [x['generated_tokens'] for x in emitted] == [6, 4, 2]


def test_e2_scoring_keeps_invalid_routes_and_labels_for_full_val_denominator():
    ctx = SimpleNamespace(graph=[{1}, set(), set()], lengths=np.array([1., 1., 2.]),
                          road_support=np.array([True, True, False]))
    exact = outcome_metrics(dict(route=[0,1], origin=0, destination=1), [0,1], ctx)
    wrong = outcome_metrics(dict(route=[2], origin=0, destination=1), [0,1], ctx)
    absent = outcome_metrics(dict(route=None, origin=0, destination=1), [0,1], ctx)
    assert exact['exact'] == exact['topology'] == exact['valid_route'] == 1
    assert wrong['reached'] == 1 and wrong['topology'] == wrong['endpoints'] == 0
    assert absent['reached'] == 0 and absent['road_f1'] == 0 and absent['metres_mae'] is None


def test_static_graph_symlink_uses_resolved_receipt_key(tmp_path):
    from htp_reproduction.common import sha256
    from htp_reproduction.h1_sources import Evidence
    from htp_reproduction.stage3_e2_pilot10_route_eval import pinned_source

    original = tmp_path / 'edge_info.csv'
    original.write_text('length,bearing\n100,90\n')
    alias = tmp_path / 'edge_view.csv'
    alias.symlink_to(original)
    e = Evidence()
    digest = sha256(original)
    assert pinned_source(alias, {'source_sha256': {str(original): digest}}, e) == original
    assert e.hashes == {str(original): digest}
