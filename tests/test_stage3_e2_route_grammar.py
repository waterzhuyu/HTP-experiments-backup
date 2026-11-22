from types import SimpleNamespace

from htp_reproduction.stage3_e2_pilot10_route_corpus import alphabet
from htp_reproduction.stage3_e2_route_grammar import RouteAlphabet


def small_tokenizer(representation):
    ids = {text: offset for offset, text in enumerate(alphabet(representation, 5), start=1)}
    return SimpleNamespace(eos_token_id=0,
                           convert_tokens_to_ids=lambda v: [ids[x] for x in v] if isinstance(v, list) else ids[v])


def test_factor_graph_retains_ambiguity_to_lift_only_feasible_full_path():
    factors = [(0,0,0,0), (1,0,0,0), (1,0,0,0), (0,2,0,0), (0,3,0,0)]
    a = RouteAlphabet(small_tokenizer('factors'), 'factors', factors, [{1,2}, {4}, {3}, set(), set()])
    state = a.request(0, 3, 3)
    tokens = []
    for value in (a.open, *a.blocks[0], *a.blocks[1], *a.blocks[3], a.close, a.eos):
        assert value in state.allowed(tokens)
        if value == a.close:
            assert state.allowed(tokens) == [a.close]
        tokens.append(value)
    assert a.decode(tokens, 0, 3) == [0,2,3]
    assert a.decode(tokens[:-1], 0, 3) is None


def test_raw_grammar_comparator_keeps_illegal_routes_visible():
    factors = [(0,0,0,0)] * 5
    a = RouteAlphabet(small_tokenizer('raw'), 'raw', factors, [{1}, {2}, set(), {2}, set()])
    baseline = a.request(0, 2, 3, constrain=False)
    tokens = [a.open, *a.blocks[3], *a.blocks[1], *a.blocks[2], a.close, a.eos]
    for i, token in enumerate(tokens):
        assert token in baseline.allowed(tokens[:i])
    assert a.decode(tokens, 0, 2) == [3,1,2]
    strict = a.request(0, 2, 3)
    assert strict.allowed([a.open]) == list(a.blocks[0])
    assert strict.allowed([a.open, *a.blocks[0]]) == list(a.blocks[1])


def test_unreachable_within_cap_has_no_valid_fake_answer():
    factors = [(0,0,0,0)] * 5
    a = RouteAlphabet(small_tokenizer('raw'), 'raw', factors, [{1}, {2}, set(), set(), set()])
    s = a.request(0, 2, 2)
    assert s.allowed([a.open]) == [a.eos]
    assert a.decode([a.open,a.eos],0,2) is None
