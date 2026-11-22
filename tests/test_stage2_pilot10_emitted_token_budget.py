from types import SimpleNamespace

import pytest

from htp_reproduction.stage2_pilot10_emitted_token_budget import at_budget, equal_share


def test_pool_exhausts_equal_share_even_with_early_stops():
    lengths = [1, 10, 6, 10]
    ids = [9, 30, 41, 57]
    allocated = equal_share(lengths, 17, ids).tolist()
    assert allocated[0] == 1
    assert sum(allocated) == 17
    assert sorted(allocated[1:]) == [5, 5, 6]
    assert equal_share(lengths, sum(lengths), ids).tolist() == lengths
    reversed_allocation = equal_share(lengths[::-1], 17, ids[::-1]).tolist()
    assert reversed_allocation[::-1] == allocated


@pytest.mark.parametrize('budget', [1, 7])
def test_pool_rejects_infeasible_budget(budget):
    with pytest.raises(ValueError):
        equal_share([2, 4], budget, [1, 2])


def test_capped_prefix_does_not_inherit_eos():
    raw = SimpleNamespace(
        record={'generation_config': {'eos_token_id': [9], 'pad_token_id': 0}},
        tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: ':'.join(map(str, ids))))
    row = {'traj_id': 12, 'generated_token_ids': [1, 5, 9], 'generated_tokens': 3,
           'stopped_on_eos': True, 'hit_generation_cap': False, 'stop_token_id': 9,
           'given_route': [82], 'answer_text': '1:5'}
    assert at_budget(row, 3, raw) is row
    clipped = at_budget(row, 2, raw)
    assert clipped['generated_token_ids'] == [1, 5]
    assert clipped['hit_generation_cap'] is True
    assert clipped['stopped_on_eos'] is False
    assert clipped['stop_token_id'] is None
    assert clipped['given_route'] == row['given_route']
    assert row['stopped_on_eos'] is True
