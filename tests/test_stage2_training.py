import math

import pytest
import torch

from htp_reproduction.stage2_train import MicrobatchPolicy, micro_groups, weighted_micro_loss


def test_memory_partition_keeps_every_trip_once_and_each_batch_within_bounds():
    stats = [(3, 7, 20), (1, 200, 40), (39, 5, 80), (10, 9, 110)] * 129
    policy = MicrobatchPolicy()
    groups = micro_groups(stats, policy)
    assert sorted(i for group in groups for i in group) == list(range(len(stats)))
    assert all(policy.fits([stats[i] for i in group]) for group in groups)
    assert groups == micro_groups(stats, policy)


def test_impossible_resource_policy_fails_instead_of_dropping_trip():
    with pytest.raises(ValueError): micro_groups([(3, 20, 30)], MicrobatchPolicy(max_padded_points=1))


@pytest.mark.parametrize('virtual_ranks', [1, 2, 3, 4])
def test_unequal_point_and_block_accumulation_matches_whole_rank_objective_and_gradient(virtual_ranks):
    torch.manual_seed(42)
    # The two losses have DIFFERENT denominators; naive averaging micro means
    # would fail this deliberately uneven partition and its parameter gradient.
    p = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
    q = p.detach().clone().requires_grad_()
    accumulated, reference = p * 0, q * 0
    for rank in range(virtual_ranks):
        point_values = torch.randn(11 + rank, dtype=torch.float64)
        block_values = torch.randn(5 + rank, dtype=torch.float64)
        reference = reference + (((q * point_values - 2).square().mean()
            + (q * block_values + .3).square().mean()) / virtual_ranks)
        pcounts = [2, len(point_values) - 2]
        bcounts = [len(block_values) - 1, 1]
        a = b = 0
        for n, m in zip(pcounts, bcounts):
            out = dict(recon_loss=(p * point_values[a:a+n] - 2).square().mean(),
                quant_loss=(p * block_values[b:b+m] + .3).square().mean())
            accumulated = accumulated + weighted_micro_loss(out, n, m,
                len(point_values), len(block_values), virtual_ranks)
            a += n; b += m
    torch.testing.assert_close(accumulated, reference, atol=1e-12, rtol=1e-12)
    accumulated.backward(); reference.backward()
    torch.testing.assert_close(p.grad, q.grad, atol=1e-12, rtol=1e-12)


def test_full_population_tail_is_kept_with_correct_number_of_virtual_ranks():
    for n in [516534, 513770]:
        ranks = math.ceil(n / 512)
        represented = []
        for start in range(0, ranks, 4):
            group_count = min(4, ranks - start)
            represented.extend(min(512, n - 512 * rank) for rank in range(start, start + group_count))
        assert sum(represented) == n
        assert min(represented) > 0
        assert math.ceil(ranks / 4) == math.ceil(n / 2048)


def test_invalid_denominators_rejected():
    with pytest.raises(ValueError): weighted_micro_loss({}, 0, 1, 2, 3, 4)
    with pytest.raises(ValueError): weighted_micro_loss({}, 3, 1, 2, 3, 4)
