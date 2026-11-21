"""Keep the style comparison paired across sampling and score failures."""

import numpy as np
import pytest
import torch

from htp_reproduction.stage3_e_style_pilot10_infer import PerRequestSampler, categorical_choice
from htp_reproduction.stage3_e_style_pilot10_score import diversity


def test_nucleus_retains_boundary_and_selects_from_renormalized_mass():
    logits = torch.log(torch.tensor([[.6, .3, .1]]).repeat(5, 1))
    quantiles = torch.tensor([0., .6, 2/3-.001, 2/3+.001, .999])
    chosen = categorical_choice(logits, quantiles, temperature=1., top_k=3, top_p=.8)
    assert chosen.flatten().tolist() == [0, 0, 0, 1, 1]


def test_random_stream_follows_request_under_batch_reordering():
    seeds = [42, 110, 231]
    prompt = torch.ones(3, 8, dtype=torch.long)
    scores = torch.arange(64).float().repeat(3, 1) / 10
    reference = PerRequestSampler(seeds, 4, 8, 'cpu')
    order = [1, 2, 0]
    permuted = PerRequestSampler([seeds[i] for i in order], 4, 8, 'cpu')
    for step in range(4):
        ids = torch.nn.functional.pad(prompt, (0, step), value=1)
        expected = reference(ids, scores).argmax(dim=-1)
        assert torch.equal(permuted(ids[order], scores[order]).argmax(dim=-1), expected[order])


def test_failed_replicas_remain_in_pair_denominator_and_quality_gate():
    neutral = np.ones((3, 4, 4))
    style = np.ones_like(neutral)
    neutral[:, 1] *= 2
    style[:, 1] *= 3
    groups = np.arange(3)
    good = diversity(neutral, style, groups, np.ones(4))
    assert good['neutral_diversity'] == pytest.approx(.5)
    assert good['style_diversity'] == pytest.approx(1.)
    assert good['passed'] is True

    style[0, 0] = np.nan
    partial = diversity(neutral, style, groups, np.ones(4))
    assert partial['pairs_requested'] == 18
    assert partial['common_complete_pairs'] == 15
    assert partial['style_pair_coverage'] == pytest.approx(15/18)
    assert partial['style_diversity'] == pytest.approx(16/18)
    assert partial['passed'] is False
