import pytest
import torch
from torch import nn

from htp_reproduction.stage3_e4_pilot10_semantic_loss import (
    Denominators, SemanticHeads, Supervision, objectives, semantic_losses,
)


def material():
    generator = torch.Generator().manual_seed(155)
    inputs = torch.randn(2,5,12,generator=generator).requires_grad_()
    labels = torch.tensor([[-100,-100,-100,8,7],[-100,-100,4,7,3]])
    source = torch.randn(3,256,generator=generator).requires_grad_()
    slots = torch.tensor([[0,0],[0,1],[1,1]])
    return inputs,labels,source,slots


def test_auxiliary_losses_match_complete_update_extents():
    inputs,labels,source,slots = material()
    heads = SemanticHeads('distill_weak',12,3)
    output = nn.Linear(12,9)
    d = Denominators(5,3,2)
    merged,both = objectives(inputs,output,labels,heads,
        Supervision(torch.tensor([3,2]),slots,source,torch.tensor([0,1]),torch.tensor([0,2])),d)
    first,t1 = objectives(inputs[:1],output,labels[:1],heads,
        Supervision(torch.tensor([3]),slots[:2],source[:2],torch.tensor([0]),torch.tensor([0])),d)
    second,t2 = objectives(inputs[1:],output,labels[1:],heads,
        Supervision(torch.tensor([2]),torch.tensor([[0,1]]),source[2:],torch.tensor([0]),torch.tensor([2])),d)
    torch.testing.assert_close(merged,first+second)
    for key in both:
        torch.testing.assert_close(both[key],t1[key]+t2[key])
    merged.backward()
    assert heads.project.weight.grad is not None
    assert heads.weak.weight.grad is not None
    assert source.grad is None


def test_prefix_boundary_and_weak_role_are_enforced():
    hidden,_,source,slots = material()
    d = Denominators(5,3,2)
    corrupted = Supervision(torch.tensor([3,1]),slots,source)
    with pytest.raises(ValueError,match='public road prompt'):
        semantic_losses(hidden,SemanticHeads('distill',12,3),corrupted,d)
    contaminating = Supervision(torch.tensor([3,2]),slots,source,torch.tensor([0,1]),torch.tensor([0,2]))
    with pytest.raises(ValueError,match='Only the weak-supervision arm'):
        semantic_losses(hidden,SemanticHeads('distill',12,3),contaminating,d)
    with pytest.raises(ValueError,match='Baseline training does not accept teacher'):
        semantic_losses(hidden,SemanticHeads('baseline',12,3),contaminating,d)


def test_no_content_targets_in_understanding_only_microbatch():
    hidden,labels,_,_ = material()
    heads = SemanticHeads('distill_weak',12,3)
    fit,terms = objectives(hidden,nn.Linear(12,9),labels,heads,
        Supervision(torch.tensor([3,2]),torch.empty((0,2),dtype=torch.long)),Denominators(5,0,0))
    assert fit.equal(terms['answer']) and terms['distill']==0 and terms['weak']==0
