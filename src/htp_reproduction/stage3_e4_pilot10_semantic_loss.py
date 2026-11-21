"""Paired E4 language, road-occurrence distillation and TRAIN-only weak losses."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .stage2_sft_core import answer_loss_from_hidden
from .stage3_e4_pilot10_student_inputs import LOSS_WEIGHTS
from .stage3_e4_start_pilot10_features import WIDTH
from .stage3_e4_start_pilot10_data import SEED


@dataclass(frozen=True)
class Supervision:
    """Road positions address the masked assistant prompt, never the answer."""

    prefix_lengths: torch.Tensor
    road_positions: torch.Tensor
    teacher_vectors: torch.Tensor | None = None
    weak_rows: torch.Tensor | None = None
    weak_classes: torch.Tensor | None = None


@dataclass(frozen=True)
class Denominators:
    """Totals over all microbatches in one optimizer update."""

    answer_tokens: int
    road_occurrences: int
    weak_trips: int


class SemanticHeads(nn.Module):
    def __init__(self, arm, hidden_size, classes):
        super().__init__()
        self.arm = arm
        self.weights = LOSS_WEIGHTS[arm]
        # Identical projection initialization in both distillation arms.
        # Creating inactive heads also keeps parameter layouts auditable.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.project = nn.Linear(hidden_size, WIDTH, bias=False)
            self.weak = nn.Linear(hidden_size, classes)
        self.project.requires_grad_(self.weights['distill'] > 0)
        self.weak.requires_grad_(self.weights['weak'] > 0)


def check_slots(hidden, supervision):
    prefix = supervision.prefix_lengths
    slots = supervision.road_positions
    if (hidden.ndim!=3 or prefix.shape!=(hidden.shape[0],) or prefix.dtype!=torch.long or slots.ndim!=2
            or slots.shape[1]!=2 or slots.dtype!=torch.long):
        raise ValueError('Expected prefix lengths and [batch, token] road slots')
    if (torch.any((prefix<=0)|(prefix>hidden.shape[1])) or
            torch.any((slots[:,0]<0)|(slots[:,0]>=len(prefix)))):
        raise ValueError('Road slot belongs to an invalid example')
    ids,widths = slots[:,0],slots[:,1]
    if torch.any((widths<0)|(widths>=prefix[ids])):
        raise ValueError('Only causal states in the public road prompt can be distilled')
    if len(slots)>1:
        ordinal = ids*hidden.shape[1]+widths
        if torch.any(ordinal[1:]<=ordinal[:-1]):
            raise ValueError('Road slots must preserve unique occurrence order')
    return ids,widths


def semantic_losses(hidden, heads, s, d):
    ids,widths = check_slots(hidden,s)
    road = hidden[ids,widths].float()
    weights = heads.weights
    target = s.teacher_vectors
    if not weights['distill']:
        if target is not None:
            raise ValueError('Baseline training does not accept teacher features')
        distill = hidden.new_zeros((),dtype=torch.float32)
    elif len(road):
        if target is None or target.shape!=(len(road),WIDTH) or not len(road)<=d.road_occurrences:
            raise ValueError('Exactly one teacher vector for each scored road slot is required')
        students = heads.project(road).float()
        distill = (1-F.cosine_similarity(students,target.detach().float(),dim=-1)).sum()/d.road_occurrences
    else:
        if target is not None and target.numel():
            raise ValueError('An understanding-only microbatch has no teacher targets')
        distill = hidden.new_zeros((),dtype=torch.float32)

    weak = hidden.new_zeros((),dtype=torch.float32)
    if not weights['weak']:
        if s.weak_rows is not None or s.weak_classes is not None:
            raise ValueError('Only the weak-supervision arm accepts type labels')
    elif len(road):
        rows,classes = s.weak_rows,s.weak_classes
        if (rows is None or classes is None or rows.shape!=classes.shape or rows.ndim!=1
                or rows.dtype!=torch.long or classes.dtype!=torch.long
                or not 0<len(rows)<=d.weak_trips or torch.any((rows<0)|(rows>=hidden.shape[0]))
                or torch.any((classes<0)|(classes>=heads.weak.out_features))):
            raise ValueError('Expected exact TRAIN weak trip rows and ontology')
        counts = torch.bincount(ids,minlength=hidden.shape[0])
        if not torch.equal(rows,torch.nonzero(counts,as_tuple=False).flatten()):
            raise ValueError('Only generation rows with scoped road states support the TRAIN weak head')
        sums = torch.zeros((hidden.shape[0],hidden.shape[-1]),dtype=torch.float32,device=hidden.device)
        sums.index_add_(0,ids,road)
        scores = heads.weak(sums[rows]/counts[rows,None]).float()
        weak = F.cross_entropy(scores,classes,reduction='sum')/d.weak_trips
    elif s.weak_rows is not None or s.weak_classes is not None:
        raise ValueError('An understanding-only microbatch cannot contain weak type targets')
    return distill,weak


def objectives(hidden, output_head, labels, heads, supervision, denominators):
    answer = answer_loss_from_hidden(hidden,output_head,labels,update_target_tokens=denominators.answer_tokens)
    distill,weak = semantic_losses(hidden,heads,supervision,denominators)
    total = answer+heads.weights['distill']*distill+heads.weights['weak']*weak
    return total, dict(answer=answer,distill=distill,weak=weak)
