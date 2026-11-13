import pytest
import torch
from htp_reproduction.common import load_upstream
from htp_reproduction.memory_check import TrainingMaximumPadder

load_upstream()
from stage2_main import CustomDataCollator


class Tokenizer:
    pad_token_id=0
    def encode(self,text,add_special_tokens=False):return [1,2]


def test_memory_padding_preserves_valid_tokens_masks_and_loss_denominator():
    original=CustomDataCollator(Tokenizer())
    features=[dict(input_ids=[7,1,2,8],attention_mask=[1]*4),
              dict(input_ids=[7,1,2,9,10],attention_mask=[1]*5)]
    before=original(features);after=TrainingMaximumPadder(original,9)(features)
    for key in before:assert torch.equal(after[key][:,:5],before[key])
    assert torch.all(after['attention_mask'][:,5:]==0)
    assert torch.all(after['labels'][:,5:]==-100)
    assert torch.all(after['input_ids'][:,5:]==0)
    assert (before['labels']!=-100).sum()==(after['labels']!=-100).sum()
    with pytest.raises(ValueError):TrainingMaximumPadder(original,3)(features)
