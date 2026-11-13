from copy import deepcopy

import pytest
import torch

from htp_reproduction.stage2_inference_inputs import destination_ranking,prefix_batch


def test_inference_is_invariant_to_changed_future_answer_and_left_pads():
    rows=[dict(traj_id=7,input_ids=[1,2,3,8,9],prefix_tokens=3,target_tokens=2),
        dict(traj_id=8,input_ids=[1,4,7],prefix_tokens=2,target_tokens=1)]
    options=dict(pad_token_id=0,vocabulary_size=20,context_capacity=32,reserved_output_tokens=10)
    a=prefix_batch(rows,**options);other=deepcopy(rows)
    other[0].update(input_ids=[1,2,3,11,12,13,14],target_tokens=4)
    other[1].update(input_ids=[1,4,15,16],target_tokens=2)
    b=prefix_batch(other,**options)
    assert a['traj_ids']==b['traj_ids']==[7,8] and a['prefix_lengths']==[3,2]
    assert a['input_ids'].tolist()==[[1,2,3],[0,1,4]] and a['attention_mask'].tolist()==[[1,1,1],[0,1,1]]
    assert a['position_ids'].tolist()==[[0,1,2],[0,0,1]]
    assert torch.equal(a['input_ids'],b['input_ids']) and torch.equal(a['attention_mask'],b['attention_mask'])
    with pytest.raises(ValueError,match='no truncation'):prefix_batch(rows,**dict(options,context_capacity=12))
    repeated=deepcopy(rows);repeated[1]['traj_id']=7
    with pytest.raises(ValueError):prefix_batch(repeated,**options)


def test_full_road_ranking_preserves_ties_and_nonroad_probability_mass():
    logits=torch.tensor([[10.,1.,5.,5.,5.,5.,5.,5.],[0.,1.,3.,2.,1.,0.,-1.,4.]])
    r=destination_ranking(logits,[2,3,4,5,6,7])
    assert r['top_road_ids'][0]==[0,1,2,3,4] and r['top_road_ids'][1]==[5,0,1,2,3]
    assert r['unconstrained_top1_is_road']==[False,True]
    assert 0<r['road_probability_mass'][0]<.1
    assert r['conditional_road_log_probs'][0]==pytest.approx([-torch.log(torch.tensor(6.)).item()]*5)
    with pytest.raises(ValueError):destination_ranking(logits,[2,2])
    logits[0,0]=float('nan')
    with pytest.raises(ValueError):destination_ranking(logits,[2,3])
