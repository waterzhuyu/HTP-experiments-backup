from copy import deepcopy
import json
import random
import numpy as np
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from htp_reproduction.audit_pilot10_sft_replay import inspect_loaded_state,equal_tree
from htp_reproduction.stage2_sft_core import (attach_adapters,adapter_state,make_optimizer,
    save_checkpoint,restore_checkpoint,train_update)
from htp_reproduction.stage2_text import TaskCollator


def tiny(dtype):
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
        tie_word_embeddings=True,attention_dropout=0.)
    cfg._attn_implementation='sdpa'
    return attach_adapters(Qwen3ForCausalLM(cfg).to(dtype),list(range(32,40)),dropout=.05,checkpointing=True)


def rows():
    return [dict(input_ids=[1,7,8,32,34,2],attention_mask=[1]*6,labels=[-100]*3+[32,34,2]),
        dict(input_ids=[1,5,6,9,10,33,35,36,2],attention_mask=[1]*9,labels=[-100]*5+[33,35,36,2]),
        dict(input_ids=[1,15,2],attention_mask=[1]*3,labels=[-100]*2+[2])]


def checkpoint(tmp_path,dtype):
    model=tiny(dtype);opt,sched=make_optimizer(model,1616)
    train_update(model,opt,sched,rows(),TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16)
    p=tmp_path/'ck';save_checkpoint(p,model,opt,sched,contract={'source':'synthetic'},progress={'global_step':1,'mode':'engineering'})
    return model,opt,sched,p,torch.load(p/'state.pt',map_location='cpu',weights_only=False)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cpu_exact_inspection_and_replay_at_production_warmup_budget(tmp_path,dtype):
    model,opt,sched,path,state=checkpoint(tmp_path,dtype)
    expected=train_update(model,opt,sched,rows(),TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16)
    expected_state=adapter_state(model)
    original_keys=set(state['adapter']);report=inspect_loaded_state(tiny(dtype),state,1616)
    assert set(state['adapter'])==original_keys
    assert report['adapter_all_exact'] and report['optimizer_all_exact'] and report['scheduler_all_exact']
    assert report['forward_calls']==report['optimizer_updates']==0
    restored=tiny(dtype);newopt,newsched=make_optimizer(restored,1616)
    restore_checkpoint(path,restored,newopt,newsched,contract={'source':'synthetic'})
    actual=train_update(restored,newopt,newsched,rows(),TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16)
    assert actual==expected
    assert equal_tree(adapter_state(restored),expected_state)


@pytest.mark.parametrize('bad',['adapter_dtype','adapter_nan','slot_shape','step','cuda_rng'])
def test_corrupt_state_rejected(tmp_path,bad):
    _,_,_,_,s=checkpoint(tmp_path,torch.float32)
    key=next(iter(s['adapter']));slot=next(iter(s['optimizer']['state'].values()))
    if bad=='adapter_dtype':s['adapter'][key]=s['adapter'][key].bfloat16()
    if bad=='adapter_nan':s['adapter'][key].view(-1)[0]=float('nan')
    if bad=='slot_shape':slot['exp_avg']=torch.zeros(1)
    if bad=='step':slot['step'].fill_(2)
    if bad=='cuda_rng':s['cuda_rng']=[torch.zeros(10)]
    with pytest.raises(ValueError):inspect_loaded_state(tiny(torch.float32),s,1616)


def test_opaque_cuda_rng_can_only_be_structurally_inspected(tmp_path):
    _,_,_,_,s=checkpoint(tmp_path,torch.float32);s['cuda_rng']=[torch.arange(50,dtype=torch.uint8)]
    result=inspect_loaded_state(tiny(torch.float32),s,1616)
    assert result['cuda_rng_vectors']==1 and result['cuda_rng_byte_lengths']==[50]
    assert result['cuda_rng_restored'] is False
