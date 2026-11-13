from copy import deepcopy
import json

import pytest
import torch
from peft import PeftModel
from transformers import Qwen3Config,Qwen3ForCausalLM

from htp_reproduction.stage2_sft_core import (adapter_state,answer_loss,answer_loss_from_hidden,
    attach_adapters,make_optimizer,restore_checkpoint,save_checkpoint,train_update)
from htp_reproduction.stage2_text import TaskCollator


def tiny(*,dropout=0.,checkpointing=False):
    torch.manual_seed(12345)
    config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
        tie_word_embeddings=True,attention_dropout=0.)
    config._attn_implementation='sdpa'
    return attach_adapters(Qwen3ForCausalLM(config),list(range(32,40)),dropout=dropout,checkpointing=checkpointing)


def examples():
    return [dict(input_ids=[1,7,8,32,34,2],attention_mask=[1]*6,labels=[-100]*3+[32,34,2]),
        dict(input_ids=[1,5,6,9,10,33,35,36,2],attention_mask=[1]*9,labels=[-100]*5+[33,35,36,2]),
        dict(input_ids=[1,15,2],attention_mask=[1]*3,labels=[-100]*2+[2])]


@pytest.mark.parametrize('checkpointing',[False,True])
def test_sparse_head_loss_and_all_trainable_gradients_match_full_hf(checkpointing):
    dense=tiny(checkpointing=checkpointing);sparse=deepcopy(dense);batch=TaskCollator(2)(examples());count=int((batch['labels']!=-100).sum())
    dense.train();sparse.train();reference=dense(**batch,use_cache=False).loss;reference.backward()
    actual=answer_loss(sparse,batch,update_target_tokens=count);actual.backward()
    torch.testing.assert_close(actual,reference,rtol=2e-5,atol=2e-6)
    for (name,a),(other,b) in zip(dense.named_parameters(),sparse.named_parameters(),strict=True):
        assert name==other and a.requires_grad==b.requires_grad
        if a.requires_grad:
            assert a.grad is not None and b.grad is not None
            torch.testing.assert_close(a.grad,b.grad,rtol=2e-4,atol=2e-6)
        else:assert a.grad is None and b.grad is None


def test_unequal_microbatch_targets_use_one_token_weighted_denominator():
    dense=tiny();sparse=deepcopy(dense);rows=examples();collator=TaskCollator(2)
    batch=collator(rows);reference=dense(**batch).loss;reference.backward()
    count=sum(sum(x!=-100 for x in row['labels']) for row in rows);total=0.
    for micro in [rows[:2],rows[2:]]:
        loss=answer_loss(sparse,collator(micro),update_target_tokens=count);loss.backward();total+=float(loss.detach())
    assert total==pytest.approx(float(reference),rel=2e-5,abs=2e-6)
    for (_,a),(_,b) in zip(dense.named_parameters(),sparse.named_parameters(),strict=True):
        if a.requires_grad:torch.testing.assert_close(a.grad,b.grad,rtol=2e-4,atol=2e-6)


def test_only_supervised_positions_enter_head_but_prefix_gradient_is_preserved():
    hidden=torch.randn(2,7,4,requires_grad=True);head=torch.nn.Linear(4,8);labels=torch.full((2,7),-100,dtype=torch.long)
    labels[0,4:]=torch.tensor([1,2,3]);labels[1,6]=4;shapes=[]
    hook=head.register_forward_pre_hook(lambda module,args:shapes.append(tuple(args[0].shape)))
    loss=answer_loss_from_hidden(hidden,head,labels,update_target_tokens=4);loss.backward();hook.remove()
    assert shapes==[(4,4)] and hidden.grad[0,3].abs().sum()>0
    assert hidden.grad[:,6].abs().sum()==0


@pytest.mark.parametrize('bad',[0,2,True,3.0])
def test_wrong_update_denominator_rejected(bad):
    labels=torch.tensor([[-100,1,2,3]])
    with pytest.raises(ValueError):answer_loss_from_hidden(torch.randn(1,4,4),torch.nn.Linear(4,8),labels,update_target_tokens=bad)


def test_checkpoint_restores_optimizer_scheduler_rng_and_next_update(tmp_path):
    model=tiny(dropout=.05,checkpointing=True);optimizer,scheduler=make_optimizer(model,20);collator=TaskCollator(2)
    initial=adapter_state(model);first=train_update(model,optimizer,scheduler,examples(),collator,'cpu',autocast_bf16=False)
    contract={'data':'exact-manifest','seed':42};path=tmp_path/'checkpoint1'
    save_checkpoint(path,model,optimizer,scheduler,contract=contract,progress={'step':1})
    expected=train_update(model,optimizer,scheduler,examples(),collator,'cpu',autocast_bf16=False);expected_state=adapter_state(model)
    restored=tiny(dropout=.05,checkpointing=True);new_opt,new_sched=make_optimizer(restored,20)
    assert restore_checkpoint(path,restored,new_opt,new_sched,contract=contract)=={'step':1}
    actual=train_update(restored,new_opt,new_sched,examples(),collator,'cpu',autocast_bf16=False)
    assert actual==expected
    for k,v in adapter_state(restored).items():torch.testing.assert_close(v,expected_state[k],rtol=0,atol=0)
    assert any(not torch.equal(initial[k],expected_state[k]) for k in initial if 'trainable_tokens_delta' in k)
    assert first['samples']==3 and first['microbatches']==2 and first['supervised_tokens']==8
    with pytest.raises(FileExistsError):save_checkpoint(path,restored,new_opt,new_sched,contract=contract,progress={'step':2})
    with pytest.raises(ValueError):restore_checkpoint(path,restored,new_opt,new_sched,contract={'data':'changed','seed':42})
    (path/'state.pt').write_bytes((path/'state.pt').read_bytes()+b'changed')
    with pytest.raises(ValueError):restore_checkpoint(path,restored,new_opt,new_sched,contract=contract)


def test_final_adapter_without_frozen_embeddings_reloads_exact_eval_logits(tmp_path):
    model=tiny();opt,sched=make_optimizer(model,20)
    for _ in range(2):train_update(model,opt,sched,examples(),TaskCollator(2),'cpu',autocast_bf16=False)
    path=tmp_path/'adapter';model.save_pretrained(path,safe_serialization=True,save_embedding_layers=False)
    state=adapter_state(model)
    assert all('lora_' in k or 'trainable_tokens_delta' in k for k in state)
    torch.manual_seed(12345);base=Qwen3ForCausalLM(deepcopy(model.config))
    restored=PeftModel.from_pretrained(base,path,is_trainable=False)
    model.eval();restored.eval();batch=TaskCollator(2)(examples())
    with torch.no_grad():
        torch.testing.assert_close(restored(**batch).logits,model(**batch).logits,rtol=0,atol=0)
