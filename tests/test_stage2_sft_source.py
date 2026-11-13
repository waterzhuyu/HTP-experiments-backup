from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from htp_reproduction.stage2_sft_core import CONFIG,adapter_state,attach_adapters
from htp_reproduction.stage2_sft_run import index_digest,update_budget
from htp_reproduction.stage2_sft_source import (SftSource,finite_adapter,load_adapter_exact,
    terminal_sft_record,training_payload,verify_step_stream)


def stream_fixture():
    n=131;targets=np.arange(n)%7+1;steps=[];epochs=[];rates=[0.,.0005,.0004,.0003,.0002,.0001]
    for epoch in range(2):
        g=torch.Generator();g.manual_seed(42+epoch);order=torch.randperm(n,generator=g).tolist();weighted=0.;tokens=0
        for offset in range(0,n,64):
            indices=order[offset:offset+64];number=len(steps)+1;count=int(targets[indices].sum());loss=number/10
            steps.append(dict(global_step=number,epoch=epoch+1,epoch_samples=min(offset+64,n),samples=len(indices),
                microbatches=(len(indices)+1)//2,supervised_tokens=count,index_sha256=index_digest(indices),
                loss=loss,seconds=1.,gradient_norm=.1,learning_rate=rates[number-1]))
            weighted+=loss*count;tokens+=count
        epochs.append(dict(epoch=epoch+1,samples=n,unique_rows=n,supervised_tokens=tokens,
            index_order_sha256=index_digest(order),mean_target_token_loss=weighted/tokens,seconds=3.))
    return targets,steps,epochs


def test_both_full_epoch_journals_validate_actual_tail_and_target_denominators():
    targets,steps,epochs=stream_fixture();v=verify_step_stream(steps,targets,epochs)
    assert v['verified_updates']==6 and v['full_sample_visits']==262
    assert steps[2]['samples']==3 and steps[5]['samples']==3
    assert v['checkpoint_progress']['epoch_002']['global_step']==6


@pytest.mark.parametrize('change',[
    lambda s:s.pop(),lambda s:s.append(deepcopy(s[-1])),lambda s:s[2].update(samples=64),
    lambda s:s[1].update(supervised_tokens=s[1]['supervised_tokens']+1),
    lambda s:s[3].update(index_sha256=s[0]['index_sha256']),
    lambda s:s[3].update(learning_rate=.0005),lambda s:s[4].update(loss=float('nan'))])
def test_wrong_coverage_normalizer_schedule_or_finite_metrics_rejected(change):
    targets,steps,epochs=stream_fixture();change(steps)
    with pytest.raises(ValueError):verify_step_stream(steps,targets,epochs)


def test_epoch_accounting_and_full_vs_engineering_are_not_interchangeable(tmp_path):
    targets,steps,epochs=stream_fixture();epochs[1]['supervised_tokens']-=1
    with pytest.raises(ValueError):verify_step_stream(steps,targets,epochs)
    record=dict(kind='stage2_full_task_sft',status='completed',mode='full',seed=42,full_training_completed=True,
        engineering_only=False,completed_epochs=2,full_train_rows=131,optimizer_steps=6,config=deepcopy(CONFIG),
        budget=update_budget(131),git_revision='test',variant='E3-a',task='given_route',engineering_gate={'passed':True})
    terminal_sft_record(record,train_rows=131)
    for key,value in [('engineering_only',True),('optimizer_steps',2),('mode','engineering'),('seed',7)]:
        wrong=dict(record);wrong[key]=value
        with pytest.raises(ValueError):terminal_sft_record(wrong,train_rows=131)
    (tmp_path/'run.json').write_text(json.dumps(dict(city='chengdu',kind='stage2_task_sft_engineering',status='completed')))
    with pytest.raises(ValueError,match='Complete'):SftSource(tmp_path)


def payload_fixture():
    adapter={'layer.lora_A.weight':torch.ones(2,2),'embed.trainable_tokens_delta':torch.ones(3,2)}
    progress={'global_step':6,'epoch':2,'epoch_samples':0,'epoch_order_sha256':'expected'}
    state=dict(adapter=deepcopy(adapter),progress=progress,
        optimizer={'param_groups':[{'params':[0,1],'lr':0.}],
            'state':{i:{'step':torch.tensor(6.),'exp_avg':torch.ones(2),'exp_avg_sq':torch.ones(2)} for i in [0,1]}},
        scheduler={'last_epoch':6,'_last_lr':[0.]},python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),cuda_rng=[torch.ones(16,dtype=torch.uint8)])
    return state,progress,adapter


def test_final_checkpoint_must_equal_export_and_have_complete_optimizer_rng():
    state,progress,adapter=payload_fixture();training_payload(state,progress=progress,adapter=adapter,trainable_tensors=2)
    wrong=deepcopy(state);wrong['adapter']['layer.lora_A.weight'][0,0]+=1
    with pytest.raises(ValueError,match='exported'):training_payload(wrong,progress=progress,adapter=adapter,trainable_tensors=2)
    wrong=deepcopy(state);wrong['optimizer']['state'][1]['step']=torch.tensor(5.)
    with pytest.raises(ValueError,match='count'):training_payload(wrong,progress=progress,adapter=adapter,trainable_tensors=2)
    wrong=deepcopy(state);wrong['optimizer']['state'][1]['exp_avg_sq'][0]=-1
    with pytest.raises(ValueError,match='Negative'):training_payload(wrong,progress=progress,adapter=adapter,trainable_tensors=2)


@pytest.mark.parametrize('base_dtype',[torch.float32,torch.bfloat16])
def test_exact_adapter_load_preserves_fp32_values_and_eval_logits(base_dtype):
    torch.manual_seed(345)
    config=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    base=Qwen3ForCausalLM(config).to(dtype=base_dtype);copy=deepcopy(base)
    original=attach_adapters(base,list(range(32,40)),checkpointing=False)
    with torch.no_grad():
        for n,p in original.named_parameters():
            if p.requires_grad:p.add_(torch.randn_like(p)*.00013)
    state=adapter_state(original);fresh=attach_adapters(copy,list(range(32,40)),checkpointing=True)
    original_keys=set(state)
    restored=load_adapter_exact(fresh,state);original.eval();ids=torch.tensor([[1,32,7,34,2]])
    assert set(state)==original_keys
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=base_dtype==torch.bfloat16):
        actual=restored(input_ids=ids,use_cache=True)
        expected=original(input_ids=ids,use_cache=True)
    torch.testing.assert_close(actual.logits,expected.logits,rtol=0,atol=0)
    assert actual.past_key_values.get_seq_length()==5 and not restored.is_gradient_checkpointing
    assert not any(p.requires_grad for p in restored.parameters())
    assert all(torch.equal(state[k],v) for k,v in adapter_state(restored).items())
    wrong=deepcopy(state);first=next(iter(wrong));wrong[first]=wrong[first].bfloat16()
    with pytest.raises(ValueError,match='FP32'):finite_adapter(wrong)
