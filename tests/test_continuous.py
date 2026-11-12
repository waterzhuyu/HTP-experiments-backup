import numpy as np
import pytest
import torch
from hierarchical_tokenizer.continuous_input import residual_views,fit_normalization,normalized_vectors,pattern_positions,make_projector,continuous_forward


def test_residual_views_and_shared_train_only_normalization():
    z=torch.arange(128,dtype=torch.float32).reshape(2,64)/100
    books=[torch.full_like(z,.1*(i+1)) for i in range(4)]
    q,r=residual_views(z,books)
    torch.testing.assert_close(r[:,0],z)
    torch.testing.assert_close(r[:,3],z-sum(books[:3]))
    f=dict(quantized=q.numpy(),residual=r.numpy())
    norm=fit_normalization([f]);expected=np.concatenate([f['quantized'],f['residual']],axis=0)
    np.testing.assert_allclose(norm['mean'],expected.mean(0),atol=1e-7)
    both=torch.cat([normalized_vectors(f,norm,'quantized').reshape(2,4,64),normalized_vectors(f,norm,'residual').reshape(2,4,64)])
    torch.testing.assert_close(both.mean(0),torch.zeros(4,64),atol=2e-6,rtol=0)
    torch.testing.assert_close((both**2).mean((0,2)),torch.ones(4),atol=2e-6,rtol=0)


def test_pattern_alignment_and_supervised_answer_guard():
    ids={f'<{p}_0>':10+i for i,p in enumerate('abcd')};codes=np.zeros((2,4),dtype=int)
    x=torch.tensor([[2,10,11,12,13,4,10,11,12,13,5]])
    labels=torch.full_like(x,-100);labels[0,-1]=5
    positions=pattern_positions(x,labels,ids,codes,list('abcd'))
    assert positions.tolist()==[1,2,3,4,6,7,8,9]
    labels[0,1]=10
    with pytest.raises(ValueError,match='supervised'):pattern_positions(x,labels,ids,codes,list('abcd'))
    with pytest.raises(ValueError,match='align'):pattern_positions(x,None,ids,codes[:1],list('abcd'))


def test_continuous_input_only_changes_pattern_and_updates_projector():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from hierarchical_tokenizer.language_model import attach_lora,resize_and_initialize
    torch.set_num_threads(2);torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    base=Qwen3ForCausalLM(cfg).to(torch.bfloat16);resize_and_initialize(base,40,list(range(24,40)))
    model=attach_lora(base,list(range(24,40)))
    before=torch.random.get_rng_state().clone();model.add_module('continuous_projector',make_projector(32))
    assert torch.equal(before,torch.random.get_rng_state())
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    ids={f'<{p}_0>':24+i for i,p in enumerate('abcd')}
    x=torch.tensor([[3,24,25,26,27,4,5]])
    batch=dict(input_ids=x,attention_mask=torch.ones_like(x),labels=torch.tensor([[-100]*5+[4,5]]))
    feature=dict(codes=np.zeros((1,4),dtype=int),quantized=np.ones((1,4,64),dtype=np.float32),residual=np.full((1,4,64),2.,dtype=np.float32))
    norm=dict(mean=np.zeros((4,64),dtype=np.float32),rms=np.ones(4,dtype=np.float32))
    # Intercept the base input to verify exact replacement, preserving all other positions.
    captured=[]
    hook=model.register_forward_pre_hook(lambda m,args,kwargs:captured.append(kwargs['inputs_embeds'].detach().clone()),with_kwargs=True)
    expected=model.get_input_embeddings()(x).detach().clone()
    out=continuous_forward(model,batch,feature,norm,'residual',ids,list('abcd'));out.loss.backward();hook.remove()
    torch.testing.assert_close(captured[0][:,[0,5,6]],expected[:,[0,5,6]])
    assert not torch.equal(captured[0][:,1:5],expected[:,1:5])
    assert model.continuous_projector.weight.grad.abs().sum()>0
    assert model.get_input_embeddings().original_module.weight.grad is None
