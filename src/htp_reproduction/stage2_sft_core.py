"""Controlled E3 SFT: exact answer-only logits, adapter setup and checkpoints."""
import json
import math
from pathlib import Path
import random

import numpy as np
from peft import LoraConfig,TaskType,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,get_linear_schedule_with_warmup,set_seed
from transformers.trainer_pt_utils import get_parameter_names

from .common import dump_json,sha256


LORA_TARGETS=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
CONFIG=dict(seed=42,epochs=2,microbatch=2,effective_batch=64,gradient_accumulation=32,
    learning_rate=5e-4,weight_decay=1e-4,betas=[.9,.999],eps=1e-8,max_grad_norm=1.,warmup_ratio=.05,
    scheduler='linear',lora_r=16,lora_alpha=32,lora_dropout=.05,lora_targets=LORA_TARGETS,
    base_dtype='bfloat16',trainable_dtype='float32',gradient_checkpointing='nonreentrant',
    resize_mean_resizing=True,loss='sum answer+EOS cross entropy / actual supervised tokens across one update',
    shuffle='torch CPU randperm seed42+zero-based epoch; retain incomplete last update')


def attach_adapters(base,added_ids,*,dropout=.05,checkpointing=True):
    if (not added_ids or sorted(set(added_ids))!=added_ids or min(added_ids)<0
            or max(added_ids)>=base.config.vocab_size):raise ValueError('Valid ordered added token IDs required')
    if (not base.config.tie_word_embeddings
            or base.get_input_embeddings().weight.data_ptr()!=base.get_output_embeddings().weight.data_ptr()):
        raise ValueError('Controlled Qwen interface requires tied base embeddings/head')
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=dropout,target_modules=LORA_TARGETS,
        task_type=TaskType.CAUSAL_LM,trainable_token_indices={'embed_tokens':added_ids}))
    for name,param in model.named_parameters():
        if param.requires_grad:
            if 'lora_' not in name and 'trainable_tokens_delta' not in name:raise ValueError('Unexpected trainable parameter: '+name)
            param.data=param.data.float()
    if not any('trainable_tokens_delta' in n and p.requires_grad for n,p in model.named_parameters()):
        raise ValueError('Added token parameters are not trainable')
    model.config.use_cache=False
    if checkpointing:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model


def build_model(base_path,vocabulary,device):
    set_seed(42)
    base=AutoModelForCausalLM.from_pretrained(base_path,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',use_cache=False)
    if base.config.model_type!='qwen3':raise ValueError('The fixed backbone must be Qwen3')
    initial_vocab=base.config.vocab_size
    base.resize_token_embeddings(vocabulary['vocabulary_size'],mean_resizing=True)
    model=attach_adapters(base,vocabulary['added_ids']).to(device)
    return model,dict(original_model_vocabulary=initial_vocab,actual_vocabulary=base.config.vocab_size,
        trainable_parameters={n:dict(shape=list(p.shape),dtype=str(p.dtype),numel=p.numel())
            for n,p in model.named_parameters() if p.requires_grad})


def answer_loss_from_hidden(hidden,head,labels,*,update_target_tokens):
    """Identical shifted CE, without allocating logits for ignored positions."""
    if hidden.ndim!=3 or labels.shape!=hidden.shape[:2] or labels.dtype!=torch.long:
        raise ValueError('Aligned hidden[B,T,D] and long labels[B,T] required')
    if labels.shape[1]<2 or torch.any(labels[:,0]!=-100):raise ValueError('The first position must be ignored')
    shifted=labels[:,1:];mask=shifted!=-100;count=int(mask.sum().item())
    if (not count or type(update_target_tokens) is not int or update_target_tokens<count):
        raise ValueError('Positive complete-update target denominator required')
    # Preserve transformer gradients through the entire prefix. Only LM-head
    # rows whose corresponding labels are ignored have been eliminated.
    logits=head(hidden[:,:-1,:][mask])
    return F.cross_entropy(logits.float(),shifted[mask],reduction='sum')/update_target_tokens


def answer_loss(model,batch,*,update_target_tokens):
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    hidden=base.model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
        use_cache=False,return_dict=True).last_hidden_state
    return answer_loss_from_hidden(hidden,base.lm_head,batch['labels'],update_target_tokens=update_target_tokens)


def make_optimizer(model,total_steps):
    if type(total_steps) is not int or total_steps<1:raise ValueError('Positive complete training budget required')
    patterns=[r'bias',r'layernorm',r'rmsnorm',r'(?:^|\.)norm(?:$|\.)',r'_norm(?:$|\.)']
    decay=set(get_parameter_names(model,[torch.nn.LayerNorm],patterns))
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and (n in decay)==use_decay],
        weight_decay=1e-4 if use_decay else 0.) for use_decay in [True,False]]
    groups=[g for g in groups if g['params']]
    optimizer=torch.optim.AdamW(groups,lr=5e-4,betas=(.9,.999),eps=1e-8)
    warmup=math.ceil(.05*total_steps)
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=warmup,num_training_steps=total_steps)
    return optimizer,scheduler


def train_update(model,optimizer,scheduler,examples,collator,device,*,autocast_bf16=True):
    if not 1<=len(examples)<=64:raise ValueError('An update must contain 1..64 real samples')
    tokens=sum(sum(v!=-100 for v in e['labels'][1:]) for e in examples)
    if tokens<1:raise ValueError('No supervised tokens in update')
    model.train();optimizer.zero_grad(set_to_none=True);total_loss=0.
    lr=optimizer.param_groups[0]['lr']
    for offset in range(0,len(examples),2):
        batch={k:v.to(device) for k,v in collator(examples[offset:offset+2]).items()}
        with torch.autocast(device_type=torch.device(device).type,dtype=torch.bfloat16,enabled=autocast_bf16):
            loss=answer_loss(model,batch,update_target_tokens=tokens)
        if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite SFT loss')
        loss.backward();total_loss+=float(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad):
        raise ValueError('Nonfinite trained adapter/token parameter')
    return dict(loss=total_loss,supervised_tokens=tokens,samples=len(examples),microbatches=math.ceil(len(examples)/2),
        learning_rate=lr,gradient_norm=float(norm))


def adapter_state(model):
    return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model,save_embedding_layers=False).items()}


def save_checkpoint(path,model,optimizer,scheduler,*,contract,progress):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    state=dict(adapter=adapter_state(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        progress=progress,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None)
    temp=path/'state.pt.tmp';torch.save(state,temp);temp.replace(path/'state.pt')
    meta=dict(kind='stage2_sft_training_checkpoint',contract=contract,progress=progress,
        state_sha256=sha256(path/'state.pt'),saved_base_weights=False,
        contents='All LoRA and trainable added-token rows, optimizer, scheduler, RNG and exact progress')
    dump_json(path/'checkpoint.json',meta);return meta


def restore_checkpoint(path,model,optimizer,scheduler,*,contract):
    path=Path(path);meta=json.loads((path/'checkpoint.json').read_text())
    if (meta.get('kind')!='stage2_sft_training_checkpoint' or meta.get('contract')!=contract
            or sha256(path/'state.pt')!=meta.get('state_sha256')):raise ValueError('Checkpoint contract/fingerprint differs')
    # Local, SHA-authenticated owned checkpoint; numpy RNG requires pickle.
    state=torch.load(path/'state.pt',map_location='cpu',weights_only=False)
    expected=get_peft_model_state_dict(model,save_embedding_layers=False)
    if (set(state['adapter'])!=set(expected) or any(state['adapter'][k].shape!=v.shape for k,v in expected.items())
            or state['progress']!=meta['progress']):raise ValueError('Checkpoint adapter layout/progress differs')
    result=set_peft_model_state_dict(model,state['adapter'])
    if result.unexpected_keys:raise ValueError('Unexpected checkpoint adapter keys')
    optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:
        if not next(model.parameters()).is_cuda:raise ValueError('CUDA checkpoint needs its matching device')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['progress']
