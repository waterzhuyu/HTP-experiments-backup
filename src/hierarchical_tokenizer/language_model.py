"""Qwen LoRA with explicitly trainable, tied new input/output token rows."""
import torch
from peft import LoraConfig,TaskType,get_peft_model


def resize_and_initialize(model,vocab_size,new_ids,seed=1042):
    old_vocab=model.get_input_embeddings().weight.shape[0]
    # New tokenizer IDs can reuse previously padded model-vocabulary rows.
    if not new_ids or min(new_ids)<0 or max(new_ids)>=vocab_size:raise ValueError('Invalid new token IDs')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.resize_token_embeddings(vocab_size,mean_resizing=False)
        weight=model.get_input_embeddings().weight
        generator=torch.Generator(device='cpu').manual_seed(seed)
        initialized=torch.randn((len(new_ids),weight.shape[1]),generator=generator)*.02
        with torch.no_grad():weight.index_copy_(0,torch.tensor(new_ids,device=weight.device),initialized.to(weight))
    model.tie_weights()
    if model.get_input_embeddings().weight.data_ptr()!=model.get_output_embeddings().weight.data_ptr():
        raise ValueError('Base input/output weights are not tied')
    return dict(original_model_vocab=old_vocab,expanded_vocab=vocab_size,new_token_count=len(new_ids),embedding_init_seed=seed)


def attach_lora(model,new_ids):
    cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=.05,bias='none',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        # PEFT 0.19.1 ties TrainableTokensWrapper automatically when the base
        # model ties embeddings. ensure_weight_tying applies to LoRA/modules_to_save,
        # neither of which wraps embed_tokens/lm_head here. Tests check both paths.
        trainable_token_indices={'embed_tokens':list(new_ids)},ensure_weight_tying=False)
    model=get_peft_model(model,cfg)
    ordinary=[n for n,p in model.named_parameters() if p.requires_grad and 'lora_' not in n and 'trainable_tokens_delta' not in n]
    if ordinary:raise ValueError(f'Unexpected trainable base parameters: {ordinary}')
    return model


def chat_prompt_ids(tokenizer,text):
    ids=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_dict=False)
    if not isinstance(ids,list) or not all(isinstance(i,int) for i in ids):raise TypeError('Chat template did not return IDs')
    return ids
