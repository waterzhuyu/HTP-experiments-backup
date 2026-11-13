"""Verify the exact Qwen3/PEFT mechanism used by the upstream SFT script."""
import copy
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from peft import get_peft_model, LoraConfig, PeftModel, TaskType


def test_new_tokens_update_tied_output_and_survive_adapter_reload_merge(tmp_path):
    torch.manual_seed(42)
    config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        tie_word_embeddings=True)
    base=Qwen3ForCausalLM(config)
    base.resize_token_embeddings(68)
    pristine=copy.deepcopy(base)
    old=base.get_input_embeddings().weight[:64].detach().clone()
    initial_new=base.get_input_embeddings().weight[64:].detach().clone()
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        task_type=TaskType.CAUSAL_LM,trainable_token_indices={'embed_tokens':[64,65,66,67]}))
    inputs=torch.tensor([[3,64,5,65],[4,66,6,67]])
    labels=torch.tensor([[-100,-100,65,67],[-100,-100,64,66]])
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    model.train();loss=model(input_ids=inputs,labels=labels).loss;loss.backward();opt.step()
    model.eval()
    with torch.no_grad():
        embedding=model.get_input_embeddings()(torch.arange(68))
        assert torch.equal(embedding[:64],old)
        assert (embedding[64:]-initial_new).abs().max()>0
        output=model(input_ids=inputs,output_hidden_states=True)
        torch.testing.assert_close(output.logits,output.hidden_states[-1]@embedding.T,rtol=1e-5,atol=1e-6)
        expected=output.logits.clone()
    model.save_pretrained(tmp_path)
    loaded=PeftModel.from_pretrained(pristine,tmp_path).eval()
    with torch.no_grad():torch.testing.assert_close(loaded(input_ids=inputs).logits,expected,rtol=1e-5,atol=1e-6)
    merged=loaded.merge_and_unload().eval()
    with torch.no_grad():torch.testing.assert_close(merged(input_ids=inputs).logits,expected,rtol=1e-5,atol=1e-6)
