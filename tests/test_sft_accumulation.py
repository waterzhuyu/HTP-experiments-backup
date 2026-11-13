"""Check variable-length, partial-tail token-normalized PEFT updates on CPU."""
import copy
import torch
from torch.utils.data import SequentialSampler
from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, TaskType, get_peft_model


def test_peft_accumulation_matches_full_batches_including_partial_tail(tmp_path):
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=48,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,head_dim=16,attention_dropout=0.,tie_word_embeddings=True)
    cfg._attn_implementation='eager'
    initial=get_peft_model(Qwen3ForCausalLM(cfg),LoraConfig(task_type=TaskType.CAUSAL_LM,r=2,
        lora_alpha=4,lora_dropout=0.,target_modules=['q_proj','v_proj'],trainable_token_indices=[30,31]))
    data=[]
    for i,n in enumerate([5,9,4,7,8,3,6,10,4,8]):
        ids=[i+1,2]+[30+(k%2) for k in range(n-2)]
        data.append(dict(input_ids=ids,attention_mask=[1]*n,labels=[-100,-100]+ids[2:]))
    def collate(rows):
        width=max(len(x['input_ids']) for x in rows)
        return {key:torch.tensor([x[key]+[pad]*(width-len(x[key])) for x in rows])
            for key,pad in [('input_ids',0),('attention_mask',0),('labels',-100)]}
    class SequentialTrainer(Trainer):
        def _get_train_sampler(self,train_dataset=None):return SequentialSampler(self.train_dataset)
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            self.seen.extend(inputs['input_ids'][:,0].tolist())
            assert num_items_in_batch is not None
            return super().compute_loss(model,inputs,return_outputs,num_items_in_batch)
    models=[]
    for micro,accum in [(4,1),(1,4)]:
        model=copy.deepcopy(initial)
        args=TrainingArguments(output_dir=str(tmp_path/str(micro)),use_cpu=True,
            per_device_train_batch_size=micro,gradient_accumulation_steps=accum,max_steps=3,
            learning_rate=1e-3,lr_scheduler_type='constant',max_grad_norm=0.,weight_decay=0.,
            optim='adamw_torch',save_strategy='no',logging_strategy='no',report_to=[],
            disable_tqdm=True,seed=42,remove_unused_columns=False)
        trainer=SequentialTrainer(model=model,args=args,train_dataset=data,data_collator=collate)
        trainer.seen=[]
        assert trainer.model_accepts_loss_kwargs and args.average_tokens_across_devices
        trainer.train()
        assert trainer.state.global_step==3
        assert trainer.seen==list(range(1,11))
        models.append(dict(model.named_parameters()))
    differences=[]
    for name,param in models[0].items():
        if param.requires_grad:
            torch.testing.assert_close(param,models[1][name],rtol=2e-4,atol=2e-6)
            differences.append(float((param-models[1][name]).detach().abs().max()))
    assert differences and max(differences)<2e-6
