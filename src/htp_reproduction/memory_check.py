"""Engineering-only padding to the audited TRAIN maximum; no new loss targets."""
import torch.nn.functional as F


class TrainingMaximumPadder:
    def __init__(self,collator,length):
        self.collator=collator;self.tokenizer=collator.tokenizer;self.length=int(length)

    def __call__(self,features):
        batch=self.collator(features);extra=self.length-batch['input_ids'].shape[1]
        if extra<0:raise ValueError('SFT sample exceeds audited TRAIN maximum')
        fills={'input_ids':self.tokenizer.pad_token_id,'attention_mask':0,'labels':-100}
        return {key:F.pad(value,(0,extra),value=fills[key]) for key,value in batch.items()}
