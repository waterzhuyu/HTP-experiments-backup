"""Matched-adaptation-budget pretrained/random and pattern-projection controls."""
import hashlib
from pathlib import Path
import math
import torch
from transformers import AutoConfig,AutoModelForCausalLM
from .common import sha256


def parameter_sha256(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        digest.update((name+'\0'+str(p.dtype)+'\0'+str(tuple(p.shape))+'\0').encode())
        digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def build_base(cfg):
    kind=cfg.get('base_init','pretrained');path=cfg['base_model']
    if kind=='pretrained':
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
        info=dict(kind=kind,base_config_sha256=sha256(Path(path)/'config.json'),initial_parameter_sha256=None)
    elif kind=='random':
        torch.manual_seed(cfg['seed'])
        config=AutoConfig.from_pretrained(path,local_files_only=True)
        model=AutoModelForCausalLM.from_config(config,dtype=torch.bfloat16,attn_implementation='sdpa')
        info=dict(kind=kind,base_config_sha256=sha256(Path(path)/'config.json'),initial_parameter_sha256=parameter_sha256(model),
            initialization_seed=cfg['seed'],scope='same Qwen3 architecture randomly initialized then frozen; same LoRA/new-row budget, not full-parameter scratch training')
    else:raise ValueError(kind)
    return model,info


@torch.no_grad()
def initialize_pattern_projection(model,token_ids,codebooks,prefixes,seed=21042):
    weight=model.get_input_embeddings().weight;dim=codebooks[0].shape[1]
    if any(v.ndim!=2 or v.shape[1]!=dim for v in codebooks):raise ValueError('Inconsistent code dimensions')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    matrix=torch.randn(dim,weight.shape[1],generator=generator)/math.sqrt(dim)
    scales=[];updated=[]
    for table,prefix in zip(codebooks,prefixes,strict=True):
        table=table.detach().float().cpu();centered=table-table.mean(0,keepdim=True)
        projected=centered@matrix;rms=projected.square().mean().sqrt()
        if not torch.isfinite(rms) or rms<1e-12:raise ValueError('Degenerate codebook projection')
        scale=.02/float(rms);projected*=scale
        indices=[token_ids[f'<{prefix}_{i}>'] for i in range(len(table))]
        weight.index_copy_(0,torch.tensor(indices,device=weight.device),projected.to(weight))
        updated.extend(indices);scales.append(scale)
    return dict(kind='code_projection',projection_seed=seed,shape=list(matrix.shape),pattern_rows=len(updated),
        matrix_sha256=hashlib.sha256(matrix.numpy().tobytes()).hexdigest(),per_codebook_scales=scales,
        rule='shared Gaussian 64-to-hidden matrix /sqrt(64); center each codebook; one RMS scale per book to0.02; not per-row normalization',
        unchanged='all ordinary tokens, road IDs, duration and syntax rows; projection is initialization only, no added trainable parameters')
