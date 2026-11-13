"""Task inference receives only the stored explicit prefix, never its answer."""
import torch


def prefix_batch(rows,*,pad_token_id,vocabulary_size,context_capacity,reserved_output_tokens):
    if (not rows or type(pad_token_id) is not int or not 0<=pad_token_id<vocabulary_size
            or type(reserved_output_tokens) is not int or reserved_output_tokens<1):
        raise ValueError('Valid prefix batch and fixed output reservation required')
    ids=[];prefixes=[]
    for row in rows:
        trip=row['traj_id'];p=row['prefix_tokens'];tokens=row['input_ids']
        if (type(trip) is not int or trip<0 or trip in ids or type(p) is not int or p<1 or p>=len(tokens)
                or p+row['target_tokens']!=len(tokens) or p+reserved_output_tokens>context_capacity):
            raise ValueError('Complete unique task identity/boundary/context required; no truncation')
        prefix=tokens[:p]
        if any(type(v) is not int or not 0<=v<vocabulary_size for v in prefix):raise ValueError('Invalid actual prefix token')
        ids.append(trip);prefixes.append(prefix)
    maximum=max(map(len,prefixes));lengths=[len(p) for p in prefixes]
    # Left padding is required for batched decoder-only generation. The stored
    # right-padding training collator is intentionally not used here.
    input_ids=torch.tensor([[pad_token_id]*(maximum-len(p))+p for p in prefixes],dtype=torch.long)
    mask=torch.tensor([[0]*(maximum-len(p))+[1]*len(p) for p in prefixes],dtype=torch.long)
    # Direct next-token classification must receive these positions. HF
    # generate computes its own positions from attention_mask instead.
    positions=(mask.cumsum(-1)-1).masked_fill(mask==0,0)
    return dict(traj_ids=ids,prefix_lengths=lengths,input_ids=input_ids,attention_mask=mask,position_ids=positions)


def destination_ranking(logits,road_token_ids):
    """Rank the complete static road vocabulary, retaining unconstrained diagnostics."""
    if logits.ndim!=2 or not bool(torch.isfinite(logits).all()) or not road_token_ids:
        raise ValueError('Finite next-token logits and complete static road IDs required')
    if (any(type(v) is not int or not 0<=v<logits.shape[-1] for v in road_token_ids)
            or len(set(road_token_ids))!=len(road_token_ids)):
        raise ValueError('Unique actual vocabulary token IDs required, ordered by road ID')
    values=logits.float();indices=torch.tensor(road_token_ids,device=values.device)
    road=values.index_select(-1,indices);normalizer=torch.logsumexp(road,dim=-1)
    # Stable input order is road ID ascending, including TRAIN-unseen roads.
    order=torch.argsort(road,dim=-1,descending=True,stable=True)[:,:min(5,len(road_token_ids))]
    log_probs=road.gather(-1,order)-normalizer[:,None]
    top_token=values.argmax(-1)
    unconstrained_road=(top_token[:,None]==indices[None,:]).any(-1)
    return dict(top_road_ids=order.cpu().tolist(),conditional_road_log_probs=log_probs.cpu().tolist(),
        road_probability_mass=torch.exp(normalizer-torch.logsumexp(values,dim=-1)).cpu().tolist(),
        unconstrained_top1_is_road=unconstrained_road.cpu().tolist())
