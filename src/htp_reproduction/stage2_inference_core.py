"""Full-population task inference, with explicit prefix-only model arguments."""
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from transformers import GenerationConfig

from .stage2_inference_inputs import destination_ranking,prefix_batch
from .stage2_task_corpus import original_route


BATCH_SIZE=16
GENERATION_POLICY=dict(do_sample=True,temperature=.7,top_k=20,top_p=.95,num_beams=1,
    num_return_sequences=1,repetition_penalty=1.,min_new_tokens=0,use_cache=True,
    return_dict_in_generate=True,output_scores=False,output_logits=False,output_attentions=False)


def generation_capacity(train_maxima):
    """One common cap rounded up from both cities/all variants' full TRAIN."""
    if (len(train_maxima)!=6 or any(type(v) is not int or v<1 for v in train_maxima)):
        raise ValueError('Six complete TRAIN target maxima required')
    return 256*math.ceil(max(train_maxima)/256)


def generation_config(model,tokenizer,capacity):
    inherited=model.generation_config
    eos=inherited.eos_token_id
    eos=list(eos) if isinstance(eos,(list,tuple)) else [eos]
    if (any(type(v) is not int or not 0<=v<len(tokenizer) for v in eos)
            or tokenizer.eos_token_id not in eos or type(capacity) is not int or capacity<1):
        raise ValueError('Authenticated model/tokenizer EOS and positive cap required')
    return GenerationConfig(**GENERATION_POLICY,max_new_tokens=capacity,
        eos_token_id=eos,pad_token_id=tokenizer.pad_token_id,bos_token_id=inherited.bos_token_id)


def emitted_tokens(ids,*,eos_ids,pad_id,capacity):
    """Keep the first emitted EOS; exclude only subsequent batch padding."""
    if not 1<=len(ids)<=capacity or any(type(v) is not int or v<0 for v in ids):
        raise ValueError('Nonempty bounded generated integer sequence required')
    stop=next((i for i,v in enumerate(ids) if v in eos_ids),None)
    if stop is not None:
        if any(v!=pad_id for v in ids[stop+1:]):raise ValueError('Nonpadding output after first EOS')
        tokens=ids[:stop+1]
        return dict(generated_token_ids=tokens,generated_tokens=len(tokens),
            stopped_on_eos=True,hit_generation_cap=False,stop_token_id=tokens[-1])
    if len(ids)!=capacity:raise ValueError('Output stopped before cap without EOS')
    return dict(generated_token_ids=ids,generated_tokens=len(ids),stopped_on_eos=False,
        hit_generation_cap=True,stop_token_id=None)


@torch.inference_mode()
def generate_batch(model,batch,config):
    # No labels, target lengths, stored answer or real GPS are passed to model.
    output=model.generate(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
        generation_config=config,logits_to_keep=1)
    sequences=output.sequences;width=batch['input_ids'].shape[1]
    if (sequences.ndim!=2 or sequences.shape[0]!=len(batch['traj_ids'])
            or not torch.equal(sequences[:,:width],batch['input_ids'])):
        raise ValueError('Generated identities/prefix differ')
    return [emitted_tokens(row,eos_ids=config.eos_token_id,pad_id=config.pad_token_id,
        capacity=config.max_new_tokens) for row in sequences[:,width:].cpu().tolist()]


@torch.inference_mode()
def destination_batch(model,batch,road_token_ids):
    result=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
        position_ids=batch['position_ids'],use_cache=False,return_dict=True,logits_to_keep=1)
    if result.logits.ndim!=3 or result.logits.shape[:2]!=(len(batch['traj_ids']),1):
        raise ValueError('Exactly one next-token distribution per full prefix required')
    return destination_ranking(result.logits[:,0],road_token_ids)


class InferencePopulation:
    """Compact Arrow data, sorted by trip ID for identical cross-variant batches."""
    def __init__(self,corpus,split):
        if split not in ['validation','test']:raise ValueError('Full VAL or TEST only')
        tables=[]
        columns=['traj_id','input_ids','prefix_tokens','target_tokens','match_status']
        if corpus.record['task']=='given_route':columns.append('prompt')
        for shard in corpus.record['splits'][split]['shards']:
            corpus.evidence.check(shard['path'],shard['sha256'])
            table=pq.read_table(shard['path'],columns=columns)
            if table.num_rows!=shard['rows']:raise ValueError('Inference shard size differs')
            tables.append(table)
        table=pa.concat_tables(tables);self.table=table.take(pc.sort_indices(table,sort_keys=[('traj_id','ascending')]))
        ids=self.table['traj_id'].to_numpy();expected=corpus.source['ids'][split]
        if len(np.unique(ids))!=len(ids) or not np.array_equal(ids,expected):
            raise ValueError('Full unique frozen inference population required')
        self.ids=ids;self.task=corpus.record['task'];self.num_roads=corpus.record['num_roads']

    def __len__(self):return self.table.num_rows

    def batches(self,batch_size=BATCH_SIZE):
        if type(batch_size) is not int or batch_size<1:raise ValueError('Positive inference batch size required')
        for start in range(0,len(self),batch_size):
            rows=self.table.slice(start,batch_size).to_pylist()
            if self.task=='given_route':
                for row in rows:row['given_route']=original_route(row.pop('prompt'),self.num_roads)
            yield rows


def model_batch(rows,tokenizer,*,context_capacity,reserved_output_tokens,device):
    result=prefix_batch(rows,pad_token_id=tokenizer.pad_token_id,vocabulary_size=len(tokenizer),
        context_capacity=context_capacity,reserved_output_tokens=reserved_output_tokens)
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in result.items()}


def write_prediction_shard(path,rows,schema):
    path=Path(path)
    if path.exists() or path.with_suffix('.tmp').exists():raise FileExistsError(path)
    table=pa.Table.from_pylist(rows,schema=schema);tmp=path.with_suffix('.tmp')
    pq.write_table(table,tmp,compression='zstd');tmp.replace(path)


COMMON=[('traj_id',pa.int64()),('prefix_tokens',pa.int32()),('match_status',pa.string())]
GENERATION_SCHEMA=pa.schema(COMMON+[('given_route',pa.list_(pa.int32())),('answer_text',pa.string()),
    ('generated_token_ids',pa.list_(pa.int32())),('generated_tokens',pa.int32()),
    ('stopped_on_eos',pa.bool_()),('hit_generation_cap',pa.bool_()),('stop_token_id',pa.int32())])
DESTINATION_SCHEMA=pa.schema(COMMON+[('top_road_ids',pa.list_(pa.int32())),
    ('conditional_road_log_probs',pa.list_(pa.float64())),('road_probability_mass',pa.float64()),
    ('unconstrained_top1_is_road',pa.bool_())])
