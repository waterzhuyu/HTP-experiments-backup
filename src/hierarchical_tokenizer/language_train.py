"""Single-seed Qwen3 G/U pilots; no reference-count decoding or U-label prompts."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from .common import dump_json,revision,sha256
from .generation_metrics import distribution_metrics
from .language_codec import special_tokens,atomic_ids,RouteGrammar,supervised_sequence,pad_supervised
from .language_data import load_tokenizer_run
from .language_model import resize_and_initialize,attach_lora,chat_prompt_ids
from .token_decoder import decode_trajectory
from .understanding import prepare_type_rows,mix_rows,evaluate_type
from .language_initialization import build_base,initialize_pattern_projection
from .continuous_input import make_projector,continuous_forward,continuous_nll,evaluate_continuous_type


def prepare_rows(tokenizer,rows,ids,meta,max_context):
    result=[]
    for row in rows:
        prompt=chat_prompt_ids(tokenizer,row['prompt'])
        answer=RouteGrammar(row['condition']['route'],ids,meta['sizes'],meta['prefixes'],meta['mode']).validate(row['answer'])
        actual=tokenizer.encode(row['answer'],add_special_tokens=False)
        if answer!=actual:raise ValueError('Atomic vocabulary mismatch')
        sample=supervised_sequence(prompt,answer,tokenizer.eos_token_id)
        if len(sample['input_ids'])>max_context:raise ValueError('Context limit exceeded; truncation forbidden')
        result.append(sample)
    return result


@torch.no_grad()
def nll(model,rows,pad):
    model.eval();loss=0.;tokens=0
    for row in rows:
        b={k:v.cuda() for k,v in pad_supervised([row],pad).items()}
        count=int((b['labels'][:,1:]!=-100).sum());out=model(**b)
        loss+=float(out.loss)*count;tokens+=count
    return dict(answer_token_nll=loss/tokens,answer_tokens=tokens,samples=len(rows))


@torch.no_grad()
def generate(model,tokenizer,rows,ids,meta,cfg,out,decoder,cache):
    model.eval();model.config.use_cache=True
    model.gradient_checkpointing_disable()
    records={int(r['index']):r for r in cache['data']['validation']};outputs=[];success=[];real=[]
    torch.manual_seed(cfg['seed']);started=time.monotonic()
    for i,row in enumerate(rows):
        before=time.monotonic();prompt=chat_prompt_ids(tokenizer,row['prompt']);offset=len(prompt)
        grammar=RouteGrammar(row['condition']['route'],ids,meta['sizes'],meta['prefixes'],meta['mode'])
        def allowed(batch_id,input_ids):return grammar.allowed(input_ids[offset:].tolist())
        x=torch.tensor([prompt],device='cuda');attention=torch.ones_like(x)
        y=model.generate(input_ids=x,attention_mask=attention,max_new_tokens=cfg['max_new_tokens'],
            do_sample=True,temperature=.9,top_p=.95,top_k=0,num_beams=1,
            prefix_allowed_tokens_fn=allowed,eos_token_id=ids['<end>'],pad_token_id=tokenizer.pad_token_id,
            use_cache=True,repetition_penalty=1.)
        suffix=y[0,offset:].tolist();text=tokenizer.decode(suffix,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        info=dict(index=row['index'],generated_text=text,generated_tokens=len(suffix),seconds=time.monotonic()-before)
        try:
            grammar.validate(text)
            decoded=decode_trajectory(text,decoder,cache['road_wkt'],cache['city'],meta['mode'])
            if not np.isfinite(decoded['gps']).all():raise ValueError('Nonfinite GPS')
            info.update(valid=True,decoded=decoded);success.append(decoded);real.append(records[row['index']])
        except ValueError as exc:info.update(valid=False,error=str(exc))
        outputs.append(info)
        # Keep private GPS/text remote; log only non-identifying aggregate progress.
        print(json.dumps(dict(generated=i+1,requested=len(rows),valid=info['valid'],tokens=len(suffix),seconds=info['seconds'])),flush=True)
    with open(out/'generated.pkl','wb') as f:pickle.dump(outputs,f)
    scores=distribution_metrics(real,success,cache['road_wkt'],cache['city']) if success else None
    return dict(requested=len(rows),successful=len(success),valid_rate=len(success)/len(rows),
        mean_generated_tokens=float(np.mean([r['generated_tokens'] for r in outputs])),
        mean_generation_seconds=float(np.mean([r['seconds'] for r in outputs])),
        elapsed_seconds=time.monotonic()-started,distribution_metrics=scores,
        point_count_clipped_blocks=sum(r['point_count_clipped_blocks'] for r in success),
        fraction_out_of_range_mean=float(np.mean([r['fraction_out_of_range'] for r in success])) if success else None,
        failures=[dict(index=r['index'],error=r['error']) for r in outputs if not r['valid']])


def run(cfg):
    rev=revision();started=time.monotonic();out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False)
    seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(False)
    corpus_dir=Path(cfg['corpus']);meta=json.loads((corpus_dir/'run.json').read_text())
    with open(corpus_dir/'corpus.pkl','rb') as f:corpus=pickle.load(f)
    resolved=dict(cfg,git_revision=rev,status='running',corpus_metadata=meta,corpus_sha256=sha256(corpus_dir/'corpus.pkl'),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_version=torch.__version__,
        deterministic_algorithms=False,base_file_manifest_sha256=sha256('reports/qwen3_1.7b_source.sha256'),
        prompt_mask='All prompt and pad tokens -100; answer and native EOS supervised',
        generation_seed=seed,base_weights_frozen=True,precision='BF16 base/forward; FP32 trainable adapter/token rows and optimizer states')
    dump_json(out/'run.json',resolved)
    try:
        tokenizer=AutoTokenizer.from_pretrained(cfg['base_model'],local_files_only=True)
        original_vocab=len(tokenizer);tokens=special_tokens(meta['num_roads'],meta['sizes'],meta['prefixes'])
        added=tokenizer.add_special_tokens({'additional_special_tokens':tokens})
        if added!=len(tokens):raise ValueError('Trajectory token already in base vocabulary')
        ids=atomic_ids(tokenizer,tokens);new_ids=sorted(ids.values())
        if min(new_ids)!=original_vocab or len(tokenizer)!=original_vocab+added:raise ValueError('Noncontiguous new IDs')
        train_rows=prepare_rows(tokenizer,corpus['train'][:cfg['train_size']],ids,meta,cfg['max_context'])
        val_rows=prepare_rows(tokenizer,corpus['validation'][:cfg['val_size']],ids,meta,cfg['max_context'])
        task=cfg.get('task','g');assignment=['g']*len(train_rows)
        if task in {'u','joint'}:
            u_rows=prepare_type_rows(tokenizer,corpus['train'][:cfg['train_size']],cfg['max_context'])
            train_rows,assignment=mix_rows(train_rows,u_rows,task,seed,cfg.get('generation_fraction',.5))
            if task=='u':val_rows=prepare_type_rows(tokenizer,corpus['validation'][:cfg['val_size']],cfg['max_context'])
        elif task!='g':raise ValueError('Unknown SFT task')
        continuous=None
        if cfg.get('continuous_input'):
            if task not in {'u','joint'}:raise ValueError('Continuous features only allowed for U input')
            if cfg['continuous_input'] not in {'quantized','residual'}:raise ValueError('Unknown continuous input')
            feature_dir=Path(cfg['continuous_features'])
            feature_run=json.loads((feature_dir/'run.json').read_text())
            feature_metrics=json.loads((feature_dir/'metrics.json').read_text())
            if feature_run['status']!='completed' or feature_run['corpus_sha256']!=resolved['corpus_sha256']:
                raise ValueError('Continuous feature corpus differs')
            if sha256(feature_dir/'features.pkl')!=feature_metrics['features_sha256']:raise ValueError('Continuous features changed')
            with open(feature_dir/'features.pkl','rb') as f:continuous=pickle.load(f)
            for split in ['train','validation']:
                if [r['index'] for r in continuous[split]]!=[r['index'] for r in corpus[split]]:
                    raise ValueError('Continuous trip alignment differs')
            resolved.update(continuous_features_sha256=feature_metrics['features_sha256'],continuous_feature_run=feature_run,
                continuous_projector_seed=31042,continuous_projector_parameters=64*2048,
                continuous_normalization='joint TRAIN quantized/residual per-layer mean64 and scalar RMS, shared by both arms')
        dump_json(out/'task_assignment.json',assignment)
        resolved.update(task=task,task_counts={t:assignment.count(t) for t in sorted(set(assignment))},
            task_assignment_sha256=sha256(out/'task_assignment.json'),
            task_class_counts={t:{int(c):int(n) for c,n in zip(*np.unique(
                [int(row['condition']['trip_type']) for row,a in zip(corpus['train'][:cfg['train_size']],assignment,strict=True) if a==t],return_counts=True),strict=True)} for t in sorted(set(assignment))})
        model,base_info=build_base(cfg)
        vocab_info=resize_and_initialize(model,len(tokenizer),new_ids)
        token_info=dict(kind='random',embedding_init_seed=1042)
        if cfg.get('token_init','random')=='code_projection':
            with torch.random.fork_rng(devices=[]):
                source,_,_=load_tokenizer_run(meta['tokenizer_run'],torch.device('cpu'))
            if source.quantizer_type!='rq':raise ValueError('Projection control requires RQ codebooks')
            token_info=initialize_pattern_projection(model,ids,[b.codebook.weight for b in source.quantizer.codebooks],source.code_prefixes)
            token_info['checkpoint_sha256']=sha256(Path(meta['tokenizer_run'])/'best.pt')
            if token_info['checkpoint_sha256']!=meta['checkpoint_sha256']:raise ValueError('Tokenizer checkpoint changed')
            del source
        elif cfg.get('token_init','random')!='random':raise ValueError('Unknown token initialization')
        resolved.update(base_initialization_info=base_info,token_initialization_info=token_info)
        torch.manual_seed(seed);model=attach_lora(model,new_ids)
        if continuous is not None:
            model.add_module('continuous_projector',make_projector(model.config.hidden_size))
            resolved['continuous_projector_parameters']=sum(p.numel() for p in model.continuous_projector.parameters())
        for p in model.parameters():
            if p.requires_grad:p.data=p.data.float()
        model=model.cuda();model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        trainable=[p for p in model.parameters() if p.requires_grad]
        resolved.update(vocabulary=vocab_info,trainable_parameters=sum(p.numel() for p in trainable),
            total_parameters=sum(p.numel() for p in model.parameters()),
            max_train_sequence=max(len(r['input_ids']) for r in train_rows),
            max_val_sequence=max(len(r['input_ids']) for r in val_rows))
        dump_json(out/'run.json',resolved);dump_json(out/'vocabulary.json',dict(ids=ids,**vocab_info))
        tokenizer.save_pretrained(out/'tokenizer')
        torch.cuda.reset_peak_memory_stats();optimizer=torch.optim.AdamW(trainable,lr=cfg['learning_rate'],weight_decay=.01)
        generator=torch.Generator().manual_seed(seed);history=[];step=0;training_started=time.monotonic()
        initial_rows=[p.detach().clone() for n,p in model.named_parameters() if 'trainable_tokens_delta' in n]
        initial_projector=model.continuous_projector.weight.detach().clone() if continuous is not None else None
        for epoch in range(cfg['epochs']):
            model.train();order=torch.randperm(len(train_rows),generator=generator).tolist()
            for start in range(0,len(order),cfg['accumulation_steps']):
                group=order[start:start+cfg['accumulation_steps']];optimizer.zero_grad(set_to_none=True);losses=[]
                for j in group:
                    batch={k:v.cuda() for k,v in pad_supervised([train_rows[j]],tokenizer.pad_token_id).items()}
                    if continuous is not None and assignment[j]=='u':
                        loss=continuous_forward(model,batch,continuous['train'][j],continuous['normalization'],cfg['continuous_input'],ids,meta['prefixes']).loss
                    else:loss=model(**batch).loss
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite SFT loss')
                    losses.append(float(loss.detach()));(loss/len(group)).backward()
                grad=torch.nn.utils.clip_grad_norm_(trainable,1.)
                if not torch.isfinite(grad):raise RuntimeError('Nonfinite SFT gradient')
                optimizer.step();step+=1
                row=dict(epoch=epoch+1,optimizer_step=step,answer_mean_trip_loss=float(np.mean(losses)),gradient_norm=float(grad),seconds=time.monotonic()-training_started)
                history.append(row)
                with open(out/'history.jsonl','a') as f:f.write(json.dumps(row)+'\n')
                if step%8==0 or cfg['train_size']<=8:print(json.dumps(row),flush=True)
        training_seconds=time.monotonic()-training_started
        row_change=max(float((p.detach()-before).abs().max()) for p,before in zip(
            [p for n,p in model.named_parameters() if 'trainable_tokens_delta' in n],initial_rows,strict=True))
        del initial_rows
        if row_change<=0:raise RuntimeError('New vocabulary rows did not update')
        projector_change=None
        if continuous is not None:
            projector_change=float((model.continuous_projector.weight.detach()-initial_projector).abs().max())
            if projector_change<=0:raise RuntimeError('Continuous projector did not update')
            del initial_projector
        model.save_pretrained(out/'adapter',save_embedding_layers=False)
        if continuous is not None:
            torch.save(model.continuous_projector.state_dict(),out/'continuous_projector.pt')
        if continuous is not None and task=='u':
            validation=continuous_nll(model,val_rows,continuous['validation'][:cfg['val_size']],continuous['normalization'],cfg['continuous_input'],ids,meta['prefixes'],tokenizer.pad_token_id)
        else:validation=nll(model,val_rows,tokenizer.pad_token_id)
        del optimizer;torch.cuda.empty_cache()
        understanding=None
        if cfg.get('understanding_samples',0):
            if continuous is not None:
                understanding,pred,target=evaluate_continuous_type(model,tokenizer,corpus['train'][:cfg['train_size']],corpus['validation'][:cfg['understanding_samples']],
                    continuous['validation'][:cfg['understanding_samples']],continuous['normalization'],cfg['continuous_input'],ids,meta['prefixes'])
            else:understanding,pred,target=evaluate_type(model,tokenizer,corpus['train'][:cfg['train_size']],corpus['validation'][:cfg['understanding_samples']])
            np.savez_compressed(out/'type_predictions.npz',predictions=pred,targets=target)
        generation=None
        if cfg['generation_samples']:
            decoder,cache,_=load_tokenizer_run(meta['tokenizer_run'],torch.device('cuda'))
            if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256']:raise ValueError('Tokenizer checkpoint changed')
            generation=generate(model,tokenizer,corpus['validation'][:cfg['generation_samples']],ids,meta,cfg,out,decoder,cache)
        result=dict(validation=validation,generation=generation,understanding=understanding,optimizer_steps=step,epochs=cfg['epochs'],
            trainable_token_max_update=row_change,training_seconds=training_seconds,
            elapsed_seconds=time.monotonic()-started,peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,
            adapter_sha256=sha256(out/'adapter/adapter_model.safetensors'),
            engineering_gate_passed=(generation is None or generation['valid_rate']==1.) and row_change>0,
            formal_H2_gate='Not claimed: no reproduced HTP baseline; single-seed exploratory given-route pilot')
        if continuous is not None:
            result['continuous_projector_sha256']=sha256(out/'continuous_projector.pt')
            result['continuous_projector_max_update']=projector_change
        dump_json(out/'metrics.json',result);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=result['elapsed_seconds']))
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(json.loads(Path(a.config).read_text()))
