"""Infer from the Porto E3-a prompt-only packet and score predictions on the sealed VAL fold."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import set_seed

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import (BATCH_SIZE, DESTINATION_SCHEMA, GENERATION_SCHEMA, destination_batch,
                                   generate_batch, generation_config, write_prediction_shard)
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_prediction_source import validate_destination_row, validate_raw_row
from .stage2_pilot10_task_corpus import pin
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e_poi_pilot10_e3a_pairs as pairs
from . import stage3_e_poi_pilot10_e3a_sft as train
from .stage3_e_poi_pilot10_eval import HORIZON, KEYS, packed_batch
from .stage3_e_poi_pilot10_pairs import bound_read, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_style_pilot10_score import decoder_assets
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_next_road import next_road_accuracy
from .stage4_pilot10_u_source import audited_prefix, encoded_chunks, label_receipt, read_label_split
from .verify_stage3_e2_pilot10_route_sft import restore_model
from . import verify_stage3_e_poi_pilot10_e3a_sft as terminal
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND='stage3_porto_e_poi_pilot10_e3a_eval'
SAME_BUDGET=('eligible_train_ids_sha256','complete_epoch_samplers','training_token_accounting',
             'budget','paired_layout_and_answer_sha256','base_model_files_sha256')


def sources():
    return sorted(set(code_paths(__file__))|{
        'third_party/htp/stage3_traj_generation.py','third_party/htp/stage4_evaluation.py'})


def public(a,r,e):
    pre=bound_read(a.preflight/'run.json',a.preflight_sha256,e)
    pairs.require(pre,dict(kind=train.KIND,status='completed',mode='preflight',city=pairs.CITY,variant=pairs.VARIANT,
                           seed=pairs.SEED,test_dispatch_allowed=False,labels_in_blind_packet=False))
    if pre['task'] not in pairs.TASKS or pre['arm'] not in pairs.ARMS:
        raise ValueError('Unknown POI task or arm')
    verify_code(pre,e,paths=code_paths(train.__file__))
    a.corpus,a.corpus_sha256=owned(pre['corpus']),pre['corpus_sha256']
    a.verification,a.verification_sha256=owned(pre['verification']),pre['verification_sha256']
    c,_,tok,_=train.read_corpus(a,e)
    path=a.preflight/'public_val.parquet'
    if pre['blind_val_file']!=str(path):
        raise ValueError('Prompt-only packet must stay with its producer')
    e.check(path,pre['blind_val_sha256'])
    table=pq.read_table(path)
    if table.schema!=train.VAL_SCHEMA or table.num_rows!=pre['val_requests']:
        raise ValueError('Expected the exact prompt-only preflight inventory')
    file=owned(c['population'])/'validation_traj_ids.npy'
    e.check(file,c['source_sha256'][str(file)])
    ids=np.load(file,allow_pickle=False)
    rows=table.to_pylist()
    layout,tokens=hashlib.sha256(),hashlib.sha256()
    vocabulary_size=len(tok)
    for q in rows:
        n=q['prefix_tokens']
        if (n!=len(q['prefix']) or n<=0 or any(t<0 or t>=vocabulary_size for t in q['prefix'])):
            raise ValueError('Actual public input or output reserve is invalid')
        if (pre['task']=='given_route' and (not q['given_route'] or
                any(t<0 or t>=c['num_roads'] for t in q['given_route']))) or (
                pre['task']=='next_road' and q['given_route'] is not None):
            raise ValueError('Public route belongs to a different task')
        layout.update(np.asarray([q['traj_id'],n],dtype='<i8').tobytes())
        tokens.update(np.asarray(q['prefix'],dtype='<i4').tobytes())
    if ([q['traj_id'] for q in rows]!=ids.tolist() or layout.hexdigest()!=pre['val_layout_sha256']
            or tokens.hexdigest()!=pre['val_prompt_tokens_sha256']):
        raise ValueError('Exact blind VAL layout or model-facing prefix changed')
    r.update(**{k:pre[k] for k in ('corpus','corpus_sha256','verification_sha256','task','arm',
              'val_requests','val_support_count','val_prefix_tokens','val_layout_sha256','val_prompt_tokens_sha256')})
    r['training_pairing']={k:pre[k] for k in SAME_BUDGET}
    return c,ids,rows,tok


def check_terminal(path,digest,r,e):
    proof=bound_read(path,digest,e)
    pairs.require(proof,dict({k:r[k] for k in ('city','variant','task','arm','corpus','corpus_sha256',
                                               'verification_sha256','seed','test_dispatch_allowed')},
                       kind=terminal.KIND,status='passed'))
    if (proof['training_audit']['final_adapter_equals_epoch2'] is not True or
            proof['training_audit']['optimizer_layout_verified'] is not True or
            proof['synthetic_cache_probe']['finite_logits'] is not True):
        raise ValueError('Exact successful terminal and cached forward required')
    verify_code(proof,e,paths=code_paths(terminal.__file__))
    return proof


def infer(a,r,e,c,rows,tok):
    trained=terminal.trained_run(a.sft_run,a.sft_sha256,e)
    proof=check_terminal(a.terminal,a.terminal_sha256,r,e)
    pairs.require(proof,dict(sft_run=str(a.sft_run),source_run_sha256=a.sft_sha256))
    if any(trained[k]!=v for k,v in r['training_pairing'].items()) or bind_base(e)!=trained['base_model_files_sha256']:
        raise ValueError('Student differs from the preflight training contract')
    weights,exported,vocab=adapter_assets(a.sft_run,trained,e)
    path=str(a.sft_run/'adapter'/'adapter_model.safetensors')
    if exported.backend_tokenizer.to_str()!=tok.backend_tokenizer.to_str() or proof['source_sha256'][path]!=e.hashes[path]:
        raise ValueError('Restored POI adapter or tokenizer changed')
    model=load_adapter_exact(restore_model(trained,vocab),weights)
    generative=r['task']=='given_route'
    schema=GENERATION_SCHEMA if generative else DESTINATION_SCHEMA
    roads=tok.convert_tokens_to_ids([f'<road_{i}>' for i in range(c['num_roads'])])
    if len(set(roads))!=c['num_roads'] or tok.unk_token_id in roads:
        raise ValueError('All Porto road IDs must be represented')
    folder=a.output/'predictions'
    folder.mkdir()
    r.update(shards=[],sft_sha256=a.sft_sha256,terminal=str(a.terminal),terminal_sha256=a.terminal_sha256)
    with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH),torch.inference_mode():
        r['launch_idle_recheck']=idle_unreserved(a.gpu)
        torch.cuda.set_device(0)
        device=torch.device('cuda:0')
        r['_gpu_clock']=time.monotonic()
        r['device']=torch.cuda.get_device_name(device)
        model=model.to(device).eval()
        cfg=generation_config(model,tok,HORIZON) if generative else None
        if cfg is not None:
            r.update(generation_config=cfg.to_dict(),max_new_tokens=HORIZON)
        pending=[]
        for start in range(0,len(rows),BATCH_SIZE):
            group=rows[start:start+BATCH_SIZE]
            batch=packed_batch(group,tok.pad_token_id,device)
            set_seed(pairs.SEED+start//BATCH_SIZE)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw=generate_batch(model,batch,cfg) if generative else destination_batch(model,batch,roads)
            for i,q in enumerate(group):
                out={k:q[k] for k in KEYS}
                if generative:
                    result=raw[i]
                    tokens=result['generated_token_ids']
                    answer=tok.decode(tokens[:-1] if result['stopped_on_eos'] else tokens,
                                      skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    out.update(result,given_route=q['given_route'],answer_text=answer)
                else:
                    out.update({k:v[i] for k,v in raw.items()})
                pending.append(out)
            r['completed_samples']=start+len(group)
            if len(pending)==1024 or r['completed_samples']==len(rows):
                dst=folder/f'chunk_{len(r["shards"]):06d}.parquet'
                write_prediction_shard(dst,pending,schema)
                r['shards'].append(dict(path=str(dst),rows=len(pending),sha256=sha256(dst)))
                pending=[]
                dump_json(a.output/'run.json',r)
        torch.cuda.synchronize(device)


def prediction_rows(a,r,c,tok,rows,e):
    pred=bound_read(a.predictions/'run.json',a.predictions_sha256,e)
    fixed=('kind','city','variant','task','arm','corpus_sha256','verification_sha256','preflight_sha256','seed',
           'split','val_requests','val_support_count','val_layout_sha256','val_prompt_tokens_sha256','training_pairing')
    pairs.require(pred,dict({k:r[k] for k in fixed},status='completed',operation='infer',
                           test_dispatch_allowed=False,completed_samples=len(rows)))
    verify_code(pred,e,paths=sources())
    proof=check_terminal(owned(pred['terminal']),pred['terminal_sha256'],r,e)
    if pred['sft_sha256']!=proof['source_run_sha256'] or pred['gpu_hours']<=0:
        raise ValueError('An actual complete GPU prediction and matching terminal are required')
    generative=r['task']=='given_route'
    if generative and pred['max_new_tokens']!=HORIZON:
        raise ValueError('Generation token cap differs')
    directory=a.predictions/'predictions'
    expected=set()
    collected=[]
    for i,ref in enumerate(pred['shards']):
        path=directory/f'chunk_{i:06d}.parquet'
        if str(path)!=ref['path']:
            raise ValueError('Prediction shard escaped its directory')
        expected.add(path)
        e.check(path,ref['sha256'])
        table=pq.read_table(path)
        if table.schema!=(GENERATION_SCHEMA if generative else DESTINATION_SCHEMA) or table.num_rows!=ref['rows']:
            raise ValueError('Unexpected number or fields of saved predictions')
        collected.extend(table.to_pylist())
    if expected!=set(directory.glob('*.parquet')):
        raise ValueError('Missing or extra prediction files')
    for row,public in zip(collected,rows,strict=True):
        pairs.require(row,{k:public[k] for k in KEYS})
        if generative:
            if row['given_route']!=public['given_route']:
                raise ValueError('Model emitted output differs from its public route binding')
            validate_raw_row(row,tok,pred)
        else:
            validate_destination_row(row,c['num_roads'])
    return pred,collected


def next_scores(c,ids,outputs,e):
    pins=c['pins']
    u,proof=load_stage4_producer(owned(pins['understanding_terminal']),pins['understanding_terminal_sha256'],
                     'stage4_pilot10_understanding_corpora_verification',pairs.CITY,pairs.VARIANT,e)
    d,receipt,gold=label_receipt(pairs.CITY,'next_road','next_road',e)
    label_path=d/'validation_labels.npz'
    if (gold['population_manifest']!=c['population'] or u['population_manifest']!=c['population']
            or proof['source_sha256'][str(label_path)]!=receipt['source_sha256'][str(label_path)]):
        raise ValueError('Frozen next-road labels differ from the paired corpus')
    truth=read_label_split(d,receipt,gold,'validation',ids,e)
    folder,encoded,check=audited_prefix(pairs.CITY,pairs.VARIANT,u['counts'],c['num_roads'],e)
    e.check(check,proof['source_sha256'][str(check)])
    observed=[q for chunk in encoded_chunks(folder,encoded,'validation',e) for q in chunk]
    if [q['traj_id'] for q in observed]!=ids.tolist() or any(
            q['match_status']!=row['match_status'] for q,row in zip(observed,outputs,strict=True)):
        raise ValueError('Scoring requires the exact independent next-road prefix input')
    hashes=np.asarray([q['selected_input_sha256'] for q in observed],dtype='S64')
    return next_road_accuracy(truth,ids,hashes,[q['top_road_ids'] for q in outputs],c['num_roads'],
                              np.asarray([q['match_status']!='matched' for q in observed]))


def route_scores(c,ids,outputs,e):
    source=pairs.bind(c['pins'],e)['given_route']
    folder,given,_=source
    checked=dict(source_corpus=str(folder),source_sha256=c['source_sha256'],city=pairs.CITY,
                 model_provenance=given['model_provenance'],variant=pairs.VARIANT,population_manifest=c['population'])
    decoder,roads,codec=decoder_assets(checked,e)
    decoded=[decode_row(row,decoder) for row in outputs]
    references=reference_rows(codec,'validation')
    pin(e,codec['evidence'].hashes)
    if [q['traj_id'] for q in references]!=ids.tolist():
        raise ValueError('GPS reference identity differs from emitted conditions')
    return score_generated_population(references,decoded,roads,pairs.CITY)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--operation',choices=('infer','score'),required=True)
    cli.add_argument('--gpu',type=int)
    for n in ('preflight','sft-run','terminal','predictions','output'):
        cli.add_argument('--'+n,type=Path,required=n in ('preflight','output'))
        if n!='output':
            cli.add_argument('--'+n.replace('-run','')+'-sha256',required=n=='preflight')
    a=cli.parse_args()
    gpu=a.operation=='infer'
    if (any((x is not None)!=gpu for x in (a.gpu,a.sft_run,a.sft_sha256,a.terminal,a.terminal_sha256))
            or any((x is not None)==gpu for x in (a.predictions,a.predictions_sha256)) or (gpu and a.gpu<0)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=(str(a.gpu) if gpu else '')):
        cli.error('Use disjoint GPU inference or CPU score inputs and explicit visibility')
    for name in ('preflight','sft_run','terminal','predictions','output'):
        if getattr(a,name) is not None:
            setattr(a,name,owned(getattr(a,name)))
    torch.set_num_threads(2 if gpu else 1)
    hashes={name:sha256(ROOT/name) for name in sources()}
    a.output.mkdir(parents=True,exist_ok=False)
    r=dict(kind=KIND,status='running',operation=a.operation,city=pairs.CITY,variant=pairs.VARIANT,seed=pairs.SEED,
           split='validation',test_dispatch_allowed=False,device='cpu',gpu=a.gpu,git_revision=revision(),
           source_code_sha256=hashes,preflight=str(a.preflight),preflight_sha256=a.preflight_sha256,
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],started_utc=utcnow())
    e=Evidence()
    dump_json(a.output/'run.json',r)
    try:
        c,ids,rows,tok=public(a,r,e)
        if gpu:
            infer(a,r,e,c,rows,tok)
            if any(p.endswith('validation_labels.npz') for p in e.hashes):
                raise ValueError('VAL labels reached GPU inference')
        else:
            pred,outcomes=prediction_rows(a,r,c,tok,rows,e)
            metrics=(next_scores(c,ids,outcomes,e) if r['task']=='next_road' else route_scores(c,ids,outcomes,e))
            labeled=(metrics['has_next_road']['trips'] if r['task']=='next_road' else metrics['requested_samples'])
            if labeled!=r['val_support_count']:
                raise ValueError('Scored support differs from the frozen complete cohort')
            dump_json(a.output/'metrics.json',metrics)
            r.update(metrics=metrics,metrics_sha256=sha256(a.output/'metrics.json'),
                     predictions_sha256=a.predictions_sha256,sft_sha256=pred['sft_sha256'],
                     terminal_sha256=pred['terminal_sha256'])
        e.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('POI VAL implementation changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock=r.pop('_gpu_clock',None)
        r.update(finished_utc=utcnow(),gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
