"""Run public-prefix E4 inference and separately score next-road and native GPS VAL."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessorList

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import (BATCH_SIZE, DESTINATION_SCHEMA, GENERATION_SCHEMA, destination_batch,
                                   emitted_tokens, generation_config, write_prediction_shard)
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_prediction_source import validate_destination_row, validate_raw_row
from .stage2_pilot10_task_corpus import pin, verify_code
from .stage2_sft_source import load_adapter_exact
from .stage2_task_corpus import original_route
from .stage2_text import assistant_prefix, shared_special_tokens
from .stage3_e2_pilot10_route_eval import prompt_batch
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e4_pilot10_student_inputs as aligned
from . import stage3_e4_pilot10_student_sft as sft
from . import stage3_e4_pilot10_train_packet as packet
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .stage3_e_style_pilot10_infer import HORIZON, SAMPLING, PerRequestSampler
from .stage3_e_style_pilot10_score import decoder_assets
from .stage4_pilot10_next_road import next_road_accuracy
from .verify_stage3_e2_pilot10_route_sft import restore_model
from . import verify_stage3_e4_pilot10_student_sft as terminal
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_e4_pilot10_eval'
FIELDS = ('traj_id','prefix_tokens','match_status')


def get_sources(a,e):
    p = aligned.checked(a.packet/'run.json',a.packet_sha256,e)
    aligned.require(p,dict(kind=packet.KIND,status='completed',variant='E3-c',policy=POLICY,seed=SEED,
                           only_train=True,test_dispatch_allowed=False))
    verify_code(p,e,sources=code_paths(packet.__file__))
    d = owned(Path(p['aligned']))
    inputs = aligned.checked(d/'run.json',p['aligned_sha256'],e)
    fixed = dict(city=p['city'],variant='E3-c',seed=SEED,test_dispatch_allowed=False)
    aligned.require(inputs,dict(fixed,kind=aligned.KIND,status='completed',population_manifest=p['population_manifest']))
    verify_code(inputs,e,sources=code_paths(aligned.__file__))
    for name,digest in p['assets'].items():
        e.check(a.packet/name,p['output_sha256'][name])
        if e.hashes[str(a.packet/name)]!=digest:
            raise ValueError('Task tokenizer bytes differ')
    tok = AutoTokenizer.from_pretrained(a.packet/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocab = e.record(a.packet/'shared_vocabulary.json')
    if (vocab['added_tokens']!=shared_special_tokens(p['num_roads'])
            or tok.convert_tokens_to_ids(vocab['added_tokens'])!=vocab['added_ids']
            or len(tok)!=p['vocabulary_size'] or tok.pad_token_id!=tok.eos_token_id or tok.eos_token_id!=151645):
        raise ValueError('Shared original E3-c Qwen tokenizer is required')
    folder,given = packet.generation_source(inputs,e)
    pop = owned(Path(p['population_manifest']))
    proof, = [Path(path) for path in inputs['source_sha256']
              if path.endswith('_verified.json') and 'pilot10_u_corpora' in Path(path).name]
    u = aligned.checked(proof,inputs['source_sha256'][str(proof)],e)
    aligned.require(u,dict(kind='stage4_pilot10_understanding_corpora_verification',status='passed',
                           city=p['city'],variant='E3-c',seed=SEED))
    ids_file = pop/'validation_traj_ids.npy'
    manifest = e.record(pop/'run.json')
    aligned.require(manifest,dict(kind='stage234_pilot10_population',status='completed',city=p['city'],
                                  policy=POLICY,seed=SEED,test_dispatch_allowed=False))
    e.check(ids_file,manifest['output_sha256'][ids_file.name])
    ids = np.load(ids_file,allow_pickle=False)
    return p,inputs,folder,given,u,tok,ids


def requests(a,e,p,inputs,folder,given,u,tok,canonical):
    g = a.task=='given_route'
    population = given['splits']['validation'] if g else inputs['next_road']['validation']
    rows = []
    for key in ('shards',) if g else ('shards','unsupported_shards'):
        for ref in population[key]:
            path = owned(Path(ref['path']))
            digest = (given['output_sha256'][str(path.relative_to(folder))] if g else
                      u['source_sha256'][str(path)])
            if ref['sha256']!=digest or (not g and not path.is_relative_to(Path(u['source_run'])/'next_road'/'validation')):
                raise ValueError('Public prompt artifact belongs to a different task')
            e.check(path,digest)
            source = pq.read_table(path,columns=['traj_id','prompt','prefix_tokens','match_status']).to_pylist()
            if len(source)!=ref['rows']:
                raise ValueError('Public prompt shard source count differs')
            texts = [assistant_prefix(q['prompt']) for q in source]
            ids = tok(texts,truncation=False,add_special_tokens=True)['input_ids']
            for src,tokens in zip(source,ids,strict=True):
                if len(tokens)!=src['prefix_tokens'] or not tokens or len(tokens)+(HORIZON if g else 1)>p['context_capacity']:
                    raise ValueError('Public prefix replay changed positions or context capacity')
                row = {k:src[k] for k in FIELDS}
                row.update(prefix=tokens,has_label=key=='shards')
                if g:
                    row['given_route'] = original_route(src['prompt'],p['num_roads'])
                rows.append(row)
    rows.sort(key=lambda q:q['traj_id'])
    expected = len(canonical) if g else population['eligible']
    if [q['traj_id'] for q in rows]!=canonical.tolist() or sum(q['has_label'] for q in rows)!=expected:
        raise ValueError('Public validation must preserve all requested identities and label coverage')
    digest = hashlib.sha256()
    for q in rows:
        digest.update(json.dumps(q,sort_keys=True,separators=(',',':')).encode()+b'\n')
    return rows,digest.hexdigest()


def model_for_eval(a,e,p,tok):
    proof = aligned.checked(a.terminal,a.terminal_sha256,e)
    want = dict(kind=terminal.KIND,status='passed',run=str(a.sft_run),source_run_sha256=a.sft_sha256,
                city=p['city'],variant='E3-c',arm=a.arm,packet=str(a.packet),packet_sha256=a.packet_sha256,
                seed=SEED,type_evaluation_allowed=False,permissible_evaluation_tasks=list(aligned.TASKS),
                test_dispatch_allowed=False)
    aligned.require(proof,want)
    if not proof['training_audit']['final_adapter_equals_epoch2'] or not proof['synthetic_cache_probe']['finite_logits']:
        raise ValueError('E4 requires independently restored and verified student weights')
    verify_code(proof,e,sources=code_paths(terminal.__file__))
    r = aligned.checked(a.sft_run/'run.json',a.sft_sha256,e)
    aligned.require(r,dict(kind=sft.KIND,status='completed',mode='full',arm=a.arm,city=p['city'],
                           packet_sha256=a.packet_sha256,variant='E3-c',test_dispatch_allowed=False))
    if bind_base(e)!=r['base_model_files_sha256']:
        raise ValueError('Student base model fingerprint differs')
    weights,exported,vocab = adapter_assets(a.sft_run,r,e)
    if (exported.backend_tokenizer.to_str()!=tok.backend_tokenizer.to_str()
            or proof['source_sha256'][str(a.sft_run/'adapter'/'adapter_model.safetensors')]!=
            r['adapter_sha256']['adapter_model.safetensors']):
        raise ValueError('Student adapter or tokenizer used different vocabulary or weights')
    return load_adapter_exact(restore_model(r,vocab),weights),r


def sample_seed(city,trip):
    return int.from_bytes(hashlib.sha256(f'e4-g|{SEED}|{city}|{trip}'.encode()).digest()[:8],'little')>>1


def generate(model,batch,tokenizer,config,device,city):
    seeds = [sample_seed(city,trip) for trip in batch['traj_ids']]
    inputs = batch['input_ids']
    width = inputs.shape[1]
    processors = LogitsProcessorList([PerRequestSampler(seeds,HORIZON,width,device)])
    seq = model.generate(input_ids=inputs,attention_mask=batch['attention_mask'],generation_config=config,
                         logits_processor=processors,logits_to_keep=1,do_sample=False,
                         temperature=1.,top_k=50,top_p=1.).sequences
    if not torch.equal(seq[:,:width],inputs):
        raise ValueError('Given-route generation changed the public prefix')
    for tokens in seq[:,width:].cpu().tolist():
        result = emitted_tokens(tokens,eos_ids=config.eos_token_id,pad_id=config.pad_token_id,capacity=HORIZON)
        atoms = result['generated_token_ids']
        result['answer_text'] = tokenizer.decode(atoms[:-1] if result['stopped_on_eos'] else atoms,
                                                skip_special_tokens=False,clean_up_tokenization_spaces=False)
        yield result


def infer(a,r,p,tok,rows,e):
    model,trained = model_for_eval(a,e,p,tok)
    g = a.task=='given_route'
    val = a.output/'predictions'
    val.mkdir()
    r.update(source_sft_sha256=a.sft_sha256,terminal_sha256=a.terminal_sha256,shards=[],
             training_pairing={k:trained[k] for k in ('planned_updates','shared_task_budget','validated_schedule_sha256')})
    roads = tok.convert_tokens_to_ids([f'<road_{i}>' for i in range(p['num_roads'])])
    cfg = None
    if g:
        core = generation_config(model,tok,HORIZON)
        cfg = GenerationConfig(do_sample=False,num_beams=1,use_cache=True,return_dict_in_generate=True,
                               max_new_tokens=HORIZON,pad_token_id=core.pad_token_id,bos_token_id=core.bos_token_id,
                               eos_token_id=core.eos_token_id)
        r.update(generation_config=cfg.to_dict(),max_new_tokens=HORIZON,sampling=SAMPLING)
    with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        r['_gpu_clock'] = time.monotonic()
        r['device'] = torch.cuda.get_device_name(device)
        model = model.to(device)
        pending = []
        for start in range(0,len(rows),BATCH_SIZE):
            group = rows[start:start+BATCH_SIZE]
            ids,mask = prompt_batch([(q['traj_id'],0,0,q['prefix']) for q in group],tok.pad_token_id,device)
            batch = dict(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).masked_fill(mask==0,0),
                         traj_ids=[q['traj_id'] for q in group])
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                if g:
                    generated = list(generate(model,batch,tok,cfg,device,p['city']))
                else:
                    scores = destination_batch(model,batch,roads)
                    generated = [{k:v[i] for k,v in scores.items()} for i in range(len(group))]
            for q,o in zip(group,generated,strict=True):
                core = {k:q[k] for k in FIELDS}
                if g:
                    core['given_route'] = q['given_route']
                pending.append(dict(core,**o))
            r['completed_samples'] = start+len(group)
            if len(pending)==256 or r['completed_samples']==len(rows):
                path = val/f'chunk_{len(r["shards"]):06d}.parquet'
                write_prediction_shard(path,pending,GENERATION_SCHEMA if g else DESTINATION_SCHEMA)
                r['shards'].append(dict(path=str(path),rows=len(pending),sha256=sha256(path)))
                pending = []
                dump_json(a.output/'run.json',r)
        torch.cuda.synchronize(device)


def read_outputs(a,r,p,tok,requests,e):
    pred = aligned.checked(a.predictions/'run.json',a.predictions_sha256,e)
    expected = {k:r[k] for k in ('kind','city','task','arm','variant','seed','test_dispatch_allowed',
                                 'split','packet_sha256','public_layout_sha256','requested')}
    aligned.require(pred,dict(expected,operation='infer',status='completed',completed_samples=len(requests)))
    verify_code(pred,e,sources=sources())
    generated = a.task=='given_route'
    if generated and (pred['max_new_tokens']!=HORIZON or pred['sampling']!=SAMPLING):
        raise ValueError('Different E4 paired generation cap or sampler')
    rows = []
    all_paths = set()
    for i,artifact in enumerate(pred['shards']):
        path = a.predictions/'predictions'/f'chunk_{i:06d}.parquet'
        if artifact['path']!=str(path):
            raise ValueError('Unexpected saved prediction path')
        all_paths.add(path)
        e.check(path,artifact['sha256'])
        block = pq.read_table(path)
        schema = GENERATION_SCHEMA if generated else DESTINATION_SCHEMA
        if block.num_rows!=artifact['rows'] or not block.schema.equals(schema,check_metadata=False):
            raise ValueError('Different saved E4 prediction ABI')
        rows.extend(block.to_pylist())
    if all_paths!=set((a.predictions/'predictions').glob('*.parquet')):
        raise ValueError('Unexpected output prediction inventory')
    for q,o in zip(requests,rows,strict=True):
        aligned.require(o,{k:q[k] for k in FIELDS})
        if generated:
            if o['given_route']!=q['given_route']:
                raise ValueError('Decoded route condition changed')
            validate_raw_row(o,tok,pred)
        else:
            validate_destination_row(o,p['num_roads'])
    return rows,pred


def next_scores(p,u,rows,outcomes,ids,e):
    path, = [Path(name) for name in u['source_sha256']
             if f"stage4_{p['city']}_pilot10_next_road_" in name and name.endswith('/validation_labels.npz')]
    e.check(path,u['source_sha256'][str(path)])
    with np.load(path,allow_pickle=False) as z:
        targets = {k:z[k] for k in ('traj_ids','road_ids','selected_input_sha256')}
    if not np.array_equal(ids,targets['traj_ids']) or (targets['road_ids']>=0).tolist()!=[q['has_label'] for q in rows]:
        raise ValueError('Independent next-road scoring labels differ from public task eligibility')
    return next_road_accuracy(targets,ids,targets['selected_input_sha256'],[q['top_road_ids'] for q in outcomes],
                              p['num_roads'],np.asarray([q['match_status']!='matched' for q in rows]))


def route_scores(p,inputs,folder,given,outcomes,ids,e):
    c = dict(source_corpus=str(folder),source_sha256=inputs['source_sha256'],city=p['city'],
             model_provenance=given['model_provenance'],variant='E3-c',population_manifest=p['population_manifest'])
    decoder,roads,codec = decoder_assets(c,e)
    refs = reference_rows(codec,'validation')
    if [q['traj_id'] for q in refs]!=ids.tolist():
        raise ValueError('Native reference rows differ from prediction cohort')
    results = [decode_row(row,decoder) for row in outcomes]
    pin(e,codec['evidence'].hashes)
    return score_generated_population(refs,results,roads,p['city'])


def sources():
    return sorted(set(code_paths(__file__))|{
        'third_party/htp/stage3_traj_generation.py','third_party/htp/stage4_evaluation.py'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation',choices=('preflight','infer','score'),required=True)
    p.add_argument('--task',choices=aligned.TASKS,required=True)
    p.add_argument('--arm',choices=aligned.ARMS,required=True)
    p.add_argument('--gpu',type=int)
    paths = ('packet','output','sft-run','terminal','predictions')
    for name in paths:
        p.add_argument('--'+name,type=Path,required=name in ('packet','output'))
        if name!='output':
            p.add_argument('--'+name.replace('-run','')+'-sha256',required=name=='packet')
    a = p.parse_args()
    gpu = a.operation=='infer'
    if (gpu!=(a.gpu is not None) or (gpu and a.gpu<0)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=(str(a.gpu) if gpu else '')
            or gpu!=all((a.sft_run,a.sft_sha256,a.terminal,a.terminal_sha256))
            or (a.operation=='score')!=bool(a.predictions and a.predictions_sha256)):
        p.error('Disjoint inference/score dispatch requires exact sources and visible device')
    for name in paths:
        field = name.replace('-','_')
        if getattr(a,field) is not None:
            setattr(a,field,owned(getattr(a,field)))
    torch.set_num_threads(2 if gpu else 1)
    git = revision()
    code = {x:sha256(ROOT/x) for x in sources()}
    a.output.mkdir(parents=True,exist_ok=False)
    e = Evidence()
    r = dict(kind=KIND,status='running',operation=a.operation,task=a.task,arm=a.arm,variant='E3-c',seed=SEED,
             split='validation',packet=str(a.packet),packet_sha256=a.packet_sha256,git_revision=git,gpu=a.gpu,
             test_dispatch_allowed=False,type_evaluation_allowed=False,source_code_sha256=code,
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json',r)
    try:
        p,inputs,folder,given,u,tok,ids = get_sources(a,e)
        rows,digest = requests(a,e,p,inputs,folder,given,u,tok,ids)
        r.update(city=p['city'],public_layout_sha256=digest,requested=len(rows),labeled=sum(q['has_label'] for q in rows),
                 prefix_tokens=sum(q['prefix_tokens'] for q in rows),max_prefix=max(q['prefix_tokens'] for q in rows),
                 language_request_only=True)
        if gpu:
            infer(a,r,p,tok,rows,e)
        elif a.operation=='score':
            outputs,pred = read_outputs(a,r,p,tok,rows,e)
            values = (next_scores(p,u,rows,outputs,ids,e) if a.task=='next_road' else
                      route_scores(p,inputs,folder,given,outputs,ids,e))
            dump_json(a.output/'metrics.json',values)
            r.update(metrics_sha256=sha256(a.output/'metrics.json'),metrics=values,
                     source_sft_sha256=pred['source_sft_sha256'],predictions_sha256=a.predictions_sha256,
                     terminal_sha256=pred['terminal_sha256'],training_pairing=pred['training_pairing'])
        if a.operation!='score' and any(name.endswith('validation_labels.npz') for name in e.hashes):
            raise ValueError('Inference and preflight inputs cannot access validation answer labels')
        e.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in code.items()):
            raise ValueError('E4 evaluation code changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock',None)
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
