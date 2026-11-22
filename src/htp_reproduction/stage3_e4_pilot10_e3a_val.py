"""Run E3-a E4 on four frozen VAL tasks with separate prompt and label access."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, GenerationConfig

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage234_pilot10 import POLICY
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import generation_config, write_prediction_shard
from .stage2_pilot10_decoded_source import validate_decoded_support
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_prediction_source import validate_destination_row
from .stage2_pilot10_task_corpus import pin, verify_code
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e4_pilot10_e3a_packet as pack
from . import stage3_e4_pilot10_e3a_sft as train
from .stage3_e4_pilot10_eval import generate
from .stage3_e4_pilot10_student_inputs import ARMS, checked, require
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .stage3_e_style_pilot10_infer import HORIZON, SAMPLING
from .stage3_e_style_pilot10_score import decoder_assets
from .stage4_pilot10_classification import class_scores
from .stage4_pilot10_g_score_run import write_decoded
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_next_road import next_road_accuracy
from .stage4_pilot10_u_source import audited_prefix, encoded_chunks, label_receipt, read_label_split
from .stage4_pilot10_val_inference import DECODER_SCHEMA, SHARD_SIZE, infer_task
from .stage4_pilot10_val_inputs import ValidationPacket, model_inputs
from .stage4_pilot10_val_predictions import ValidationPredictions
from .stage4_pilot10_val_preflight import BATCH_SIZE, replay
from .verify_stage3_e2_pilot10_route_sft import restore_model
from . import verify_stage3_e4_pilot10_e3a_sft as terminal
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_e4_pilot10_e3a_val'
BINARY = ('congestion', 'abnormal_stop')
RESERVE = {pack.GENERATE:HORIZON, 'next_road':1, **dict.fromkeys(BINARY,8)}
IDENTITY = ('traj_id','prefix_tokens','match_status','prompt_sha256')
PAIRING = ('planned_updates','shared_task_budget','validated_schedule_sha256')


def sources():
    return sorted(set(code_paths(__file__))|{
        'third_party/htp/stage3_traj_generation.py','third_party/htp/stage4_evaluation.py'})


def inputs(a):
    packet = ValidationPacket(a.val_packet,a.val_packet_sha256)
    e = packet.evidence
    p = checked(a.train_packet/'run.json',a.train_packet_sha256,e)
    city = packet.record['city']
    require(p,dict(kind=pack.KIND,status='completed',variant=pack.VARIANT,city=city,seed=SEED,
                   policy=POLICY,data_fraction=.1,only_train=True,test_dispatch_allowed=False,
                   shared_tasks=list(pack.TASKS),excluded_evaluation_tasks=list(pack.EVAL_EXCLUDED)))
    verify_code(p,e,sources=code_paths(pack.__file__))
    require(packet.record,dict(variant=pack.VARIANT,num_roads=p['num_roads'],
                               vocabulary_size=p['vocabulary_size'],pad_token_id=p['pad_token_id'],
                               context_capacity=p['context_capacity']))
    validation_ids = owned(p['population_manifest'])/'validation_traj_ids.npy'
    e.check(validation_ids,packet.record['source_sha256'][str(validation_ids)])
    if not np.array_equal(np.load(validation_ids,allow_pickle=False),packet.ids):
        raise ValueError('TRAIN and VAL population manifests differ')
    tok_files = {name:digest for name,digest in p['output_sha256'].items()
                 if name.startswith('tokenizer/') or name=='shared_vocabulary.json'}
    if tok_files != packet.record['tokenizer_files']:
        raise ValueError('TRAIN and VAL Qwen tokenizer bytes differ')
    for name,digest in tok_files.items():
        e.check(a.train_packet/name,digest)
    tok = AutoTokenizer.from_pretrained(a.train_packet/'tokenizer',local_files_only=True,trust_remote_code=False)
    roads = tok.convert_tokens_to_ids([f'<road_{i}>' for i in range(p['num_roads'])])
    if (len(tok) != p['vocabulary_size'] or tok.eos_token_id != p['eos_token_id']
            or tok.pad_token_id != p['pad_token_id'] or not np.all(np.diff(roads)==1)
            or tok.unk_token_id in roads):
        raise ValueError('Actual E3-a tokenizer differs from its public token contract')
    for task in pack.TASKS:
        spec = packet.record['tasks'][task]
        require(spec,dict(requested=p['validation_requested'][task],labeled_for_scoring=p['validation_supported'][task]))
        if spec['max_prefix_tokens']+RESERVE[task]>p['context_capacity']:
            raise ValueError('Fixed E4 generation/ranking reserve does not fit')
    return packet,p,tok,roads


def check_terminal(path,digest,p,r,e):
    proof = checked(path,digest,e)
    require(proof,dict(kind=terminal.KIND,status='passed',city=p['city'],variant=pack.VARIANT,arm=r['arm'],
                       packet=r['train_packet'],packet_sha256=r['train_packet_sha256'],seed=SEED,
                       type_evaluation_allowed=False,permissible_evaluation_tasks=list(pack.TASKS),
                       test_dispatch_allowed=False,validated_schedule_sha256=p['output_sha256']['schedule.npy']))
    audit = proof['training_audit']
    require(audit,dict(steps=p['planned_updates'],final_adapter_equals_epoch2=True,optimizer_layout_verified=True))
    if proof['synthetic_cache_probe']['finite_logits'] is not True:
        raise ValueError('Passed restored student forward required')
    verify_code(proof,e,sources=code_paths(terminal.__file__))
    return proof


def student(a,p,r,tok,e):
    proof = check_terminal(a.terminal,a.terminal_sha256,p,r,e)
    require(proof,dict(run=str(a.sft_run),source_run_sha256=a.sft_sha256))
    trained = checked(a.sft_run/'run.json',a.sft_sha256,e)
    require(trained,dict(kind=train.KIND,status='completed',mode='full',city=p['city'],variant=pack.VARIANT,
                         arm=a.arm,packet_sha256=a.train_packet_sha256,test_dispatch_allowed=False,
                         planned_updates=p['planned_updates'],shared_task_budget=p['training_packets'],
                         validated_schedule_sha256=p['output_sha256']['schedule.npy']))
    verify_code(trained,e,sources=code_paths(train.__file__))
    if bind_base(e)!=trained['base_model_files_sha256']:
        raise ValueError('Base Qwen fingerprint differs from the audited student')
    weights,exported,vocab = adapter_assets(a.sft_run,trained,e)
    path = str(a.sft_run/'adapter'/'adapter_model.safetensors')
    if (exported.backend_tokenizer.to_str()!=tok.backend_tokenizer.to_str()
            or proof['source_sha256'][path]!=e.hashes[path]):
        raise ValueError('Restored adapter or tokenizer differs from its terminal')
    r.update(source_sft_sha256=a.sft_sha256,sft_terminal=str(a.terminal),sft_terminal_sha256=a.terminal_sha256,
             training_pairing={key:trained[key] for key in PAIRING})
    return load_adapter_exact(restore_model(trained,vocab),weights)


def generate_task(model,tok,packet,folder,r,device):
    folder.mkdir()
    core = generation_config(model,tok,HORIZON)
    cfg = GenerationConfig(do_sample=False,num_beams=1,use_cache=True,return_dict_in_generate=True,
                           max_new_tokens=HORIZON,pad_token_id=core.pad_token_id,bos_token_id=core.bos_token_id,
                           eos_token_id=core.eos_token_id)
    journal = folder/'batches.jsonl'
    pending,shards = [],[]
    seen = total = batches = generated_tokens = eos = capped = 0
    inference_seconds = 0.

    def flush():
        path = folder/f'chunk_{len(shards):06d}.parquet'
        write_prediction_shard(path,pending,DECODER_SCHEMA)
        shards.append(dict(path=str(path),rows=len(pending),sha256=sha256(path)))
        pending.clear()

    with journal.open('x') as f:
        for batches,rows in enumerate(packet.batches(pack.GENERATE,BATCH_SIZE),1):
            batch = dict(model_inputs(rows,packet,HORIZON,device),traj_ids=[q['traj_id'] for q in rows])
            torch.cuda.synchronize(device)
            t = time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                generated = list(generate(model,batch,tok,cfg,device,r['city']))
            torch.cuda.synchronize(device)
            seconds = time.monotonic()-t
            inference_seconds += seconds
            batch_tokens = sum(o['generated_tokens'] for o in generated)
            generated_tokens += batch_tokens
            eos += sum(o['stopped_on_eos'] for o in generated)
            capped += sum(o['hit_generation_cap'] for o in generated)
            pending.extend(dict({k:q[k] for k in IDENTITY},**o) for q,o in zip(rows,generated,strict=True))
            seen += len(rows)
            total += sum(q['prefix_tokens'] for q in rows)
            if len(pending)==SHARD_SIZE:
                flush()
            line = dict(task=pack.GENERATE,batch=batches,samples=len(rows),completed_samples=seen,
                        first_traj_id=rows[0]['traj_id'],last_traj_id=rows[-1]['traj_id'],
                        output_tokens=batch_tokens,inference_seconds=seconds)
            f.write(json.dumps(line)+'\n')
            f.flush()
            if batches==1 or batches%20==0:
                print(line,flush=True)
    if pending:
        flush()
    return dict(rows=seen,batches=batches,input_tokens=total,reserved_output_tokens=HORIZON,shards=shards,
                journal_sha256=sha256(journal),generation_config=cfg.to_dict(),sampling=SAMPLING,
                output_tokens=generated_tokens,eos_stopped_samples=eos,capped_samples=capped,
                inference_seconds=inference_seconds)


def infer(a,r,packet,p,tok,roads):
    model = student(a,p,r,tok,packet.evidence)
    progress = {}
    with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH),torch.inference_mode():
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        r['_gpu_clock'] = time.monotonic()
        r['device'] = torch.cuda.get_device_name(device)
        model = model.to(device).eval()
        r['tasks'] = {}
        for task in pack.TASKS:
            folder = a.output/task
            if task==pack.GENERATE:
                record = generate_task(model,tok,packet,folder,r,device)
            else:
                record = infer_task(model,tok,task,packet,RESERVE[task],roads,device,folder,progress)
            require(record,r['prompt_contract'][task])
            r['tasks'][task] = record
            dump_json(a.output/'run.json',r)
        torch.cuda.synchronize(device)
    r['output_sha256'] = {str(q.relative_to(a.output)):sha256(q)
                          for q in a.output.rglob('*') if q.is_file() and q.name!='run.json'}


def outputs(a,r,packet,p,tok):
    e = packet.evidence
    pred = checked(a.predictions/'run.json',a.predictions_sha256,e)
    equal = ('kind','city','arm','variant','seed','split','train_packet_sha256','val_packet_sha256',
             'test_dispatch_allowed','type_evaluation_allowed','prompt_contract')
    require(pred,dict({k:r[k] for k in equal},operation='infer',status='completed',excluded_evaluation_tasks=list(pack.EVAL_EXCLUDED)))
    if pred['gpu_hours']<=0 or set(pred['tasks'])!=set(pack.TASKS):
        raise ValueError('Complete actual four-task GPU emission required')
    verify_code(pred,e,sources=sources())
    terminal_path = owned(pred['sft_terminal'])
    proof = check_terminal(terminal_path,pred['sft_terminal_sha256'],p,r,e)
    if (pred['source_sft_sha256']!=proof['source_run_sha256'] or pred['training_pairing']!=dict(
            planned_updates=p['planned_updates'],shared_task_budget=p['training_packets'],
            validated_schedule_sha256=p['output_sha256']['schedule.npy'])):
        raise ValueError('Produced VAL axes differ from its frozen training arm and schedule')
    exact = {str(q.relative_to(a.predictions)) for q in a.predictions.rglob('*') if q.is_file() and q.name!='run.json'}
    if exact != set(pred['output_sha256']):
        raise ValueError('Missing or extra prediction artifacts')
    for name,digest in pred['output_sha256'].items():
        path = owned(a.predictions/name)
        if path != a.predictions/name or not path.is_relative_to(a.predictions):
            raise ValueError('Prediction file escaped inference output')
        e.check(path,digest)
    for task,spec in pred['tasks'].items():
        require(spec,r['prompt_contract'][task])
    if pred['tasks'][pack.GENERATE]['sampling']!=SAMPLING:
        raise ValueError('Frozen given-route sampler differs')
    return E4Predictions(a.predictions,pred,packet,tok),pred


class E4Predictions(ValidationPredictions):
    def __init__(self,root,record,packet,tokenizer):
        self.root,self.record,self.packet,self.tokenizer = root,record,packet,tokenizer
        self.evidence = packet.evidence


def label_source(packet,p,stem,kind,certification):
    city = p['city']
    path = ROOT/'artifacts/checks'/f'stage4_{city}_pilot10_{stem}_seed42_20261122_attempt1_verified.json'
    e = packet.evidence
    e.check(path,certification[str(path)])
    folder,proof,source = label_receipt(city,stem,kind,e)
    leaf = folder/'validation_labels.npz'
    if certification[str(leaf)]!=proof['source_sha256'][str(leaf)]:
        raise ValueError('Scoring labels differ from the public corpus independent verification')
    return source,read_label_split(folder,proof,source,'validation',packet.ids,e)


def understand(packet,p,predictions):
    e = packet.evidence
    city = p['city']
    proof_path = ROOT/'artifacts/checks'/f'stage4_{city}_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json'
    digest = packet.record['source_sha256'][str(proof_path)]
    if digest != p['understanding_proof_sha256']:
        raise ValueError('Understanding label contract changed since TRAIN')
    corpus,proof = load_stage4_producer(proof_path,digest,'stage4_pilot10_understanding_corpora_verification',
                                       city,pack.VARIANT,e)
    require(corpus,dict(population_manifest=p['population_manifest']))
    certification = proof['source_sha256']
    next_source,target = label_source(packet,p,'next_road','next_road',certification)
    rhythm_source,rhythm = label_source(packet,p,'rhythm_labels','rhythm',certification)
    if (next_source['population_manifest']!=p['population_manifest']
            or rhythm_source['population']!=p['population_manifest']):
        raise ValueError('Scoring labels use a different pilot population')
    folder,encoded,check = audited_prefix(city,pack.VARIANT,corpus['counts'],p['num_roads'],e)
    e.check(check,certification[str(check)])
    observed = [q for chunk in encoded_chunks(folder,encoded,'validation',e) for q in chunk]
    matches = [q['match_status'] for q in observed]
    emitted = predictions.rows('next_road')
    if ([q['traj_id'] for q in observed]!=packet.ids.tolist() or matches!=[q['match_status'] for q in emitted]):
        raise ValueError('Independently encoded VAL prefixes differ')
    prefix_hashes = np.asarray([q['selected_input_sha256'] for q in observed],dtype='S64')
    for row in emitted:
        validate_destination_row(row,p['num_roads'])
    result = dict(next_road=next_road_accuracy(target,packet.ids,prefix_hashes,
                  [q['top_road_ids'] for q in emitted],p['num_roads'],np.asarray([m!='matched' for m in matches])))
    if result['next_road']['has_next_road']['trips']!=p['validation_supported']['next_road']:
        raise ValueError('Next-road label denominator changed')
    for index,task in enumerate(BINARY):
        result[task] = class_scores(packet.ids,rhythm['labels'][:,index],[0,1],predictions.rows(task))
        if result[task]['labeled']!=p['validation_supported'][task]:
            raise ValueError('Rhythm proxy label denominator changed')
    return result


def route_score(a,packet,p,roads,predictions):
    e = packet.evidence
    folder = owned(p['given_run'])
    source = e.record(folder/'run.json')
    c = dict(source_corpus=str(folder),source_sha256=packet.record['source_sha256'],city=p['city'],
             model_provenance=source['model_provenance'],variant=pack.VARIANT,population_manifest=p['population_manifest'])
    decoder,road_table,codec = decoder_assets(c,e)
    decoded = []
    requests = (q for batch in packet.batches(pack.GENERATE,BATCH_SIZE) for q in batch)
    for row,q in zip(predictions.rows(pack.GENERATE),requests,strict=True):
        route = [token-roads[0] for token in q['input_ids'] if roads[0]<=token<=roads[-1]]
        raw = {key:row[key] for key in ('traj_id','answer_text','stopped_on_eos','hit_generation_cap','generated_tokens')}
        raw['given_route'] = route
        output = decode_row(raw,decoder)
        validate_decoded_support(output,raw,num_roads=p['num_roads'],city=p['city'],variant=pack.VARIANT)
        decoded.append(output)
    references = reference_rows(codec,'validation')
    pin(e,codec['evidence'].hashes)
    if [q['traj_id'] for q in references]!=packet.ids.tolist():
        raise ValueError('GPS reference cohort differs')
    stored = write_decoded(a.output,pack.GENERATE,decoded)
    scores = score_generated_population(references,decoded,road_table,p['city'])
    if scores['requested_samples']!=len(packet.ids) or scores['statuses']!=stored['statuses']:
        raise ValueError('Scorer lost requested trajectories')
    return scores,stored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--operation',choices=('preflight','infer','score'),required=True)
    cli.add_argument('--arm',choices=ARMS)
    cli.add_argument('--gpu',type=int)
    paths = ('train-packet','val-packet','preflight','sft-run','terminal','predictions','output')
    for name in paths:
        cli.add_argument('--'+name,type=Path,required=name in ('train-packet','val-packet','output'))
        if name!='output':
            cli.add_argument('--'+name.replace('-run','')+'-sha256',required=name in ('train-packet','val-packet'))
    a = cli.parse_args()
    gpu = a.operation=='infer'
    scoring = a.operation=='score'
    infer_fields = (a.gpu,a.preflight,a.preflight_sha256,a.sft_run,a.sft_sha256,a.terminal,a.terminal_sha256)
    scoring_fields = (a.predictions,a.predictions_sha256)
    if (any((x is not None)!=gpu for x in infer_fields)
            or any((x is not None)!=scoring for x in scoring_fields) or bool(a.arm)!=(gpu or scoring)
            or (gpu and a.gpu<0) or os.environ.get('CUDA_VISIBLE_DEVICES')!=(str(a.gpu) if gpu else '')):
        cli.error('Choose disjoint preflight, GPU inference or CPU scoring inputs')
    for name in paths:
        field = name.replace('-','_')
        if getattr(a,field) is not None:
            setattr(a,field,owned(getattr(a,field)))
    torch.set_num_threads(2 if gpu else 1)
    hashes = {name:sha256(ROOT/name) for name in sources()}
    a.output.mkdir(parents=True,exist_ok=False)
    r = dict(kind=KIND,status='running',operation=a.operation,variant=pack.VARIANT,arm=a.arm,
             seed=SEED,split='validation',gpu=a.gpu,device='cpu',test_dispatch_allowed=False,
             type_evaluation_allowed=False,excluded_evaluation_tasks=list(pack.EVAL_EXCLUDED),
             train_packet=str(a.train_packet),train_packet_sha256=a.train_packet_sha256,
             val_packet=str(a.val_packet),val_packet_sha256=a.val_packet_sha256,
             git_revision=revision(),source_code_sha256=hashes,
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json',r)
    try:
        packet,p,tok,roads = inputs(a)
        e = packet.evidence
        expected = {}
        for task in pack.TASKS:
            spec = packet.record['tasks'][task]
            expected[task] = dict(rows=len(packet.ids),batches=math.ceil(len(packet.ids)/BATCH_SIZE),
                                  input_tokens=spec['prefix_tokens'],reserved_output_tokens=RESERVE[task])
        r.update(city=p['city'],prompt_contract=expected,validation_supported=p['validation_supported'])
        if gpu:
            proof = checked(a.preflight/'run.json',a.preflight_sha256,e)
            fixed = ('kind','city','variant','seed','split','train_packet_sha256','val_packet_sha256',
                     'prompt_contract','validation_supported','test_dispatch_allowed')
            require(proof,dict({k:r[k] for k in fixed},operation='preflight',status='completed'))
            verify_code(proof,e,sources=sources())
            r['preflight_sha256'] = a.preflight_sha256
            infer(a,r,packet,p,tok,roads)
        elif scoring:
            predictions,pred = outputs(a,r,packet,p,tok)
            scores = understand(packet,p,predictions)
            scores[pack.GENERATE],decoded = route_score(a,packet,p,roads,predictions)
            dump_json(a.output/'metrics.json',scores)
            r.update(metrics=scores,metrics_sha256=sha256(a.output/'metrics.json'),decoded=decoded,
                     predictions_sha256=a.predictions_sha256,**{k:pred[k] for k in
                     ('training_pairing','source_sft_sha256','sft_terminal_sha256')})
        else:
            if {t:replay(packet,t,RESERVE[t]) for t in pack.TASKS}!=expected:
                raise ValueError('Actual left-padded prompts differ from declared complete budget')
        if any('/travel_type/' in name or name.endswith('/type_labels/validation_labels.npz')
               or ('_type_labels_' in name and name.endswith('/validation_labels.npz')) for name in e.hashes):
            raise ValueError('E4 may not consume held-out travel-type labels')
        if not scoring and any(name.endswith('/validation_labels.npz') for name in e.hashes):
            raise ValueError('Blind E4 preflight or inference consumed VAL labels')
        e.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('E4 VAL code changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock',None)
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__ == '__main__':
    main()
