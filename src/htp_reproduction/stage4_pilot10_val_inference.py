"""Run all seven frozen H4 validation tasks with an audited trained adapter."""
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
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, GenerationConfig, set_seed

from .common import ROOT, dump_json, revision, sha256
from . import stage4_pilot10_continuous_inputs as continuous
from . import stage4_pilot10_backbone_initialization as backbone
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage2_inference_core import (COMMON, DESTINATION_SCHEMA, GENERATION_SCHEMA, destination_batch,
                                    destination_ranking, emitted_tokens,
                                    generate_batch, generation_config, write_prediction_shard)
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import pin_owned_files, validate_adapter_config
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage2_sft_core import build_model
from .stage2_sft_source import load_adapter_exact
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS
from .stage4_pilot10_val_inputs import ValidationPacket, model_inputs
from .stage4_pilot10_val_preflight import BATCH_SIZE, CITIES, CLASSIFY, GENERATE, RANK, VARIANTS


DECODER_SCHEMA = pa.schema(COMMON + [
    field for field in GENERATION_SCHEMA if field.name not in {'traj_id', 'prefix_tokens', 'match_status', 'given_route'}
] + [('prompt_sha256', pa.string())])
ROAD_SCHEMA = DESTINATION_SCHEMA.append(pa.field('prompt_sha256', pa.string()))
SHARD_SIZE = 1024


def frozen_eval_plan(a, packet):
    e = packet.evidence
    path = owned(a.val_preflight)
    e.check(path, a.val_preflight_sha256)
    plan = e.record(path)
    if (plan.get('kind') != 'stage4_pilot10_val_preflight' or plan.get('status') != 'completed'
            or plan.get('seed') != 42 or plan.get('test_dispatch_allowed') is not False
            or plan.get('validation_model_calls') != 0 or plan.get('batch_size') != BATCH_SIZE
            or set(plan['arms']) != {c + '/' + v for c in CITIES for v in VARIANTS}
            or set(plan['fixed_reservation']) != set(ALL_TASKS)):
        raise ValueError('Own complete preflight with two cities and all tokenizers required')
    producer = ROOT / 'src/htp_reproduction/stage4_pilot10_val_preflight.py'
    verify_code(plan, e, paths=code_paths(producer))
    proof = plan['arms'][packet.record['city'] + '/' + packet.record['variant']]
    if proof['packet'] != str(packet.root) or proof['packet_sha256'] != packet.digest:
        raise ValueError('Frozen VAL packet was not replayed in the declared preflight')
    for task in ALL_TASKS:
        spec = packet.record['tasks'][task]
        e.check(packet.root / spec['file'], proof['files_sha256'][str(packet.root / spec['file'])])
        reserve = plan['fixed_reservation'][task]
        expected = dict(rows=len(packet.ids), batches=math.ceil(len(packet.ids) / BATCH_SIZE),
                        input_tokens=spec['prefix_tokens'], reserved_output_tokens=reserve)
        if (proof['tasks'][task] != expected or type(reserve) is not int or reserve < 1
                or reserve + spec['max_prefix_tokens'] > packet.record['context_capacity']):
            raise ValueError('Completed VAL replay or output reservation differs')
    return plan['fixed_reservation'], proof['tasks']


def trained_inputs(a, packet):
    e = packet.evidence
    path = owned(a.terminal)
    e.check(path, a.terminal_sha256)
    terminal = e.record(path)
    city, variant = packet.record['city'], packet.record['variant']
    if (terminal.get('kind') != 'stage4_pilot10_joint_sft_terminal' or terminal.get('status') != 'passed'
            or terminal['city'] != city or terminal['variant'] != variant or terminal.get('seed') != 42
            or terminal['arm'] not in ARMS or terminal.get('test_dispatch_allowed') is not False
            or terminal['audit'].get('final_adapter_equals_last_epoch') is not True
            or terminal['audit'].get('optimizer_layout_verified') is not True):
        raise ValueError('Own passed SFT terminal receipt required for this city and tokenizer')
    verifier = ROOT / 'src/htp_reproduction/verify_stage4_pilot10_joint_sft.py'
    verify_code(terminal, e, paths=code_paths(verifier))
    train_path = owned(terminal['sft_run'])
    run_path = train_path / 'run.json'
    e.check(run_path, terminal['sft_run_sha256'])
    trained = e.record(run_path)
    if (trained.get('kind') != 'stage4_pilot10_joint_sft_full' or trained.get('status') != 'completed'
            or trained['city'] != city or trained['variant'] != variant or trained['arm'] != terminal['arm']
            or trained['seed'] != 42 or trained['test_dispatch_allowed'] is not False
            or trained['optimizer_steps'] != terminal['audit']['updates']
            or trained['trained_target_tokens'] != terminal['audit']['target_tokens']):
        raise ValueError('SFT run differs from its terminal audit')
    sampler_path = owned(a.train_packet) / 'run.json'
    expected_sha = trained['contract']['packet_sha256']
    e.check(sampler_path, expected_sha)
    if terminal['source_sha256'].get(str(sampler_path)) != expected_sha:
        raise ValueError('Training packet was not authenticated by the SFT terminal')
    train = e.record(sampler_path)
    tok_files = {n: h for n, h in train['output_sha256'].items() if
                 n.startswith('tokenizer/') or n == 'shared_vocabulary.json'}
    if (train['city'] != city or train['variant'] != variant or not tok_files
            or tok_files != packet.record['tokenizer_files']):
        raise ValueError('TRAIN and VAL have different original tokenizer inventories')
    final = train_path / 'adapter'
    if trained['adapter'] != str(final) or terminal['adapter'] != str(final):
        raise ValueError('Audited adapter must remain owned by its SFT run')
    pin_owned_files(e, final, trained['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json',
        'tokenizer.json', 'tokenizer_config.json'))
    for name, digest in trained['adapter_sha256'].items():
        if terminal['source_sha256'].get(str(final / name)) != digest:
            raise ValueError('A final adapter file was not covered by the terminal')
    base_files = trained['contract']['base_model_sha256']
    actual = {p.name for p in BASE_MODEL.iterdir() if p.is_file() and
              p.suffix in {'.json', '.safetensors', '.txt', '.model'}}
    if actual != set(base_files):
        raise ValueError('Original Qwen3 base inventory differs')
    for name, digest in base_files.items():
        path = BASE_MODEL / name
        if terminal['source_sha256'].get(str(path.resolve())) != digest:
            raise ValueError('Base model file was not covered by the terminal')
        e.check(path, digest)
    vocab_path = final / 'shared_vocabulary.json'
    if e.hashes[str(vocab_path)] != tok_files['shared_vocabulary.json']:
        raise ValueError('Exported road token inventory differs')
    vocab = json.loads(vocab_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(final, local_files_only=True, trust_remote_code=False)
    roads = tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(packet.record['num_roads'])])
    if (len(tokenizer) != packet.record['vocabulary_size'] or tokenizer.pad_token_id != packet.record['pad_token_id']
            or len(set(roads)) != len(roads) or tokenizer.unk_token_id in roads):
        raise ValueError('Actual VAL road token mapping or pad ID differs')
    if terminal.get('continuous_inputs') != trained['contract'].get('continuous_inputs'):
        raise ValueError('Independently certified trajectory input representation required')
    prior = trained['contract'].get('backbone_initialization')
    if prior != terminal.get('backbone_initialization'):
        raise ValueError('Independently certified frozen backbone initialization required')
    if prior is None:
        model, layout = build_model(BASE_MODEL, vocab, torch.device('cpu'))
    else:
        model, layout = backbone.build(BASE_MODEL, vocab, torch.device('cpu'), prior)
    if layout != trained['model']:
        raise ValueError('Fresh Qwen parameter layout differs from the audited adapter')
    validate_adapter_config(model, final)
    state = load_file(str(final / 'adapter_model.safetensors'), device='cpu')
    return load_adapter_exact(model, state), tokenizer, roads, trained


def generation_for_task(model, tokenizer, task, reserve):
    if task in GENERATE:
        return generation_config(model, tokenizer, reserve)
    if task in RANK and reserve == 1:
        return None
    if task not in CLASSIFY:
        raise ValueError('Known H4 output policy required')
    base = generation_config(model, tokenizer, reserve)
    return GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
                            max_new_tokens=reserve, eos_token_id=base.eos_token_id, pad_token_id=base.pad_token_id,
                            bos_token_id=base.bos_token_id, use_cache=True, return_dict_in_generate=True)


def predict_batch(model, tokenizer, task, rows, packet, reserve, config, roads, device, binder=None):
    batch = model_inputs(rows, packet, reserve, device)
    metadata = [{k: row[k] for k in ('traj_id', 'prefix_tokens', 'match_status', 'prompt_sha256')} for row in rows]
    trip_ids = [row['traj_id'] for row in rows]
    embeddings, changed_slots = None, 0
    if binder is not None and task in binder.tasks:
        requests = [(task, row['traj_id'], row['prefix_tokens']) for row in rows]
        embeddings, changed_slots = binder.embed_with_count(
            model.get_input_embeddings(), batch['input_ids'], batch['attention_mask'], requests, left_pad=True)
    if task in RANK:
        if embeddings is None:
            values = destination_batch(model, dict(batch, traj_ids=trip_ids), roads)
        else:
            out = model(inputs_embeds=embeddings, attention_mask=batch['attention_mask'],
                        position_ids=batch['position_ids'], use_cache=False, return_dict=True, logits_to_keep=1)
            if out.logits.ndim != 3 or out.logits.shape[:2] != (len(rows), 1):
                raise ValueError('Exactly one next-token distribution per observed prefix required')
            values = destination_ranking(out.logits[:, 0], roads)
        for row, candidate in zip(metadata, zip(*values.values(), strict=True), strict=True):
            row.update(zip(values, candidate, strict=True))
    else:
        if task in CLASSIFY:
            ids = batch['input_ids']
            inputs = {} if embeddings is None else {'inputs_embeds': embeddings}
            output = model.generate(input_ids=ids, attention_mask=batch['attention_mask'], generation_config=config,
                                    **inputs, do_sample=False, temperature=1., top_k=50, top_p=1.,
                                    logits_to_keep=1).sequences
            width = ids.shape[1]
            if output.ndim != 2 or len(output) != len(rows) or not torch.equal(output[:, :width], ids):
                raise ValueError('Prefix and request order must be retained through cached generation')
            pred = [emitted_tokens(value, eos_ids=config.eos_token_id, pad_id=config.pad_token_id, capacity=reserve)
                    for value in output[:, width:].cpu().tolist()]
        else:
            pred = generate_batch(model, dict(batch, traj_ids=trip_ids), config)
        for row, decoded in zip(metadata, pred, strict=True):
            tokens = decoded['generated_token_ids']
            answer = tokenizer.decode(tokens[:-1] if decoded['stopped_on_eos'] else tokens,
                                      skip_special_tokens=False, clean_up_tokenization_spaces=False)
            row.update(decoded, answer_text=answer)
    return metadata, int(batch['input_ids'].numel()), changed_slots


def infer_task(model, tokenizer, task, packet, reserve, roads, device, folder, progress, binder=None):
    folder.mkdir()
    config = generation_for_task(model, tokenizer, task, reserve)
    schema = ROAD_SCHEMA if task in RANK else DECODER_SCHEMA
    set_seed(42)
    pending = []
    shards = []
    completed = input_tokens = output_tokens = eos_stopped = capped = continuous_slots = 0
    gpu_seconds = 0.
    journal = folder / 'batches.jsonl'

    def flush():
        path = folder / f'chunk_{len(shards):06d}.parquet'
        write_prediction_shard(path, pending, schema)
        shards.append(dict(path=str(path), rows=len(pending), sha256=sha256(path)))
        pending.clear()

    with journal.open('x') as log:
        for index, rows in enumerate(packet.batches(task, BATCH_SIZE), 1):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.monotonic()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                records, padded, slots = predict_batch(
                    model, tokenizer, task, rows, packet, reserve, config, roads, device, binder)
            continuous_slots += slots
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            seconds = time.monotonic() - start
            n_input = sum(row['prefix_tokens'] for row in records)
            n_output = sum(row['generated_tokens'] for row in records) if config is not None else None
            if config is not None:
                output_tokens += n_output
                eos_stopped += sum(row['stopped_on_eos'] for row in records)
                capped += sum(row['hit_generation_cap'] for row in records)
            completed += len(records)
            input_tokens += n_input
            gpu_seconds += seconds
            pending.extend(records)
            if len(pending) == SHARD_SIZE:
                flush()
            event = dict(batch=index, samples=len(records), completed_samples=completed, prefix_tokens=n_input,
                         output_tokens=n_output, padded_input_slots=padded, inference_seconds=seconds,
                         first_traj_id=records[0]['traj_id'], last_traj_id=records[-1]['traj_id'])
            log.write(json.dumps(event, allow_nan=False) + '\n')
            log.flush()
            if index == 1 or index % 20 == 0:
                progress.update(task=task, batch=index, completed_samples=completed)
                print(json.dumps(dict(task=task, **event)), flush=True)
    if pending:
        flush()
    actual = np.concatenate([pq.read_table(item['path'], columns=['traj_id'])['traj_id'].to_numpy() for item in shards])
    if not np.array_equal(actual, packet.ids):
        raise ValueError('Expected exact canonical predictions for every VAL request')
    stats = dict(rows=completed, batches=index, input_tokens=input_tokens, reserved_output_tokens=reserve)
    if binder is not None:
        if task in binder.tasks and continuous_slots != binder.proof['splits']['validation'][task]['replaced_prompt_slots']:
            raise ValueError('Generated VAL did not use every planned continuous prompt slot')
        stats['continuous_prompt_slots'] = continuous_slots
    return dict(stats, mean_input_tokens=input_tokens / completed, inference_seconds=gpu_seconds,
                mean_inference_seconds_per_trip=gpu_seconds / completed,
                output_tokens=output_tokens if config else None,
                mean_output_tokens=output_tokens / completed if config else None,
                eos_stopped_samples=eos_stopped if config else None,
                capped_samples=capped if config else None,
                generation_config=config.to_dict() if config else None, shards=shards,
                journal_sha256=sha256(journal))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('val-packet', 'val-preflight', 'train-packet', 'terminal', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    for key in ('val-packet-sha256', 'val-preflight-sha256', 'terminal-sha256'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--gpu', required=True, type=int)
    a = p.parse_args()
    if a.gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.gpu):
        p.error('Set CUDA_VISIBLE_DEVICES to the specified single idle GPU')
    torch.set_num_threads(2)
    out = owned(a.output)
    hashes = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_val_inference', status='running', split='validation', seed=42,
             test_dispatch_allowed=False, git_revision=revision(), gpu=a.gpu, source_code_sha256=hashes,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat(), tasks={}, progress={})
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'run.json', r)
    gpu_start = None
    try:
        packet = ValidationPacket(a.val_packet, a.val_packet_sha256)
        budgets, expected = frozen_eval_plan(a, packet)
        model, tokenizer, roads, trained = trained_inputs(a, packet)
        input_contract = trained['contract'].get('continuous_inputs')
        binder = None
        if input_contract is not None:
            binder = continuous.matched_inputs(input_contract, trained['contract']['packet_sha256'], packet.digest,
                                                'validation', packet.evidence)
            r['continuous_inputs'] = input_contract
        r.update(city=trained['city'], variant=trained['variant'], arm=trained['arm'],
                 source_sft_git=trained['git_revision'], fixed_reservation=budgets, batch_size=BATCH_SIZE,
                 val_packet=str(packet.root), val_packet_sha256=packet.digest,
                 val_preflight=str(owned(a.val_preflight)), val_preflight_sha256=a.val_preflight_sha256,
                 sft_terminal=str(owned(a.terminal)), sft_terminal_sha256=a.terminal_sha256,
                 total_requested_predictions=len(packet.ids) * len(ALL_TASKS))
        with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
            r['launch_idle_recheck'] = idle_unreserved(a.gpu)
            gpu_start = time.monotonic()
            device = torch.device('cuda:0')
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
            model = model.to(device)
            if model.training or any(p.requires_grad for p in model.parameters()) or not model.config.use_cache:
                raise ValueError('Inference requires the frozen audited adapter with generation cache')
            r.update(device=dict(name=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
                                 torch=str(torch.__version__), cuda=torch.version.cuda, sdpa='math'))
            for task in ALL_TASKS:
                result = infer_task(model, tokenizer, task, packet, budgets[task], roads,
                                    device, out / task, r['progress'], binder)
                if {k: result[k] for k in expected[task]} != expected[task]:
                    raise ValueError('Real inference materially differs from frozen VAL preflight')
                r['tasks'][task] = result
                dump_json(out / 'run.json', r)
            r['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated(device)
        packet.evidence.recheck()
        if any(sha256(ROOT / n) != digest for n, digest in hashes.items()):
            raise ValueError('VAL inference source changed')
        r.update(status='completed', source_sha256=packet.evidence.hashes,
                 output_sha256={str(p.relative_to(out)): sha256(p) for p in out.rglob('*') if
                                p.is_file() and p.name != 'run.json'})
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 gpu_hours=0 if gpu_start is None else (time.monotonic() - gpu_start) / 3600)
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
