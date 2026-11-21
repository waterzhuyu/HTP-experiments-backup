"""Read only validation predictions paired exactly to their sealed prompts."""
import json
import math
from types import SimpleNamespace

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT
from .h1_sources import Evidence
from .stage2_inference_core import emitted_tokens
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS
from .stage4_pilot10_od_corpus import artifact_for
from .stage4_pilot10_val_inference import (DECODER_SCHEMA, ROAD_SCHEMA, SHARD_SIZE, frozen_eval_plan)
from .stage4_pilot10_val_inputs import ValidationPacket
from .stage4_pilot10_val_preflight import BATCH_SIZE, RANK


class ValidationPredictions:
    def __init__(self, directory, digest):
        self.root = owned(directory)
        path = self.root / 'run.json'
        e = Evidence()
        e.check(path, digest)
        run = e.record(path)
        if (run.get('kind') != 'stage4_pilot10_val_inference' or run.get('status') != 'completed'
                or run.get('seed') != 42 or run.get('split') != 'validation' or run.get('gpu_hours', 0) <= 0
                or run.get('test_dispatch_allowed') is not False or run.get('arm') not in ARMS
                or set(run['tasks']) != set(ALL_TASKS)):
            raise ValueError('Own complete seven-task GPU predictions required')
        module = ROOT / 'src/htp_reproduction/stage4_pilot10_val_inference.py'
        verify_code(run, e, paths=code_paths(module))
        self.packet = ValidationPacket(run['val_packet'], run['val_packet_sha256'])
        city, variant = self.packet.record['city'], self.packet.record['variant']
        if (city != run['city'] or variant != run['variant']
                or run['total_requested_predictions'] != len(self.packet.ids) * len(ALL_TASKS)):
            raise ValueError('Inference scope differs from its frozen VAL population')
        opts = SimpleNamespace(val_preflight=run['val_preflight'], val_preflight_sha256=run['val_preflight_sha256'])
        budgets, expected = frozen_eval_plan(opts, self.packet)
        if budgets != run['fixed_reservation'] or run['batch_size'] != BATCH_SIZE:
            raise ValueError('Recorded inference budgets differ')
        if any({key: run['tasks'][task][key] for key in counts} != counts for task, counts in expected.items()):
            raise ValueError('Recorded inference coverage differs')
        e.check(owned(run['sft_terminal']), run['sft_terminal_sha256'])
        inventory = {str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file() and p != path}
        if inventory != set(run['output_sha256']):
            raise ValueError('Missing or extra inference files')
        for name, checksum in run['output_sha256'].items():
            target = self.root / name
            if target.resolve() != target:
                raise ValueError('Inference files must remain in their own directory')
            e.check(target, checksum)
        self.evidence = self.packet.evidence
        self.evidence.hashes.update(e.hashes)
        self.record = run
        self.tokenizer = None

    def load_tokenizer(self):
        if self.tokenizer is None:
            city, variant = self.record['city'], self.record['variant'].lower().replace('-', '')
            folder = artifact_for('stage2_tasks', f'stage2_{city}_{variant}_pilot10_given_route_corpus_seed42_attempt1')
            for name, digest in self.packet.record['tokenizer_files'].items():
                self.evidence.check(folder / name, digest)
            self.tokenizer = AutoTokenizer.from_pretrained(folder / 'tokenizer', local_files_only=True,
                                                            trust_remote_code=False)
            if (len(self.tokenizer) != self.packet.record['vocabulary_size']
                    or self.tokenizer.pad_token_id != self.packet.record['pad_token_id']):
                raise ValueError('Qwen validation tokenizer differs')
        return self.tokenizer

    def rows(self, task):
        if task not in ALL_TASKS:
            raise ValueError('Unknown H4 task')
        spec = self.record['tasks'][task]
        directory = self.root / task
        journal = directory / 'batches.jsonl'
        self.evidence.check(journal, spec['journal_sha256'])
        rows = []
        expected_shards = math.ceil(spec['rows'] / SHARD_SIZE)
        if len(spec['shards']) != expected_shards:
            raise ValueError('Missing or unexpected prediction shard')
        schema = ROAD_SCHEMA if task in RANK else DECODER_SCHEMA
        for index, item in enumerate(spec['shards']):
            file = directory / f'chunk_{index:06d}.parquet'
            count = min(SHARD_SIZE, spec['rows'] - len(rows))
            if (str(file) != item['path'] or item['rows'] != count
                    or item['sha256'] != self.record['output_sha256'][str(file.relative_to(self.root))]):
                raise ValueError('Exact task output shard required')
            self.evidence.check(file, item['sha256'])
            table = pq.read_table(file)
            if table.schema != schema or table.num_rows != count:
                raise ValueError('Prediction fields or count differ')
            rows.extend(table.to_pylist())
        expected = (row for batch in self.packet.batches(task, BATCH_SIZE) for row in batch)
        fields = ('traj_id', 'prefix_tokens', 'match_status', 'prompt_sha256')
        tokenizer = None if task in RANK else self.load_tokenizer()
        for item, prompt in zip(rows, expected, strict=True):
            if any(item[key] != prompt[key] for key in fields):
                raise ValueError('Prediction and frozen prompt identity differ')
            if tokenizer is not None:
                config = spec['generation_config']
                tokens = item['generated_token_ids']
                validated = emitted_tokens(tokens, eos_ids=config['eos_token_id'], pad_id=config['pad_token_id'],
                                           capacity=spec['reserved_output_tokens'])
                answer = tokenizer.decode(tokens[:-1] if validated['stopped_on_eos'] else tokens,
                                          skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if any(item[k] != v for k, v in validated.items()) or item['answer_text'] != answer:
                    raise ValueError('Emitted token termination and exact decoded text differ')
        return rows
