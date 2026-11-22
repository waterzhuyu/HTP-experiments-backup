"""Authenticate exact H4 VAL prompt files and collate model-only tensors."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence

from .common import ROOT
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ALL_TASKS
from .stage4_pilot10_od_corpus import VARIANTS
from .stage4_pilot10_val_packet import PROMPT_SCHEMA


class ValidationPacket:
    def __init__(self, folder, digest):
        self.root, self.digest = owned(folder), digest
        self.evidence = Evidence()
        manifest = self.root / 'run.json'
        self.evidence.check(manifest, digest)
        r = json.loads(manifest.read_text())
        if (r.get('kind') != 'stage4_pilot10_val_prompt_packet' or r.get('status') != 'completed'
                or r.get('seed') != 42 or r.get('split') != 'validation' or r.get('test_dispatch_allowed') is not False
                or r.get('variant') not in VARIANTS or tuple(r['task_order']) != ALL_TASKS
                or set(r['tasks']) != set(ALL_TASKS) or set(p.name for p in self.root.iterdir()) !=
                {'run.json', *(task + '.parquet' for task in ALL_TASKS)}):
            raise ValueError('Own completed prompt-only seven-task VAL packet required')
        exporter = ROOT / 'src/htp_reproduction/stage4_pilot10_val_packet.py'
        verify_code(r, self.evidence, paths=code_paths(exporter))
        population = [(Path(k), v) for k, v in r['source_sha256'].items()
                      if Path(k).name == 'validation_traj_ids.npy'
                      and Path(k).parent.name == 'stage234_' + r['city'] + '_pilot10_population_seed42_attempt1']
        if len(population) != 1:
            raise ValueError('Single canonical frozen H4 VAL identifier source required')
        ids_file, ids_sha = population[0]
        self.evidence.check(owned(ids_file), ids_sha)
        self.ids = np.load(ids_file, allow_pickle=False)
        if (self.ids.shape != (r['validation_rows'],) or self.ids.dtype.kind not in 'iu'
                or np.any(self.ids < 0) or np.any(self.ids[1:] <= self.ids[:-1])):
            raise ValueError('Invalid authenticated canonical validation identifiers')
        self.record = r
        for task in ALL_TASKS:
            spec = r['tasks'][task]
            expected_name = task + '.parquet'
            if (spec['file'] != expected_name or spec['requested'] != len(self.ids)
                    or spec['labeled_for_scoring'] + spec['unsupported'] != len(self.ids)):
                raise ValueError('Invalid frozen validation task coverage')
            path = self.root / expected_name
            self.evidence.check(path, spec['sha256'])
            file = pq.ParquetFile(path)
            if file.schema_arrow != PROMPT_SCHEMA or file.metadata.num_rows != len(self.ids):
                raise ValueError('VAL packet must contain only the fixed model-facing prompt schema')

    def batches(self, task, batch_size):
        if task not in ALL_TASKS or type(batch_size) is not int or batch_size < 1:
            raise ValueError('Known task and positive request batch size required')
        spec = self.record['tasks'][task]
        n = total = maximum = 0
        file = self.root / spec['file']
        self.evidence.check(file, spec['sha256'])
        for batch in pq.ParquetFile(file).iter_batches(batch_size=batch_size):
            rows = batch.to_pylist()
            if [r['traj_id'] for r in rows] != self.ids[n:n + len(rows)].tolist():
                raise ValueError('Frozen validation identity order differs')
            for row in rows:
                tokens = row['input_ids']
                if (not isinstance(tokens, list) or not 0 < len(tokens) < self.record['context_capacity']
                        or len(tokens) != row['prefix_tokens'] or not isinstance(row['match_status'], str)
                        or any(type(t) is not int or not 0 <= t < self.record['vocabulary_size'] for t in tokens)
                        or hashlib.sha256(np.asarray(tokens, dtype='<i4').tobytes()).hexdigest() != row['prompt_sha256']):
                    raise ValueError('Prompt-only token IDs, length or fingerprint differ')
                total += len(tokens)
                maximum = max(maximum, len(tokens))
            n += len(rows)
            yield rows
        if (n, total, maximum) != (len(self.ids), spec['prefix_tokens'], spec['max_prefix_tokens']):
            raise ValueError('Observed VAL task count or prompt token totals differ')


def model_inputs(rows, packet, reserve, device):
    if (not rows or type(reserve) is not int or reserve < 1
            or any(row['prefix_tokens'] + reserve > packet.record['context_capacity'] for row in rows)):
        raise ValueError('All prompts must fit the fixed output budget without truncation')
    tokens = [torch.tensor(row['input_ids'], dtype=torch.long) for row in rows]
    pad = packet.record['pad_token_id']
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad, padding_side='left')
    attention_mask = pad_sequence([torch.ones_like(t) for t in tokens], batch_first=True, padding_side='left')
    positions = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
    return dict(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                position_ids=positions.to(device))
