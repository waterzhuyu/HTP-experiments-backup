import torch

from htp_reproduction.stage2_sft_core import adapter_state, make_optimizer
from htp_reproduction.stage2_sft_source import load_adapter_exact
from htp_reproduction.stage2_text import TaskCollator
from htp_reproduction.stage4_pilot10_continuous_inputs import train_update
from htp_reproduction.stage4_pilot10_joint_schedule import ALL_TASKS, SCHEDULE_DTYPE
from htp_reproduction.stage4_pilot10_train_stream import ScheduledBatch
from htp_reproduction.stage4_pilot10_val_inference import infer_task
from test_stage2_sft_core import examples, tiny
from test_stage4_pilot10_val_inference import Packet, Tokenizer

import numpy as np


class InputFixture:
    tasks = dict(next_road=True, travel_type=True)
    proof = {'splits': {'validation': {
        name: {'replaced_prompt_slots': 3} for name in tasks
    }}}

    def embed_with_count(self, embeddings, ids, mask, requests, *, left_pad):
        base = embeddings(ids)
        rows, positions = [], []
        for i, (task, _, _) in enumerate(requests):
            if task in self.tasks:
                rows.append(i)
                positions.append(ids.shape[1] - int(mask[i].sum()) if left_pad else 0)
        if not positions:
            return base, 0
        return base.index_put((torch.tensor(rows), torch.tensor(positions)),
                              torch.zeros_like(base[rows, positions]) + .125), len(positions)


def test_continuous_embedding_training_and_discrete_cached_outputs(tmp_path):
    train = tiny(checkpointing=True)
    binder = InputFixture()
    rows = examples()[:2]
    schedule = np.array([(ALL_TASKS.index('next_road'), 7),
                         (ALL_TASKS.index('given_route'), 9)], dtype=SCHEDULE_DTYPE)
    target_tokens = sum(label != -100 for row in rows for label in row['labels'])
    batch = ScheduledBatch(schedule, rows, {}, target_tokens, sum(len(row['input_ids']) for row in rows), 'a'*64)
    optimizer, lr = make_optimizer(train, 8)
    result = train_update(train, optimizer, lr, batch, TaskCollator(2), torch.device('cpu'), binder)
    assert result['supervised_tokens'] == target_tokens
    assert result['continuous_prompt_slots'] == 1

    train.generation_config.eos_token_id = 2
    model = load_adapter_exact(train, adapter_state(train))
    for task in ('next_road', 'travel_type', 'given_route'):
        result = infer_task(model, Tokenizer(), task, Packet(), 1 if task == 'next_road' else 4,
                            list(range(32, 40)), torch.device('cpu'), tmp_path / task, {}, binder)
        assert result['rows'] == 3
        assert result['continuous_prompt_slots'] == (3 if task in binder.tasks else 0)
        if task != 'next_road':
            assert result['eos_stopped_samples'] + result['capped_samples'] == 3
