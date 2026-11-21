import json

import numpy as np
import pyarrow.parquet as pq
import torch

from htp_reproduction.stage2_sft_core import adapter_state
from htp_reproduction.stage2_sft_source import load_adapter_exact
from htp_reproduction.stage4_pilot10_joint_schedule import ALL_TASKS
from htp_reproduction.stage4_pilot10_val_inference import DECODER_SCHEMA, ROAD_SCHEMA, infer_task
from htp_reproduction.stage4_pilot10_val_preflight import RANK
from test_stage2_sft_core import tiny


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __len__(self):
        return 40

    def decode(self, tokens, **opts):
        assert opts == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return ' '.join(str(t) for t in tokens)


class Packet:
    ids = np.array([7, 9, 12])
    record = dict(context_capacity=64, pad_token_id=0)

    def batches(self, task, batch_size):
        assert task in ALL_TASKS and batch_size == 16
        prompts = [[1, 3, 7], [1, 4, 5, 6], [1, 9]]
        yield [dict(traj_id=int(i), input_ids=t, prefix_tokens=len(t), match_status='supported',
                    prompt_sha256=f'{i:064d}') for i, t in zip(self.ids, prompts, strict=True)]


def test_all_h4_paths_write_real_tiny_qwen_outcomes_in_canonical_order(tmp_path):
    model = tiny()
    model.generation_config.eos_token_id = 2
    model = load_adapter_exact(model, adapter_state(model))
    packet, tok = Packet(), Tokenizer()
    for task in ALL_TASKS:
        rank = task in RANK
        folder, progress = tmp_path / task, {}
        result = infer_task(model, tok, task, packet, 1 if rank else 4, list(range(32, 40)),
                            torch.device('cpu'), folder, progress)
        assert result['rows'] == 3 and result['batches'] == 1 and result['input_tokens'] == 9
        assert progress == dict(task=task, batch=1, completed_samples=3)
        table = pq.read_table(result['shards'][0]['path'])
        assert table.schema == (ROAD_SCHEMA if rank else DECODER_SCHEMA)
        assert table['traj_id'].to_pylist() == [7, 9, 12]
        assert table['prompt_sha256'].to_pylist() == [f'{i:064d}' for i in packet.ids]
        event = json.loads((folder / 'batches.jsonl').read_text())
        assert event['padded_input_slots'] == 12
        if rank:
            assert all(len(set(r)) == 5 and all(0 <= v < 8 for v in r) for r in table['top_road_ids'].to_pylist())
            assert event['output_tokens'] is None
        else:
            assert 3 <= event['output_tokens'] <= 12
            assert result['eos_stopped_samples'] + result['capped_samples'] == 3
