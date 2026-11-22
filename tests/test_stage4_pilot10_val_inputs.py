from types import SimpleNamespace

import pytest

from htp_reproduction.stage4_pilot10_val_inputs import model_inputs
from htp_reproduction.stage4_pilot10_val_packet import extract_prefixes


def test_val_replays_only_assistant_prefix_and_keeps_the_unsupported_request():
    class Tokenizer:
        eos_token_id = 9
        length_calls = 0

        def __len__(self):
            self.length_calls += 1
            return 10

        def __call__(self, prompts, **options):
            assert 'covered prompt' in prompts[0]
            assert options == dict(padding=False, truncation=False, add_special_tokens=True)
            return {'input_ids': [[2, 3, 4]]}

    t = Tokenizer()
    labeled = dict(traj_id=7, match_status='prefix', input_ids=[2, 3, 4, 8, 9],
                   prefix_tokens=3, target_tokens=2, prompt='covered prompt')
    unlabeled = dict(traj_id=8, match_status='prefix', input_ids=[2, 3, 4],
                     prefix_tokens=3, prompt='covered prompt')
    rows = extract_prefixes([labeled], t, 16, labeled=True) + extract_prefixes([unlabeled], t, 16, labeled=False)
    assert t.length_calls == 2
    assert [row['traj_id'] for row in rows] == [7, 8]
    assert all(row['input_ids'] == [2, 3, 4] and 'target_tokens' not in row for row in rows)
    assert rows[0]['prompt_sha256'] == rows[1]['prompt_sha256']
    with pytest.raises(ValueError, match='replayed'):
        extract_prefixes([dict(labeled, input_ids=[2, 8, 4, 8, 9])], t, 16, labeled=True)


def test_val_tensors_only_contain_left_padded_prompt_and_exact_positions():
    packet = SimpleNamespace(record={'pad_token_id': 9, 'context_capacity': 6})
    rows = [dict(input_ids=[2, 3, 4], prefix_tokens=3), dict(input_ids=[5], prefix_tokens=1)]
    tensors = model_inputs(rows, packet, 3, 'cpu')
    assert {k: t.tolist() for k, t in tensors.items()} == {
        'input_ids': [[2, 3, 4], [9, 9, 5]],
        'attention_mask': [[1, 1, 1], [0, 0, 1]],
        'position_ids': [[0, 1, 2], [0, 0, 0]],
    }
    with pytest.raises(ValueError, match='without truncation'):
        model_inputs(rows, packet, 4, 'cpu')
