import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from htp_reproduction.stage2_sft_core import adapter_state
from htp_reproduction.stage4_pilot10_backbone_initialization import build, recipe


def test_paired_backbones_only_differ_in_frozen_weights(tmp_path):
    config = Qwen3Config(vocab_size=40, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    torch.manual_seed(1234)
    Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    vocab = dict(vocabulary_size=45, added_ids=list(range(39, 45)))

    random, initial = build(tmp_path, vocab, 'cpu', recipe('random'))
    pretrained, control = build(tmp_path, vocab, 'cpu', recipe('pretrained'))
    replay, repeated = build(tmp_path, vocab, 'cpu', recipe('random'))
    assert repeated == initial
    assert initial['trainable_parameters'] == control['trainable_parameters']
    assert initial['frozen_base_sha256'] != control['frozen_base_sha256']

    reference = adapter_state(random)
    for candidate in (pretrained, replay):
        state = adapter_state(candidate)
        assert set(state) == set(reference)
        assert all(torch.equal(state[key], reference[key]) for key in state)
