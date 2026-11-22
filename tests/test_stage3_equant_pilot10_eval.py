from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from htp_reproduction import stage3_equant_pilot10_eval as req


def test_quantizer_eval_matches_selected_not_parent_population(monkeypatch):
    norm = {'mean_dx': 0.1}
    selected = np.array([10, 42])
    parent = np.array([10, 23, 35, 42])
    upstream = dict(ids={'validation': selected}, prepared={'normalization': norm},
                    evidence=SimpleNamespace(hashes={}))
    proof, model = {}, object()
    monkeypatch.setattr(req, 'load_terminal_pilot10', lambda *a, **k: (model, upstream, proof))
    monkeypatch.setattr(req, 'owned', Path)
    data = dict(evidence=SimpleNamespace(record=lambda _: {}), cfg={}, ids={'validation': parent},
                prepared={'normalization': norm})
    args = SimpleNamespace(tokenizer=Path('/unused'), manifest=Path('/unused'), city='chengdu',
                           variant='E3-c', equant_run=None)
    assert req.load_arm(args, data, selected) == (model, 'rq', proof)
    with pytest.raises(ValueError, match='different fixed VAL'):
        req.load_arm(args, data, parent)
