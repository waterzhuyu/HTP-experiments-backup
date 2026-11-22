from pathlib import Path

import pytest

from htp_reproduction import stage3_e5_pilot10_equivalent_rules as rules


def test_publish_refuses_missing_fresh_gpu_evidence(monkeypatch):
    pre_path = Path('/preflight')
    paths = {'rule_gap0s': (pre_path, {'model_provenance': {'checkpoint_sha256': 'model'}}, 'pre')}
    shared = dict(kind=rules.val.KIND, status='completed', city='porto', layout='rule_gap0s',
                  task='destination', seed=42, split='validation', test_dispatch_allowed=False,
                  preflight=str(pre_path), preflight_sha256='pre', requested_unique_samples=2422,
                  max_new_tokens=1, sdpa_backend='math', model_provenance={'checkpoint_sha256': 'model'},
                  adapter_origin='own_e5_fit')
    raw = dict(shared, mode='infer', batch_size=16, completed_samples=2422,
               full_unique_coverage=True, gpu_hours=0)
    score = dict(shared, mode='score', inference_sha256='raw', gps_decode_executed=False,
                 prediction_audit=dict(rows=2422, batches=152,
                                       all_ids_prefixes_stop_flags_and_journal_verified=True))
    monkeypatch.setattr(rules.val, 'read_bound', lambda path, *_: raw if path.parent.name == 'raw' else score)
    with pytest.raises(ValueError, match='real GPU inference'):
        rules.publish('destination', paths, Path('/raw'), 'raw', Path('/score'), 'score', None)
    raw.update(gpu_hours=1, max_new_tokens=2)
    with pytest.raises(ValueError, match='max_new_tokens'):
        rules.publish('destination', paths, Path('/raw'), 'raw', Path('/score'), 'score', None)

