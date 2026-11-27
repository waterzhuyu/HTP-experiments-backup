from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/score_stage3_cached_vocab.py'
SPEC = spec_from_file_location('score_stage3_cached_vocab', SCRIPT)
score = module_from_spec(SPEC)
SPEC.loader.exec_module(score)


@pytest.fixture
def portable(tmp_path, monkeypatch):
    producer_bytes = b'sealed producer source'
    source = score.E5_VALIDATOR
    monkeypatch.setattr(score, 'E5_BACKUP_VALIDATOR_SHA256',
                        score.hashlib.sha256(producer_bytes).hexdigest())
    archive = Mock(return_value=producer_bytes)
    monkeypatch.setattr(score.subprocess, 'check_output', archive)
    evaluator = SimpleNamespace(ROOT=tmp_path, verify_code=Mock(),
                                sha256=lambda path: score.E5_PRIMARY_VALIDATOR_SHA256)
    paths = [source, 'src/shared.py']
    record = dict(kind='stage3_e5_pilot10_val', mode='infer', status='completed',
                  layout='road_only', task='given_route', split='validation', seed=42,
                  adapter_origin='existing_exact_e3c', test_dispatch_allowed=False,
                  git_revision='producer', source_code_sha256={
                      source: score.E5_BACKUP_VALIDATOR_SHA256, 'src/shared.py': 'shared-sha',
                  })
    return evaluator, archive, record, paths


def test_checks_archived_e5_validator_and_ordinary_remaining_sources(portable):
    evaluator, archive, record, paths = portable
    launcher, evidence = {}, Mock()
    score.verify_portable_e5_sources(evaluator, launcher)(record, evidence, paths=paths)
    archive.assert_called_once_with(['git', 'show', f'producer:{score.E5_VALIDATOR}'],
                                    cwd=evaluator.ROOT)
    evaluator.verify_code.assert_called_once_with(
        {**record, 'source_code_sha256': {'src/shared.py': 'shared-sha'}},
        evidence, paths=['src/shared.py'])
    evidence.check.assert_called_once_with(evaluator.ROOT / score.E5_VALIDATOR,
                                           score.E5_PRIMARY_VALIDATOR_SHA256)
    assert launcher['portable_e5_validator']['producer_revision'] == 'producer'


def test_rejects_changed_archive_or_incomplete_inventory(portable):
    evaluator, archive, record, paths = portable
    check = score.verify_portable_e5_sources(evaluator, {})
    with pytest.raises(ValueError, match='Complete source inventory'):
        check(record, Mock(), paths=paths + ['src/missing.py'])
    archive.return_value = b'changed source'
    with pytest.raises(ValueError, match='producer Git source'):
        check(record, Mock(), paths=paths)
    evaluator.verify_code.assert_not_called()


@pytest.mark.parametrize('change', [
    {'task': 'destination'}, {'layout': 'rule_gap0s'}, {'status': 'running'},
    {'test_dispatch_allowed': True},
])
def test_other_predictions_keep_strict_source_verification(portable, change):
    evaluator, archive, record, paths = portable
    record.update(change)
    evidence = Mock()
    score.verify_portable_e5_sources(evaluator, {})(record, evidence, paths=paths)
    evaluator.verify_code.assert_called_once_with(record, evidence, paths=paths)
    archive.assert_not_called()
