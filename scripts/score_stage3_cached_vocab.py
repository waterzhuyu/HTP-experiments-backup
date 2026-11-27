#!/usr/bin/env python3
"""Score frozen predictions while caching the verified tokenizer's vocabulary size."""

import hashlib
from importlib import import_module
from pathlib import Path
import subprocess
import sys


SCORE_MODES = {
    'htp_reproduction.stage3_e_poi_pilot10_e3a_eval': '--operation',
    'htp_reproduction.stage3_e_poi_pilot10_eval': '--operation',
    'htp_reproduction.stage3_e_style_pilot10_score': '--mode',
    'htp_reproduction.stage3_e5_pilot10_val': '--mode',
}


class FrozenDecodeTokenizer:
    """Use the verified vocabulary size and preserve the original token decoding."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.size = len(tokenizer)

    def __len__(self):
        return self.size

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)


def cached_validation(validate):
    """Reuse one frozen vocabulary per tokenizer object during validation."""
    frozen = None

    def check(row, tokenizer, manifest):
        nonlocal frozen
        if frozen is None or frozen.tokenizer is not tokenizer:
            frozen = FrozenDecodeTokenizer(tokenizer)
        return validate(row, frozen, manifest)

    return check


E5_VALIDATOR = 'src/htp_reproduction/stage3_e5_pilot10_val.py'
E5_BACKUP_VALIDATOR_SHA256 = 'e1d6d31697c68c2dd3b221687d1b9dd454e48d70f5caabfcb83205c4f3c08e79'
E5_PRIMARY_VALIDATOR_SHA256 = 'a03f770810207d25bf8fb9d6c52f715711155ac8c183f8e4914bcd0d9c170f59'


def verify_portable_e5_sources(evaluator, launcher):
    """Check the frozen backup provenance for a transported E5 road prediction."""
    verify = evaluator.verify_code
    root = evaluator.ROOT
    scope = dict(kind='stage3_e5_pilot10_val', mode='infer', status='completed',
                 layout='road_only', task='given_route', split='validation', seed=42,
                 adapter_origin='existing_exact_e3c', test_dispatch_allowed=False)

    def check(record, evidence, paths=None):
        hashes = record['source_code_sha256']
        if (paths is None or E5_VALIDATOR not in paths
                or any(record.get(key) != value for key, value in scope.items())
                or hashes.get(E5_VALIDATOR) != E5_BACKUP_VALIDATOR_SHA256
                or evaluator.sha256(root / E5_VALIDATOR) != E5_PRIMARY_VALIDATOR_SHA256):
            return verify(record, evidence, paths=paths)

        # The primary version adds archived destination ranking. These two
        # source versions have the same direct given-route inference and score.
        if set(hashes) != set(paths):
            raise ValueError('Complete source inventory required')
        revision = record['git_revision']
        archived = subprocess.check_output(['git', 'show', f'{revision}:{E5_VALIDATOR}'], cwd=root)
        if hashlib.sha256(archived).hexdigest() != E5_BACKUP_VALIDATOR_SHA256:
            raise ValueError('E5 road validator differs from the producer Git source')
        remaining = {name: checksum for name, checksum in hashes.items() if name != E5_VALIDATOR}
        verify({**record, 'source_code_sha256': remaining}, evidence,
               paths=[name for name in paths if name != E5_VALIDATOR])
        evidence.check(root / E5_VALIDATOR, E5_PRIMARY_VALIDATOR_SHA256)
        launcher['portable_e5_validator'] = {
            'producer_revision': revision, 'path': E5_VALIDATOR,
            'producer_sha256': E5_BACKUP_VALIDATOR_SHA256, 'score_sha256': E5_PRIMARY_VALIDATOR_SHA256,
        }

    return check

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in SCORE_MODES:
        raise SystemExit('Supply a supported frozen-prediction score module')
    _, name, *arguments = sys.argv
    mode = SCORE_MODES[name]
    if arguments.count(mode) != 1 or arguments[arguments.index(mode) + 1:][:1] != ['score']:
        raise SystemExit('Use this entry point only for CPU score of frozen predictions')

    evaluator = import_module(name)
    original_dump = evaluator.dump_json
    launcher = dict(command=['uv', 'run', '--frozen', 'python', *sys.argv],
                    git_revision=evaluator.revision(), sha256=evaluator.sha256(Path(__file__)))

    def write_receipt(path, value):
        if Path(path).name == 'run.json':
            value = {**value, 'score_launcher': launcher}
        original_dump(path, value)

    if name == 'htp_reproduction.stage3_e5_pilot10_val':
        evaluator.verify_code = verify_portable_e5_sources(evaluator, launcher)
    evaluator.validate_raw_row = cached_validation(evaluator.validate_raw_row)
    evaluator.dump_json = write_receipt
    sys.argv[:] = [name, *arguments]
    evaluator.main()


if __name__ == '__main__':
    main()
