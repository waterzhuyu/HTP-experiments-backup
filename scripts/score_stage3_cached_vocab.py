#!/usr/bin/env python3
"""Score frozen predictions while caching the verified tokenizer's vocabulary size."""

from importlib import import_module
from pathlib import Path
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

    evaluator.validate_raw_row = cached_validation(evaluator.validate_raw_row)
    evaluator.dump_json = write_receipt
    sys.argv[:] = [name, *arguments]
    evaluator.main()


if __name__ == '__main__':
    main()
