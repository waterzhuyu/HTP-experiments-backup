#!/usr/bin/env python3
"""Score frozen E3-a POI predictions without repeated fast-tokenizer vocabulary scans."""

from pathlib import Path
import sys

from htp_reproduction import stage3_e_poi_pilot10_e3a_eval as evaluator


class FrozenDecodeTokenizer:
    """Use the verified vocabulary size and preserve the original token decoding."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.size = len(tokenizer)

    def __len__(self):
        return self.size

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)


def main():
    if sys.argv[1:3] != ['--operation', 'score']:
        raise SystemExit('Use this entry point only for CPU score of frozen predictions')

    original_prediction_rows = evaluator.prediction_rows
    original_dump = evaluator.dump_json
    launcher = dict(command=['uv', 'run', '--frozen', 'python', *sys.argv],
                    git_revision=evaluator.revision(), sha256=evaluator.sha256(Path(__file__)))

    def prediction_rows(args, record, corpus, tokenizer, rows, evidence):
        return original_prediction_rows(args, record, corpus, FrozenDecodeTokenizer(tokenizer), rows, evidence)

    def write_receipt(path, value):
        if Path(path).name == 'run.json':
            value = {**value, 'score_launcher': launcher}
        original_dump(path, value)

    evaluator.prediction_rows = prediction_rows
    evaluator.dump_json = write_receipt
    evaluator.main()


if __name__ == '__main__':
    main()
