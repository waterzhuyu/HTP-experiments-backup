"""CPU-only terminal authentication of a completed pilot10 E3 tokenizer."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_model_source import load_terminal_pilot10, owned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', required=True, choices=['chengdu', 'porto'])
    parser.add_argument('--variant', required=True, choices=['E3-a', 'E3-b', 'E3-c'])
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU verification requires explicit empty CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    rev = revision(); started = time.monotonic(); output = owned(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle: handle.write('{}\n')
    code = ['verify_stage2_pilot10_tokenizer', 'stage2_pilot10_model_source',
            'stage2_model_source', 'stage3_e5_model_source']
    record = dict(kind='stage2_pilot10_tokenizer_terminal_verification', status='running',
        city=args.city, variant=args.variant, tokenizer=str(args.tokenizer.resolve()),
        population_manifest=str(args.manifest.resolve()), git_revision=rev,
        started_utc=datetime.now(timezone.utc).isoformat(), device='cpu', threads=1, gpu_hours=0,
        formal_hypothesis_result=False, full_dispatch_allowed=False, test_dispatch_allowed=False,
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
        code_sha256={n:sha256(ROOT/f'src/htp_reproduction/{n}.py') for n in code})
    dump_json(output, record)
    try:
        model, source, proof = load_terminal_pilot10(args.tokenizer, city=args.city,
            variant=args.variant, manifest_path=args.manifest)
        source['evidence'].recheck()
        record.update(status='passed', provenance=proof, source_sha256=source['evidence'].hashes,
            loaded_parameter_tensors=len(list(model.parameters())), limitations=proof['limitation'])
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        dump_json(output, record)


if __name__ == '__main__': main()
