"""CPU terminal check for a completed E5 tokenizer; never launches training."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .common import ROOT, dump_json, revision, sha256
from .stage3_e5 import E5Rule
from .stage3_e5_model_source import load_terminal_e5


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',required=True)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--paired-protocol',required=True)
    p.add_argument('--rule',required=True,choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'])
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU check requires explicit empty CUDA_VISIBLE_DEVICES')
    rev=revision();start=time.monotonic()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    # Atomic reservation; no failed or completed verification output replaced.
    with a.output.open('x') as f:f.write('{}\n')
    record=dict(kind='stage3_e5_tokenizer_terminal_verification',status='running',
        git_revision=rev,started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        tokenizer=str(Path(a.tokenizer).resolve()),corpus=a.corpus,rule_name=a.rule,
        device='cpu',gpu_hours=0,formal_e5_result=False,
        code_sha256=sha256(Path(__file__)))
    dump_json(a.output,record)
    try:
        digest=sha256(a.rules_config)
        config=json.loads(a.rules_config.read_text())
        rule=None if a.rule=='road_only' else E5Rule(**config['rules'][a.rule])
        model,source,rule,provenance=load_terminal_e5(a.corpus,a.tokenizer,
            expected_rule=rule,paired_protocol_path=a.paired_protocol)
        source['evidence'].check(a.rules_config,digest)
        source['evidence'].recheck()
        record.update(status='passed',provenance=provenance,
            source_sha256=source['evidence'].hashes,
            loaded_parameter_tensors=len(list(model.parameters())),
            limitations=provenance['limitation'])
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-start)
        dump_json(a.output,record)


if __name__=='__main__':main()

