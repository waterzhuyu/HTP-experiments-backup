"""Score all five understanding tasks from a completed H4 inference run."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_u_evaluate import score_understanding
from .stage4_pilot10_u_source import U_TASKS
from .stage4_pilot10_val_predictions import ValidationPredictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference', type=Path, required=True)
    p.add_argument('--inference-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Understanding metric scoring is CPU only')
    output = owned(a.output)
    r = dict(kind='stage4_pilot10_u_evaluation', status='running', seed=42, split='validation', gpu_hours=0,
             test_dispatch_allowed=False, inference=str(owned(a.inference)), inference_sha256=a.inference_sha256,
             git_revision=revision(), source_code_sha256={n: sha256(ROOT / n) for n in code_paths(__file__)},
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    with output.open('x') as f:
        json.dump(r, f)
    try:
        predictions = ValidationPredictions(a.inference, a.inference_sha256)
        tasks = {task: predictions.rows(task) for task in U_TASKS}
        scores = score_understanding(predictions.packet, tasks)
        if any(sha256(ROOT / n) != checksum for n, checksum in r['source_code_sha256'].items()):
            raise ValueError('Evaluation code changed')
        predictions.evidence.recheck()
        r.update(status='completed', metrics=scores, source_sha256=predictions.evidence.hashes,
                 **{k: predictions.record[k] for k in ('city', 'variant', 'arm')})
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output, r)


if __name__ == '__main__':
    main()
