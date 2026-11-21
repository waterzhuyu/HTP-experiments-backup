"""Verify a completed E3′ prior, its frozen moments and exact label population."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

from .common import dump_json, revision, sha256
from .stage2_pilot10_model_source import owned
from .stage3_e3prime_pilot10_prior import TIMEZONES
from .stage3_e3prime_pilot10_source import load_prior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=TIMEZONES, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--run-sha256', required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = owned(a.output)
    if out.exists():
        raise FileExistsError(out)
    rev = revision()
    table, labels, audit, hashes = load_prior(a.run, city=a.city, sha256=a.run_sha256, manifest=a.manifest)
    split = {}
    for role, values in labels.items():
        keep = values['supported']
        split[role] = dict(trips=len(keep), positive_duration_trips=int(keep.sum()),
            label_means=values['labels'][keep, :2].mean(0).tolist(),
            positive_duration_quantiles_s=np.quantile(values['labels'][keep, 2], [0, .5, .99, 1.]).tolist())
    record = dict(kind='stage3_e3prime_pilot10_prior_verification', status='passed',
        city=a.city, git_revision=rev, seed=42, source_run=str(owned(a.run)), source_run_sha256=a.run_sha256,
        source_sha256=hashes, verified_utc=datetime.now(timezone.utc).isoformat(), split=split,
        moment_replay=audit, prior_range_mps=[float(table['typical_mps'].min()), float(table['typical_mps'].max())],
        scope='Producer code and file hashes, reconstructed sufficient statistics and full split IDs. No model training or hypothesis result.',
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out, record)
    print(a.city, record['status'], a.run_sha256, sha256(out), audit, split, flush=True)


if __name__ == '__main__':
    main()
