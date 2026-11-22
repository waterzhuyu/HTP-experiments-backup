"""Freeze original type labels on exact selected TRAIN and VAL, with an explicit task role."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_probes import integer_vector
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths

SOURCE_FIELD = {'chengdu':'flag','porto':'call_type'}
CLASS_COUNTS = {'chengdu':2,'porto':3}


def label_block(records, city, classes=None):
    ids = integer_vector([r['traj_id'] for r in records], 'Canonical trajectory IDs')
    values = integer_vector([r['flag'] for r in records], 'Original native classification values')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Repeated selected travel-type IDs')
    if classes is None:
        classes = np.unique(values)
        if len(classes) != CLASS_COUNTS[city]:
            raise ValueError('TRAIN type ontology differs from the original integer classes')
    if not np.isin(values, classes).all():
        raise ValueError('Validation contains an unseen TRAIN class')
    counts = [int((values == k).sum()) for k in classes]
    return dict(traj_ids=ids, labels=values, class_ids=classes), counts


def execute(a, out, r):
    ev = Evidence()
    classes = None
    for split in SPLITS:
        data = PilotNativeDataset(a.city,a.manifest,split)
        for path,digest in data.source['evidence'].hashes.items():
            if path in ev.hashes and ev.hashes[path] != digest:
                raise ValueError('Train/VAL source bytes differ')
            ev.hashes[path]=digest
        values,counts = label_block(data.records,a.city,classes)
        if len(values['traj_ids']) != len(data):
            raise ValueError('Incomplete native selected labels')
        del data
        classes = values['class_ids']
        with (out/(split+'_labels.npz')).open('xb') as f:
            np.savez(f,**values)
        r['splits'][split] = dict(samples=len(values['labels']),original_type_counts=counts)
        r['class_ids'] = classes.tolist()
        dump_json(out/'run.json',r)
    ev.recheck()
    r.update(source_sha256=ev.hashes,output_sha256={s+'_labels.npz':sha256(out/(s+'_labels.npz')) for s in SPLITS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=SOURCE_FIELD,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CPU label extraction requires empty CUDA visibility')
    torch.set_num_threads(1)
    git,out=revision(),owned(a.output)
    hashes={name:sha256(ROOT/name) for name in code_paths(__file__)}
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    r=dict(kind='stage4_pilot10_travel_type_labels',status='running',city=a.city,seed=42,gpu_hours=0,
           started_utc=datetime.now(timezone.utc).isoformat(),git_revision=git,source_code_sha256=hashes,
           population_policy=POLICY,data_fraction=.1,population_manifest=str(owned(a.manifest)),
           original_type_column=SOURCE_FIELD[a.city],prepared_native_column='flag',
           label_role='Only U-only/Joint type classification target for E3-a/b/c. An E4 arm supervised with this label cannot evaluate that city type task.',
           test_dispatch_allowed=False,splits={},
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        execute(a,out,r)
        if any(sha256(ROOT/path)!=digest for path,digest in hashes.items()):
            raise ValueError('Type label extraction source changed')
        r['status']='completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(out/'run.json',r)


if __name__=='__main__':
    main()
