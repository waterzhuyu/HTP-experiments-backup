"""Strict H4 class evaluation and a TRAIN-only majority reference."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import SPLITS
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_u_source import label_receipt, load_type_labels, read_label_split


def class_scores(traj_ids, truth, classes, outcomes):
    ids,truth,classes=map(np.asarray,(traj_ids,truth,classes))
    if (ids.ndim!=1 or truth.shape!=ids.shape or ids.dtype.kind not in 'iu' or truth.dtype.kind not in 'iu'
            or np.any(ids<0) or len(np.unique(ids))!=len(ids) or classes.ndim!=1 or classes.dtype.kind not in 'iu'
            or len(classes)<2 or np.any(classes<0) or np.any(classes[1:]<=classes[:-1])
            or not np.isin(truth,np.r_[-1,classes]).all()):
        raise ValueError('Unique canonical IDs and fixed original class labels required')
    lookup=dict(zip(ids.tolist(),truth.tolist(),strict=True))
    enc={int(c):i for i,c in enumerate(classes)}
    n=len(enc)
    confusion=np.zeros((n,n+1),dtype=np.int64)
    seen=set()
    capped=0
    invalid=0
    width=max(len(str(c)) for c in enc)
    for row in outcomes:
        i=row['traj_id']
        if (type(i) is not int or i not in lookup or i in seen
                or type(row['stopped_on_eos']) is not bool or type(row['hit_generation_cap']) is not bool
                or row['stopped_on_eos']==row['hit_generation_cap'] or not isinstance(row['answer_text'],str)):
            raise ValueError('Exact requested prediction identity and termination required')
        seen.add(i)
        answer=row['answer_text'].strip()
        capped+=int(row['hit_generation_cap'])
        candidate=(enc.get(int(answer),n) if row['stopped_on_eos'] and len(answer)<=width
                   and re.fullmatch(r'0|[1-9][0-9]*',answer) else n)
        invalid+=int(candidate==n)
        if lookup[i]>=0:
            confusion[enc[lookup[i]],candidate]+=1
    if seen!=set(lookup):
        raise ValueError('Every requested validation row must have an outcome')
    support=confusion.sum(1)
    observed=int(support.sum())
    tp=np.diag(confusion[:,:n])
    den=support+confusion[:,:n].sum(0)
    f1=np.divide(2*tp,den,out=np.zeros(n),where=den>0)
    return dict(requested=len(ids),labeled=observed,unsupported=len(ids)-observed,class_ids=classes.tolist(),
        support=support.tolist(),confusion_matrix_with_invalid_column=confusion.tolist(),eos_capped=capped,
        invalid_predictions_all_requests=invalid,invalid_labeled_predictions=int(confusion[:,-1].sum()),
        accuracy=float(tp.sum()/observed) if observed else None,macro_f1=float(f1.mean()) if observed else None,
        per_class_f1=f1.tolist() if observed else None)


def majority(ids, train, truth, classes):
    counts=[int(np.count_nonzero(train==i)) for i in classes]
    if sum(counts)==0:
        raise ValueError('No supported TRAIN classes')
    majority=int(classes[int(np.argmax(counts))])
    rows=(dict(traj_id=int(i),answer_text=str(majority),stopped_on_eos=True,hit_generation_cap=False) for i in ids)
    return dict(train_supported=sum(counts),train_class_counts=counts,majority_class=majority,
                validation=class_scores(ids,truth,classes,rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',required=True,choices=('chengdu','porto'))
    for key in ('type-labels','manifest','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--type-labels-sha256',required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CPU-only majority baseline required')
    ev=Evidence()
    out,git=owned(a.output),revision()
    if out.exists():
        raise FileExistsError(out)
    classes,rows=load_type_labels(a.type_labels,a.type_labels_sha256,a.manifest,a.city,ev)
    folder,proof,r=label_receipt(a.city,'rhythm_labels','rhythm',ev)
    if r['population']!=str(owned(a.manifest)):
        raise ValueError('Rhythm reference population differs')
    known={s:read_label_split(folder,proof,r,s,rows[s][0],ev)['labels'] for s in SPLITS}
    ids=rows['validation'][0]
    result={'travel_type':majority(ids,rows['train'][1],rows['validation'][1],classes)}
    for col,t in enumerate(('congestion','abnormal_stop')):
        result[t]=majority(ids,known['train'][:,col],known['validation'][:,col],[0,1])
    ev.recheck()
    proof=dict(kind='stage4_pilot10_majority_classification',status='completed',city=a.city,seed=42,
               gpu_hours=0,git_revision=git,source_sha256=ev.hashes,results=result,
               source_code_sha256={name:sha256(ROOT/name) for name in code_paths(__file__)},
               validation_policy='Fit the fixed class frequency only from supported TRAIN. All VAL requests retained.',
               finished_utc=datetime.now(timezone.utc).isoformat(),
               command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out,proof)
    print(json.dumps(dict(city=a.city,sha256=sha256(out),results={k:dict(majority_class=v['majority_class'],
        macro_f1=v['validation']['macro_f1'],accuracy=v['validation']['accuracy']) for k,v in result.items()})),flush=True)


if __name__=='__main__':
    main()
