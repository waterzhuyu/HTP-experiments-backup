"""Apply the original historic POI thresholds to the frozen E3-a pairs."""

import argparse
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from . import stage3_e_poi_pilot10_e3a_eval as evaluation
from . import stage3_e_poi_pilot10_e3a_pairs as pairs
from .stage3_e_poi_pilot10_compare import compare
from .stage3_e_poi_pilot10_pairs import CONFIG, bound_read, freeze_registry, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code

KIND='stage3_porto_e_poi_pilot10_e3a_comparison'


def execute(a,r,e):
    c=bound_read(a.corpus/'run.json',a.corpus_sha256,e)
    pairs.require(c,dict(kind=pairs.PAIR_KIND,status='completed',variant=pairs.VARIANT,city=pairs.CITY,
                         seed=pairs.SEED,test_dispatch_allowed=False))
    verify_code(c,e,paths=pairs.sources())
    if (dict(freeze_registry(e),variant=pairs.VARIANT)!=c['protocol']
            or e.hashes[str(CONFIG)]!=c['source_sha256'][str(CONFIG)]):
        raise ValueError('Criteria differ from the frozen published pairing')
    outcomes={}
    for task,prefix in (('given_route','route'),('next_road','next')):
        group={}
        for arm in pairs.ARMS:
            name=prefix+'_'+arm
            path=owned(getattr(a,name))
            score=bound_read(path/'run.json',getattr(a,name+'_sha256'),e)
            pairs.require(score,dict(kind=evaluation.KIND,status='completed',operation='score',task=task,arm=arm,
                        city=pairs.CITY,variant=pairs.VARIANT,seed=pairs.SEED,split='validation',
                        test_dispatch_allowed=False,corpus=str(a.corpus),corpus_sha256=a.corpus_sha256,
                        val_requests=2422,val_support_count=2422 if task=='given_route' else 2364))
            verify_code(score,e,paths=evaluation.sources())
            if bound_read(path/'metrics.json',score['metrics_sha256'],e)!=score['metrics']:
                raise ValueError('Scored metrics differ from the authenticated receipt')
            group[arm]=score
        masked,poi=(group[a] for a in pairs.ARMS)
        keys=('verification_sha256','training_pairing','val_layout_sha256','val_prefix_tokens','val_support_count')
        if (any(masked[k]!=poi[k] for k in keys) or masked['sft_sha256']==poi['sft_sha256']
                or masked['val_prompt_tokens_sha256']==poi['val_prompt_tokens_sha256']):
            raise ValueError('Requires matching budgets and distinct audited adapters and paired prompts')
        outcomes[task]=group
    r.update(protocol=c['protocol']['comparison'],arm_metrics={t:{a:v['metrics'] for a,v in arms.items()}
             for t,arms in outcomes.items()},metrics=compare(*[outcomes[t][a]['metrics'] for t in pairs.TASKS for a in pairs.ARMS]))
    e.recheck()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','route-masked','route-poi','next-masked','next-poi','output'):
        p.add_argument('--'+name,type=Path,required=True)
        if name!='output':
            p.add_argument('--'+name+'-sha256',required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('POI comparison requires empty CUDA visibility')
    a.corpus,a.output=map(owned,(a.corpus,a.output))
    hashes={n:sha256(ROOT/n) for n in {*code_paths(__file__),str(CONFIG.relative_to(ROOT))}}
    with a.output.open('x') as f:
        f.write('{}\n')
    e=Evidence()
    r=dict(kind=KIND,status='running',city=pairs.CITY,variant=pairs.VARIANT,seed=pairs.SEED,split='validation',
           test_dispatch_allowed=False,gpu_hours=0,git_revision=revision(),source_code_sha256=hashes,
           started_utc=utcnow(),command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output,r)
    try:
        execute(a,r,e)
        if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
            raise ValueError('POI comparison implementation changed')
        r.update(status='completed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=utcnow()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
