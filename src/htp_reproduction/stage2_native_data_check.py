"""Validate ALL native cached split identities plus exact upstream collation.

No training, model forward or quality metrics; all raw/GPS artifacts stay remote.
"""
import argparse
from datetime import datetime,timezone
import gc
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import shapely
import torch

from .common import dump_json,load_upstream,revision,sha256
from .stage2_native_data import NativeStage2Dataset,collate_native


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rev=revision();started=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(kind='full_native_dataset_identity_and_collation_check',status='running',
        git_revision=rev,seed=42,gpu_hours=0,started_utc=datetime.now(timezone.utc).isoformat(),
        model_forward_calls=0,model_training=False,formal_hypothesis_result=False,splits={},
        source_sha256={n:sha256(n) for n in ['src/htp_reproduction/stage2_native_data.py',
            'src/htp_reproduction/stage2_native_data_check.py','src/htp_reproduction/stage2_segments.py',
            'third_party/htp/dataloader_stage1.py','uv.lock']})
    dump_json(args.output/'check.json',report)
    load_upstream()
    from dataloader_stage1 import batch_loader
    try:
        for city in ['chengdu','porto']:
            for split in ['train','validation','test']:
                cache=args.cache_root/f'{city}_20261114_attempt1'
                dataset=NativeStage2Dataset(cache,split,view='full_native',ambiguity_policy='earliest')
                cfg=dataset.source['cfg'];mbr=cfg['mbr'];z=dataset.source['prepared']['normalization']
                raw_geo=pd.read_csv(dataset.source['data']/'rn/edge_info.csv')['geometry']
                geos=[]
                for wkt in raw_geo:
                    g=np.array(shapely.from_wkt(wkt).coords,dtype=np.float64)
                    g[:,0]=(g[:,0]-mbr['min_lon'])/(mbr['max_lon']-mbr['min_lon'])
                    g[:,1]=(g[:,1]-mbr['min_lat'])/(mbr['max_lat']-mbr['min_lat'])
                    geos.append(torch.tensor(g,dtype=torch.float32))
                road_lens=torch.tensor([len(g) for g in geos])
                road_geo=torch.nn.utils.rnn.pad_sequence(geos,batch_first=True)
                selected=sorted(set([0,len(dataset)-1]))
                rows=[dataset[i] for i in selected]
                vendor=batch_loader([(r['record'],len(r['record']['gps_seq']),len(r['record']['path']))
                                     for r in rows],mbr,z,road_geo,road_lens)
                for variant in ['E3-b','E3-c']:
                    actual=collate_native(rows,variant=variant,mbr=mbr,z_score=z,
                                         road_geo=road_geo,road_geo_lens=road_lens)['model_inputs']
                    for new,old in [('x','x'),('lengths','traj_len'),('road_seq','road_seq'),
                        ('road_gps','road_gps'),('road_gps_len','road_gps_len'),
                        ('target_percent','road_percent'),('target_dxy','dxy')]:
                        torch.testing.assert_close(actual[new],vendor[old],rtol=0,atol=0)
                dataset.source['evidence'].recheck()
                report['splits'][city+'/'+split]=dict(status='passed',all_rows_identity_route_support_checked=len(dataset),
                    collation_selected_positions=selected,collation_variants=['E3-b','E3-c'],
                    upstream_normalization_targets_exact=True,cache=str(cache),
                    cache_manifest_sha256=sha256(cache/'run.json'),source_sha256=dataset.source['evidence'].hashes)
                dump_json(args.output/'check.json',report)
                print(city,split,len(dataset),'full record identities verified; first/last collation exact',flush=True)
                del dataset,rows,vendor,actual,road_geo,road_lens,geos;gc.collect()
        report['status']='passed'
    except BaseException:
        report['status']='failed';report['error']=traceback.format_exc();raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;dump_json(args.output/'check.json',report)


if __name__=='__main__':main()
