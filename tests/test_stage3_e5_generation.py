from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htp_reproduction.common import dump_json,sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_codec import RhythmToken,SegmentTokens
from htp_reproduction.stage2_generation_decode_run import DECODE_SCHEMA,decode_row
from htp_reproduction.stage2_generation_evaluate import reference_rows
from htp_reproduction.stage2_generation_metrics import score_generated_population
from htp_reproduction.stage3_e5 import serialize_e5
from htp_reproduction.stage3_e5_io import E5EmittedDecoder
from htp_reproduction.stage3_e5_decoded_source import E5DecodedSource,validate_decoded_support
import htp_reproduction.stage3_e5_generation_decode_run as producer
import htp_reproduction.stage3_e5_decoded_source as consumer
import htp_reproduction.stage3_e5_generation_evaluate as scorer
from test_stage2_codec import decoder


def emitted(trip,*,valid=True,cap=False):
    u=lambda d:RhythmToken((1,2,3,4),d)
    segments=(SegmentTokens((0,),(u(5),u(0),u(4))),SegmentTokens((1,),()),SegmentTokens((2,),(u(3),)))
    text=serialize_e5(segments,num_roads=3) if valid else 'not_a_trajectory'
    return dict(traj_id=trip,answer_text=text,given_route=[0,1,2],stopped_on_eos=not cap,hit_generation_cap=cap,
        generated_tokens=1024 if cap else 28)


def fixture(tmp_path,monkeypatch,decoder,*,n=1025,all_invalid=False):
    """Real RQ/GPS/Arrow/scorer; completed production RQ/SFT/raw authentication explicitly substituted."""
    root=tmp_path;artifacts=root/'artifacts';artifacts.mkdir();out=artifacts/'decoded';out.mkdir()
    data=artifacts/'data';(data/'rn').mkdir(parents=True);corpus=artifacts/'corpus';corpus.mkdir()
    model,roads,mbr,norm=decoder;model.requires_grad_(False)
    roads.to_csv(data/'rn/edge_info.csv',index=False);dump_json(data/'z_score.json',norm)
    rawpath=artifacts/'raw';rawpath.mkdir();code=root/'fixture.py';code.write_text('# synthetic upstream auth\n')
    ids=np.arange(n,dtype=np.int64)*3+11
    rows=[emitted(int(trip),valid=(i<2 and not all_invalid),cap=i%3==2) for i,trip in enumerate(ids)]
    # Real raw reference selection crosses rows in a different physical order, with held-out rows excluded.
    references=[dict(traj_id=int(trip),geometry=[[104.0001,30.6001],[104.0011,30.6001],[104.0021,30.6001]],
        opath=[0,0,1],time=[100.,120.,160.]) for trip in ids[::-1]]
    references.append(dict(traj_id=99999,geometry=[[0.,0.]],opath=[2],time=[999.]))
    rp=data/'traj.parquet';pq.write_table(pa.Table.from_pylist(references),rp)
    e=Evidence()
    for p in [data/'rn/edge_info.csv',data/'z_score.json',rp,code]:e.check(p)
    source=dict(city='chengdu',corpus=corpus,data=data,cfg={'num_roads':3,'mbr':mbr},ids={'validation':ids},
        indices={'validation':np.arange(n)},raw_path=rp,raw=pa.Table.from_pylist(references).to_pandas(),evidence=e,
        prepared={'source_sha256':{'rn/edge_info.csv':sha256(data/'rn/edge_info.csv')},
                  'output_sha256':{'z_score.json':sha256(data/'z_score.json')}})
    m=dict(experiment_id='synthetic_raw',git_revision='synthetic',city='chengdu',variant='E5',task='given_route',split='validation',
        rule_name='road_only',rule=None,model_provenance={'synthetic_rq':True},tokenizer_run=str(artifacts/'rq'),
        paired_protocol=str(artifacts/'pair'),rules_config=str(artifacts/'rules'),inference_seconds=2.,mean_inference_seconds_per_trip=2/n)
    dump_json(rawpath/'run.json',m);e.check(rawpath/'run.json');baseline=e.hashes.copy()
    class Raw:
        def __init__(self,path,**kwargs):
            assert Path(path)==rawpath and kwargs['city']=='chengdu' and kwargs['task']=='given_route'
            assert kwargs['tokenizer_run']==Path(m['tokenizer_run']) and kwargs['rule_name']=='road_only'
            self.path=rawpath;self.record=m;self.audit=None;self.population=ids;self.evidence=Evidence()
            for k,v in baseline.items():self.evidence.check(k,v)
            self.source=SimpleNamespace(source=source,corpus=SimpleNamespace(record={'source_corpus':str(corpus)}))
        def chunks(self):
            for start in range(0,n,1024):yield deepcopy(rows[start:start+1024])
            self.audit={'rows':n,'synthetic_raw_authentication':True}
    for module in [producer,consumer]:
        monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'E5PredictionSource',Raw)
    monkeypatch.setattr(consumer,'DECODE_SOURCES',['fixture.py'])
    def load(corpus_path,tokenizer_path,*,expected_rule,paired_protocol_path):
        assert corpus_path==str(corpus) and tokenizer_path==Path(m['tokenizer_run']) and expected_rule is None
        assert paired_protocol_path==Path(m['paired_protocol'])
        return model,source,None,m['model_provenance']
    monkeypatch.setattr(producer,'load_terminal_e5',load)
    args=SimpleNamespace(inference_run=rawpath,output=out,city='chengdu',tokenizer=Path(m['tokenizer_run']),
        paired_protocol=Path(m['paired_protocol']),rule='road_only',rules_config=Path(m['rules_config']))
    r=dict(kind='stage3_e5_full_generated_gps_decode',status='running',experiment_id='synthetic_decode',git_revision='synthetic',
        seed=42,device='cpu',cpu_threads=1,gpu_hours=0,inference_run=str(rawpath),source_code_sha256={'fixture.py':sha256(code)})
    producer.execute(args,r);r['status']='completed';dump_json(out/'run.json',r)
    kwargs=dict(city=args.city,tokenizer_run=args.tokenizer,paired_protocol=args.paired_protocol,rule_name=args.rule,rules_config=args.rules_config)
    return out,r,args,kwargs,rows,source


def test_actual_e5_decode_consumer_and_quality_keep_1024_plus_one_tail_and_full_failure_mass(tmp_path,monkeypatch,decoder):
    out,r,args,kwargs,rows,source=fixture(tmp_path,monkeypatch,decoder)
    decoded=E5DecodedSource(out,**kwargs);chunks=list(decoded.chunks())
    assert [len(c) for c in chunks]==[1024,1] and decoded.audit['rows']==1025
    assert r['decoded_samples']==2 and r['completed_samples']==1025 and r['duplicate_time_intervals']==2
    assert sum(r['failures'].values())==1023 and r['prediction_audit']['rows']==1025
    for item,raw in zip([x for c in chunks for x in c],rows,strict=True):
        validate_decoded_support(item,raw,num_roads=3,city='chengdu')
    evaluation=tmp_path/'artifacts/evaluated';evaluation.mkdir();args.output=evaluation;args.decode_run=out
    report={};scorer.execute(args,report);m=report['metrics']
    assert m['requested_samples']==1025 and m['decoded_samples']==2 and m['valid_generation_coverage']==2/1025
    assert m['spatial']['additional']['real_samples']==1025 and m['spatial']['additional']['generated_samples']==2
    assert m['physical']['generated']['failed_generation_trips']==1023 and m['physical']['generated']['samples']==1025
    for key in ['speed_all_trip_mass','stop_all_trip_counts','point_count_all_trip_counts']:
        assert sum(m['physical']['generated'][key])==pytest.approx(1025)
    assert report['decoded_audit']['raw_prediction_audit']['rows']==1025
    assert not report['formal_hypothesis_result'] and not report['actual_budget_matched']
    # Actual values are unchanged when reference point count/time changes: no replay/ref repair.
    original=[x for c in chunks for x in c]
    changed=reference_rows(source,'validation')
    for ref in changed:ref['timestamps_s']*=20
    other=score_generated_population(changed,iter(original),decoder[1],'chengdu')
    assert other['physical']['generated']==m['physical']['generated']
    assert other['physical']['real']!=m['physical']['real']
    json.dumps(report,allow_nan=False)


def test_all_invalid_has_no_invented_spatial_scores(tmp_path,monkeypatch,decoder):
    out,r,args,kwargs,rows,source=fixture(tmp_path,monkeypatch,decoder,n=17,all_invalid=True)
    args.output=tmp_path/'artifacts/evaluated';args.output.mkdir();args.decode_run=out;r={}
    scorer.execute(args,r)
    assert r['metrics']['decoded_samples']==0
    assert all(x is None for x in r['metrics']['spatial']['htp8'].values())
    assert r['metrics']['physical']['generated']['failed_generation_trips']==17


def rewrite(out,r,rows):
    path=Path(r['shards'][0]['path']);pq.write_table(pa.Table.from_pylist(rows,schema=DECODE_SCHEMA),path)
    digest=sha256(path);r['shards'][0]['sha256']=digest;r['output_sha256'][str(path.relative_to(out))]=digest
    dump_json(out/'run.json',r)


def test_rehashed_decoded_tampering_cannot_drop_or_repair_outputs(tmp_path,monkeypatch,decoder):
    out,r,args,kwargs,_,_=fixture(tmp_path,monkeypatch,decoder,n=17)
    original=pq.read_table(r['shards'][0]['path']).to_pylist()
    for fault in ['id','time','point_count','agreement','failure_reason','failure_gps','negative_seconds','row_drop']:
        rows=deepcopy(original)
        if fault=='id':rows[0]['traj_id']+=1
        elif fault=='time':rows[0]['timestamps_s'][-1]+=10
        elif fault=='point_count':rows[0]['gps_traj'].pop()
        elif fault=='agreement':rows[0]['segment_road_agreement']=-1.
        elif fault=='failure_reason':rows[2]['failure_reason']='fixed'
        elif fault=='failure_gps':rows[2]['gps_traj']=[[104.,30.6]]
        elif fault=='negative_seconds':rows[0]['decode_seconds']=-1.
        else:rows.pop()
        rewrite(out,r,rows)
        with pytest.raises(ValueError):list(E5DecodedSource(out,**kwargs).chunks())
    rewrite(out,r,original)
    for key,value in [('decoded_samples',3),('generated_points',0),('prediction_audit',{}),('decode_seconds',-1.),
                      ('rule_name','rule_gap30s'),('model_provenance',{'wrong':True}),('source_corpus','wrong')]:
        changed=deepcopy(r);changed[key]=value;dump_json(out/'run.json',changed)
        with pytest.raises(ValueError):list(E5DecodedSource(out,**kwargs).chunks())
    dump_json(out/'run.json',r)
    assert list(E5DecodedSource(out,**kwargs).chunks())


def test_engineering_failure_is_not_recorded_as_invalid_generation(decoder,monkeypatch):
    model,roads,mbr,norm=decoder;model.requires_grad_(False);engine=E5EmittedDecoder(model,roads,mbr,norm,city='chengdu')
    def failed(*a,**kw):raise MemoryError('engineering allocation failure')
    monkeypatch.setattr(model,'decode_blocks',failed)
    with pytest.raises(MemoryError):decode_row(emitted(11),engine)
