from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from htp_reproduction.common import dump_json, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_generation_metrics import score_generated_population
from htp_reproduction.stage2_pilot10_generation_evaluate import reference_rows
import htp_reproduction.stage2_pilot10_portable_evaluate as bridge
import htp_reproduction.stage2_pilot10_decoded_source as original_decode_consumer
from test_stage2_codec import decoder
from test_stage2_pilot10_generation import fixture
from test_stage2_pilot10_inference import prediction_fixture


def test_frozen_prediction_tokenizer_reads_vocabulary_once():
    class Tokenizer:
        size_queries = 0

        def __len__(self):
            self.size_queries += 1
            return 191693

        def decode(self, ids, **kwargs):
            return ids, kwargs

    tok = Tokenizer()
    fixed = bridge._FrozenPredictionTokenizer(tok)
    assert [len(fixed) for _ in range(32)] == [191693] * 32
    assert tok.size_queries == 1
    assert fixed.decode([17], skip_special_tokens=False) == ([17], {'skip_special_tokens': False})


@pytest.mark.parametrize('task,n',[('given_route',17),('destination',17)])
def test_transported_predictions_require_exact_terminal_without_local_sft_copy(tmp_path,monkeypatch,task,n):
    out,r,kwargs,_,pop,tokenizer=prediction_fixture(tmp_path,monkeypatch,task,n)
    digest='x'*64
    terminal=kwargs['sft_verification']
    sft=kwargs['sft_run']
    course=Path(r['source_corpus'])
    from json import loads
    source_record=loads((course/'run.json').read_bytes())
    e=Evidence()
    e.check(course/'run.json')
    local_inputs={k:v for k,v in r['expected_inputs'].items() if k not in ('city','variant','task')}
    local_inputs.update(task_counts={'train':19,'validation':n},selected_train_rows=19,
        model_provenance=r['model_provenance'],source_task_run_sha256=r['source_task_run_sha256'])
    def read_certified(args,inputs):
        assert args.snapshot_sha256==digest
        inputs.update(local_inputs)
        other=Evidence()
        for path,h in e.hashes.items():
            other.check(path,h)
        return SimpleNamespace(path=course,record=source_record,evidence=other,
            source=dict(ids={'validation':pop.ids},cfg={'num_roads':6})),None,tokenizer,None

    v=dict(kind='stage2_pilot10_portable_sft_terminal',status='passed',city='porto',variant='E3-c',task=task,
        seed=42,device='cpu',test_dispatch_allowed=False,sft_run=str(sft),source_experiment_id=sft.name,
        source_git_revision=r['source_sft_git_revision'],source_run_sha256=r['source_sft_run_sha256'],
        artifact_sha256={str(sft/'run.json'):r['source_sft_run_sha256']},
        training_audit=dict(optimizer_layout_verified=True,final_adapter_equals_epoch2=True,canonical_train_visits=38),
        synthetic_probe=dict(finite_logits=True,no_real_trip_or_target_input=True,
                             vocabulary_size=len(tokenizer),tokens=6,cache_sequence_length=6))
    dump_json(terminal,v)
    r.update(kind='stage2_pilot10_portable_inference',transfer_manifest_sha256=digest,
             terminal_verification_sha256=sha256(terminal))
    dump_json(out/'run.json',r)
    (sft/'run.json').unlink()
    monkeypatch.setattr(bridge,'owned',lambda p:Path(p).resolve())
    monkeypatch.setattr(bridge,'BASE_MODEL',tmp_path/'artifacts/base')
    monkeypatch.setattr(bridge,'certified_train_inputs',read_certified)
    monkeypatch.setattr(bridge,'verify_code',lambda *_:None)
    monkeypatch.setattr(bridge,'common_cap',lambda *_:(r['max_new_tokens'],r['cap_derivation']))
    args=SimpleNamespace(inference_run=out,inference_sha256=sha256(out/'run.json'),
        sft_verification=terminal,sft_verification_sha256=sha256(terminal),
        snapshot=tmp_path/'snapshot.json',snapshot_sha256=digest)
    p=bridge.PortablePredictions(args)
    assert [row['traj_id'] for chunk in p.chunks() for row in chunk]==pop.ids.tolist()
    assert p.audit['rows']==n and p.audit['batches']==2 and not (sft/'run.json').exists()
    p_bad=deepcopy(args)
    p_bad.inference_sha256='0'*64
    with pytest.raises(ValueError,match='transfer SHA'):
        bridge.PortablePredictions(p_bad)
    v['training_audit']['canonical_train_visits']=39
    dump_json(terminal,v)
    r['terminal_verification_sha256']=sha256(terminal)
    dump_json(out/'run.json',r)
    args.inference_sha256=sha256(out/'run.json')
    args.sft_verification_sha256=sha256(terminal)
    with pytest.raises(ValueError,match='canonical_train_visits'):
        bridge.PortablePredictions(args)


@pytest.mark.parametrize('variant',['E3-a','E3-c'])
def test_portable_decode_and_score_retain_invalid_rows(tmp_path,monkeypatch,decoder,variant):
    out,_,args,kwargs,_,source=fixture(tmp_path,monkeypatch,decoder,n=17,variant=variant)
    raw=original_decode_consumer.Pilot10PredictionSource(args.inference_run,**{k:v for k,v in kwargs.items() if k!='inference_run'})
    p=tmp_path/'artifacts/portable_decoded'
    p.mkdir()
    model=decoder[0].backbone if variant=='E3-a' else decoder[0]
    record={}
    bridge.decode(raw,p,record,model,source)
    assert record['completed_samples']==17 and record['decoded_samples']==2
    assert sum(record['failures'].values())==15
    rows=bridge.score_decoded(raw,source,dict(record,city='chengdu',variant=variant))
    metrics=score_generated_population(reference_rows(source,'validation'),rows,decoder[1],'chengdu')
    assert metrics['requested_samples']==17 and metrics['decoded_samples']==2
    assert metrics['physical']['generated']['failed_generation_trips']==15
