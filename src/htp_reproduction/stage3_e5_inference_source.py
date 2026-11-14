"""Exact E5 SFT terminal gate and TRAIN-only common generation capacity."""
import json
import math
from pathlib import Path

from .common import ROOT,sha256
from .h1_sources import CITY_COUNTS
from .stage2_inference_run import full_train_generation_cap as stage2_cap
from .stage3_e5_task_corpus import pin_hashes
from .verify_stage3_e5_cost import verify as verify_cost
from .verify_stage3_e5_sft import SOURCES as VERIFY_SOURCES


def validate_gate(verification,record,run_path,run_sha):
    expected=dict(kind='stage3_e5_sft_terminal_verification',status='passed',seed=42,
        sft_run=str(Path(run_path).resolve()),source_experiment_id=record['experiment_id'],
        source_git_revision=record['git_revision'],source_run_sha256=run_sha,
        expected_tokenizer=str(Path(record['tokenizer_run']).resolve()),
        expected_paired_protocol=str(Path(record['paired_protocol']).resolve()),expected_rule=record['rule_name'],
        rules_config=str(Path(record['rules_config']).resolve()),
        **{k:record[k] for k in ['city','variant','task','rule_name','rule','model_provenance']})
    a=verification.get('training_audit',{});probe=verification.get('synthetic_probe',{})
    if (any(verification.get(k)!=v for k,v in expected.items())
            or a.get('final_adapter_equals_epoch2') is not True or a.get('optimizer_layout_verified') is not True
            or a.get('all_step_and_epoch_traj_id_orders_verified') is not True
            or a.get('verified_updates')!=record['optimizer_steps']
            or a.get('full_unique_sample_visits')!=2*record['full_train_rows']
            or probe.get('finite_logits') is not True or probe.get('no_real_trip_or_target_input') is not True
            or type(probe.get('tokens')) is not int or probe['tokens']<1
            or probe.get('cache_sequence_length')!=probe['tokens']
            or probe.get('vocabulary_size')!=record['vocabulary']['vocabulary_size']):
        raise ValueError('Passed exact complete E5 SFT source/model/load terminal required')


def require_gate(source,path):
    e=source.evidence;before=e.hashes.copy();v=e.record(path)
    validate_gate(v,source.record,source.path,sha256(source.path/'run.json'))
    if set(v.get('source_code_sha256',{}))!=set(VERIFY_SOURCES):raise ValueError('Complete E5 terminal implementation pins required')
    if any(v.get('verified_artifact_sha256',{}).get(k)!=h for k,h in before.items()):
        raise ValueError('E5 terminal verified fingerprints differ')
    if any(v['training_audit'].get(k)!=value for k,value in source.audit.items() if k!='optimizer_layout_verified'):
        raise ValueError('Independently reconstructed E5 training audit differs')
    pin_hashes(e,v['source_code_sha256'],root=ROOT);pin_hashes(e,v['verified_artifact_sha256'])
    return v


def common_generation_cap(evidence,rules_config):
    """Both cities, all fixed E5 rules, and the six original E3 TRAIN maxima."""
    baseline,prior=stage2_cap(evidence);details=[];maxima=[];rules=json.loads(Path(rules_config).read_text())
    evidence.check(rules_config)
    for city in ['chengdu','porto']:
        path=ROOT/'artifacts/stage3_preparation'/f'stage3_{city}_e5_full_train_rule_cost_seed42_attempt1'
        check=ROOT/'artifacts/checks'/f'stage3_{city}_e5_full_train_rule_cost_seed42_attempt1_terminal_verification_attempt1.json'
        r=evidence.record(path/'run.json');v=evidence.record(check)
        if (v.get('kind')!='stage3_e5_cost_terminal_verification' or v.get('status')!='passed'
                or v.get('city')!=city or v.get('source_run')!=str(path)
                or v.get('producer_run_sha256')!=evidence.hashes[str(path/'run.json')]
                or v.get('complete_unique_train_ids')!=CITY_COUNTS[city]['train'] or r.get('rule_config')!=rules):
            raise ValueError('Both cities complete same-rule TRAIN cost terminals required')
        evidence.check(ROOT/'src/htp_reproduction/verify_stage3_e5_cost.py',v['code_sha256'])
        checked=verify_cost(path)
        if any(v.get(k)!=value for k,value in checked.items()):raise ValueError('E5 saved cost terminal differs from recheck')
        for key in ['source_sha256','cache_sha256','tokenizer_sha256','source_code_sha256','output_sha256']:
            pin_hashes(evidence,r[key],root=path if key=='output_sha256' else ROOT)
        for rule in ['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s']:
            value=r['summary'][rule]['target_tokens']['max']
            if type(value) not in [int,float] or not math.isfinite(value) or value<1 or int(value)!=value:
                raise ValueError('Integral complete TRAIN target maximum required')
            maxima.append(int(value));details.append(dict(city=city,rule=rule,full_train_rows=CITY_COUNTS[city]['train'],max_target_tokens=int(value)))
    capacity=256*math.ceil(max([baseline,*maxima])/256)
    return capacity,dict(rule='256 * ceil(max of prior E3 common cap and ten E5 full TRAIN maxima /256)',
        stage2_cap=baseline,stage2_sources=prior,e5_sources=details,no_validation_or_test_lengths_used=True,
        cap_is_not_matched_inference_budget=True,
        limitation='Existing complete TRAIN cost files/IDs/statistics rechecked; original point boundaries not recomputed. Actual inference cost remains to be measured.')
