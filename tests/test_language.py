import inspect
import numpy as np
import pytest
import torch

from hierarchical_tokenizer.language_codec import RouteGrammar,special_tokens,supervised_sequence,pad_supervised
from hierarchical_tokenizer.segments import serialize_blocks


def grammar(route,mode='road'):
    return RouteGrammar(route,{t:i for i,t in enumerate(special_tokens(3))},mode=mode)


def test_grammar_repeats_empty_and_rejections():
    text=serialize_blocks([0,1,2,0],[[1,2,3,4],None,[0,0,0,0],[1,1,1,1]],[2,None,3,4])
    g=grammar([0,1,2,0]);ids=g.validate(text)
    for i,token in enumerate(ids):assert token in g.allowed(ids[:i])
    assert g.allowed(ids)==[]
    with pytest.raises(ValueError):g.validate(text.replace('<road_1>','<road_2>'))
    with pytest.raises(ValueError):g.validate(text.replace('<end>',''))
    with pytest.raises(ValueError):g.validate(text+'<end>')
    with pytest.raises(ValueError):grammar([0,1]).validate(serialize_blocks([0,1],[None,None],[None,None]))
    with pytest.raises(ValueError):grammar([0,0])


def test_road8_extra_blocks_bounded_without_gold_counts():
    text=serialize_blocks([0,0,1],[[0]*4,[1]*4,None],[2,2,None])
    grammar([0,1],'road8').validate(text)
    with pytest.raises(ValueError):grammar([0,1]).validate(text)
    with pytest.raises(ValueError):grammar([0],'road8').validate(serialize_blocks([0]*26,[[0]*4]*26,[2]*26))
    grammar([0],'road8').validate(serialize_blocks([0]*25,[[0]*4]*25,[2]*25))


def test_answer_and_padding_mask():
    a=supervised_sequence([3,4,5],[6,7],2);b=supervised_sequence([3],[7],2)
    batch=pad_supervised([a,b],0)
    assert batch['labels'].tolist()==[[-100,-100,-100,6,7,2],[-100,7,2,-100,-100,-100]]
    assert batch['attention_mask'].tolist()==[[1]*6,[1,1,1,0,0,0]]


def test_chat_prompt_returns_ids_with_transformers5_dict_default():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from hierarchical_tokenizer.language_model import chat_prompt_ids
    backend=Tokenizer(WordLevel({'[UNK]':0,'user':1,'hello':2,'assistant':3},unk_token='[UNK]'))
    backend.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]')
    tokenizer.chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    assert chat_prompt_ids(tokenizer,'hello')==[1,2,3]


def test_condition_excludes_observed_lengths_and_end_time():
    from hierarchical_tokenizer.language_data import generation_condition,generation_prompt
    from test_contracts import record
    r=record();a=generation_condition(r,'porto');r['time'][-1]+=999999;r['gps']=r['gps'][:2]
    assert a==generation_condition(r,'porto')
    assert set(a)=={'city','start_time','day_type','trip_type','route'}
    assert 'Trip type: 0' in generation_prompt(a)


def test_token_only_decode_never_encodes_or_accepts_reference():
    from hierarchical_tokenizer.token_decoder import decode_trajectory
    from hierarchical_tokenizer.model import BlockRQVAE
    from hierarchical_tokenizer.segments import duration_bin
    torch.set_num_threads(2);torch.manual_seed(42)
    model=BlockRQVAE(torch.randn(3,128),dropout=0,block_position=False,feature_mode='local_motion')
    def forbidden(*args,**kwargs):raise AssertionError('Encoder must not run during GPS generation')
    model.encode=forbidden;model.latent=forbidden
    text=serialize_blocks([0,1,2],[[0]*4,None,[1]*4],[duration_bin(75),None,duration_bin(45)])
    out=decode_trajectory(text,model,['LINESTRING (-8.621 41.16, -8.618 41.16)']*3,'porto')
    assert len(out['gps'])==sum(out['point_counts']) and np.isfinite(out['gps']).all()
    assert (np.diff(out['relative_time'])>0).all()
    assert set(out['opath'])=={0,2} and out['emitted_route'].tolist()==[0,1,2]
    assert set(inspect.signature(decode_trajectory).parameters)=={'text','model','road_wkt','city','mode'}


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_new_rows_tied_gradient_frozen_base_and_save_reload(tmp_path,dtype):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import PeftModel
    from hierarchical_tokenizer.language_model import resize_and_initialize,attach_lora
    torch.set_num_threads(2);torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True,
        attention_dropout=0.,pad_token_id=0,eos_token_id=2)
    base=Qwen3ForCausalLM(cfg).to(dtype);original={k:v.clone() for k,v in base.state_dict().items()}
    old_rows=base.get_input_embeddings().weight[:24].detach().clone()
    # IDs 24..31 overlap original padded rows; all must be newly initialized/trainable.
    ids=list(range(24,40));resize_and_initialize(base,40,ids)
    torch.testing.assert_close(old_rows,base.get_input_embeddings().weight[:24])
    model=attach_lora(base,ids)
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    x=torch.tensor([[4,25,26,27,28]])
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    model.train();out=model(input_ids=x,labels=torch.tensor([[-100,-100,26,27,28]]));out.loss.backward()
    rows=[p for n,p in model.named_parameters() if 'trainable_tokens_delta' in n]
    assert len(rows)==1 and rows[0].grad.abs().sum()>0
    # Output gradient must reach a new token absent from input IDs too.
    assert rows[0].grad[-1].abs().sum()>0
    assert base.get_input_embeddings().original_module.weight.grad is None
    opt.step();model.eval()
    with torch.no_grad():expected=model(input_ids=x).logits
    model.save_pretrained(tmp_path/'adapter',save_embedding_layers=False)
    fresh_cfg=Qwen3Config(**{**cfg.to_dict(),'vocab_size':32})
    fresh=Qwen3ForCausalLM(fresh_cfg).to(dtype);fresh.load_state_dict(original)
    resize_and_initialize(fresh,40,ids,seed=999)
    loaded=PeftModel.from_pretrained(fresh,tmp_path/'adapter').eval()
    with torch.no_grad():actual=loaded(input_ids=x).logits
    torch.testing.assert_close(expected,actual,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(old_rows,loaded.get_input_embeddings().original_module.weight[:24])


def test_generation_metrics_upstream_binning_and_physical_units():
    import pandas as pd
    from hierarchical_tokenizer.generation_metrics import adaptive_js,js_counts,haversine,distribution_metrics
    a=np.array([0.,1.,1.,4.,5.]);b=np.array([1.,1.,2.,3.])
    n=min(max(int(np.log2(len(a)+len(b)))+1,5),50)
    edges=np.linspace(-1e-6,5+1e-6,num=n)
    expected=js_counts(pd.cut(a,edges).value_counts().sort_index().values/len(a),
        pd.cut(b,edges).value_counts().sort_index().values/len(b))
    assert adaptive_js(a,b)==pytest.approx(expected)
    assert float(haversine([0,0],[0,1]))==pytest.approx(111.19492664455873)
    r=dict(gps=np.array([[-8.620,41.16],[-8.619,41.16],[-8.619,41.16]]),opath=np.array([0,0,0]),time=np.array([0.,15.,30.]))
    m=distribution_metrics([r],[r],['LINESTRING (-8.621 41.16, -8.618 41.16)']*120,'porto')
    for key in ['T_Dist','S_Dist','Radius','PR_Dist']:assert m['htp8'][key]==pytest.approx(0.)
    for key in ['G_Den','G_Pat','R_Den','R_Pat']:assert m['htp8'][key]==pytest.approx(1.)
    assert m['physical']['pr_wasserstein_m']==pytest.approx(0.)
    assert m['physical']['max_stop_js_fixed']==pytest.approx(0.)


def test_prefix_targets_and_inputs_are_separated():
    from hierarchical_tokenizer.prefix_probe import make_prefixes
    from test_contracts import record
    r=record();prefix,y=make_prefixes([r])
    assert len(prefix[0]['gps'])==9
    assert prefix[0]['cpath'].tolist()==[0,1,2]
    assert y['destination'].tolist()==[0] and y['next_road'].tolist()==[0]
    r['gps'][9:]+=20;r['time'][9:]+=90000;r['opath'][-1]=1
    new,z=make_prefixes([r])
    for key in ['gps','time','opath','cpath','fraction','dxy_m','speed']:
        np.testing.assert_array_equal(prefix[0][key],new[0][key])
    assert z['destination'].tolist()==[1]


def test_prefix_probe_keeps_unseen_labels_and_train_only_scalers():
    from hierarchical_tokenizer.prefix_probe import classify
    features=np.array([[0.,1.],[1.,0.],[0.,2.],[2.,0.],[0.,3.],[3.,0.]])
    tx={k:features for k in ['R','P','R_P','R_T','R_T_P']}
    vx={k:np.array([[0.,100.],[100.,0.],[50.,50.]]) for k in tx}
    ty=dict(destination=np.array([0,1,0,1,0,1]),next_road=np.array([0,1,0,1,0,1]),last=np.zeros(6,dtype=int),gps=np.zeros((6,2)))
    vy=dict(destination=np.array([0,1,2]),next_road=np.array([0,1,-1]),last=np.zeros(3,dtype=int),gps=np.zeros((3,2)))
    scores,models=classify(tx,ty,vx,vy,np.zeros((3,2)))
    assert scores['destination']['validation_samples']==3
    assert scores['destination']['validation_seen_target_fraction']==pytest.approx(2/3)
    assert scores['next_road']['validation_samples']==2
    np.testing.assert_allclose(models['destination']['R'][0].mean_,features.mean(0))


def test_understanding_prompt_never_exposes_generation_label():
    from hierarchical_tokenizer.understanding import type_prompt
    row=dict(condition=dict(city='porto',start_time='2020-01-01',day_type='weekday',trip_type=0,route=[7]),
        prompt='Trip type: 0',answer='<traj><seg><road_7><a_0><b_0><c_0><d_0><dur_3><end>')
    before=type_prompt(row);row['condition']['trip_type']=2;row['prompt']='Trip type: 2'
    assert type_prompt(row)==before and 'Trip type:' not in before
    assert row['answer'] in before


def test_joint_task_budget_and_rng_isolation():
    from hierarchical_tokenizer.understanding import mix_rows
    g=[{'g':i} for i in range(1024)];u=[{'u':i} for i in range(1024)]
    state=np.random.get_state();torch_state=torch.random.get_rng_state().clone()
    rows,labels=mix_rows(g,u,'joint',42,.5)
    assert labels.count('g')==512 and labels.count('u')==512 and len(rows)==1024
    assert [next(iter(r.values())) for r in rows]==list(range(1024))
    assert labels==mix_rows(g,u,'joint',42,.5)[1]
    np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    assert torch.equal(torch_state,torch.random.get_rng_state())
    assert mix_rows(g,u,'g')[0] is g and mix_rows(g,u,'u')[0] is u


def test_random_qwen_control_is_reconstructable_without_weights(tmp_path):
    from transformers import Qwen3Config
    from hierarchical_tokenizer.language_initialization import build_base,parameter_sha256
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    cfg.save_pretrained(tmp_path)
    args=dict(base_model=str(tmp_path),base_init='random',seed=42)
    a,info=build_base(args);torch.manual_seed(999);b,other=build_base(args)
    assert info['initial_parameter_sha256']==other['initial_parameter_sha256']==parameter_sha256(a)
    assert next(a.parameters()).dtype==torch.bfloat16
    assert a.get_input_embeddings().weight.data_ptr()==a.get_output_embeddings().weight.data_ptr()


def test_projection_changes_only_pattern_rows_and_preserves_rng():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from hierarchical_tokenizer.language_initialization import initialize_pattern_projection
    cfg=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    model=Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    before=model.get_input_embeddings().weight.clone();books=[torch.randn(3,4),torch.randn(4,4)]
    ids={f'<a_{i}>':24+i for i in range(3)};ids.update({f'<b_{i}>':27+i for i in range(4)})
    state=torch.random.get_rng_state().clone();info=initialize_pattern_projection(model,ids,books,['a','b'])
    after=model.get_input_embeddings().weight
    assert info['pattern_rows']==7 and torch.equal(state,torch.random.get_rng_state())
    torch.testing.assert_close(before[:24],after[:24]);torch.testing.assert_close(before[31:],after[31:])
    assert not torch.equal(before[24:31],after[24:31])
    assert float(after[24:27].detach().float().square().mean().sqrt())==pytest.approx(.02,rel=.01)
    assert model.get_output_embeddings().weight.data_ptr()==after.data_ptr()


def test_pretrained_factory_preserves_saved_base_and_matches_new_adapter_initialization(tmp_path):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from hierarchical_tokenizer.language_initialization import build_base,parameter_sha256
    from hierarchical_tokenizer.language_model import resize_and_initialize,attach_lora
    torch.manual_seed(17)
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    original=Qwen3ForCausalLM(cfg);original.save_pretrained(tmp_path)
    pretrained,_=build_base(dict(base_model=str(tmp_path),seed=42))
    assert parameter_sha256(pretrained)==parameter_sha256(original.to(torch.bfloat16))
    random,_=build_base(dict(base_model=str(tmp_path),base_init='random',seed=42))
    assert parameter_sha256(random)!=parameter_sha256(pretrained)
    models=[]
    for model in [pretrained,random]:
        resize_and_initialize(model,40,list(range(24,40)));torch.manual_seed(42)
        models.append(attach_lora(model,list(range(24,40))))
    values=[{k:p for k,p in m.named_parameters() if p.requires_grad} for m in models]
    assert values[0].keys()==values[1].keys()
    for k in values[0]:torch.testing.assert_close(values[0][k],values[1][k],rtol=0,atol=0)


def test_condition_shuffle_preserves_route_targets_and_temporal_bundle():
    import copy
    from hierarchical_tokenizer.condition_shuffle import shuffle_conditions
    from hierarchical_tokenizer.language_data import generation_prompt
    rows=[]
    for i in range(8):
        c=dict(city='porto',start_time=f'date{i}',day_type=str(i%2),trip_type=i%3,route=[i,9])
        rows.append(dict(index=i,condition=c,answer=f'answer{i}',prompt=generation_prompt(c)))
    original=copy.deepcopy(rows);state=np.random.get_state()
    changed,donors=shuffle_conditions(rows)
    assert rows==original and donors==shuffle_conditions(rows)[1]
    assert sorted(donors)==list(range(8)) and all(i!=j for i,j in enumerate(donors))
    np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    for i,j in enumerate(donors):
        assert changed[i]['answer']==rows[i]['answer'] and changed[i]['index']==i
        assert changed[i]['condition']['route']==rows[i]['condition']['route']
        for k in ['start_time','day_type','trip_type']:
            assert changed[i]['condition'][k]==rows[j]['condition'][k]
        assert changed[i]['prompt']==generation_prompt(changed[i]['condition'])
    with pytest.raises(ValueError):shuffle_conditions(rows[:1])


@pytest.mark.parametrize('kind',['pretrained','random'])
def test_adapter_reload_factory_checks_hash_and_exact_logits(tmp_path,kind):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from hierarchical_tokenizer.language_initialization import build_base
    from hierarchical_tokenizer.language_model import resize_and_initialize,attach_lora
    from hierarchical_tokenizer.language_reload import load_saved_adapter
    from hierarchical_tokenizer.common import sha256
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    path=tmp_path/'base';Qwen3ForCausalLM(cfg).save_pretrained(path)
    run=dict(base_model=str(path),base_init=kind,seed=42)
    model,info=build_base(run);run['base_initialization_info']=info
    ids=list(range(24,40));vocab=resize_and_initialize(model,40,ids);vocab['ids']={str(i):i for i in ids}
    model=attach_lora(model,ids)
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    x=torch.tensor([[3,25,30]])
    model.train();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    model(input_ids=x,labels=x).loss.backward();optimizer.step();model.eval()
    with torch.no_grad():expected=model(input_ids=x).logits
    adapter=tmp_path/'adapter';model.save_pretrained(adapter,save_embedding_layers=False)
    digest=sha256(adapter/'adapter_model.safetensors')
    fresh,_=load_saved_adapter(run,vocab,adapter,digest,device='cpu')
    with torch.no_grad():actual=fresh(input_ids=x).logits
    torch.testing.assert_close(expected,actual,rtol=1e-5,atol=1e-6)
    assert not any(p.requires_grad for p in fresh.parameters())
    with pytest.raises(ValueError,match='checkpoint'):load_saved_adapter(run,vocab,adapter,'bad',device='cpu')
    run['base_initialization_info']={**info,'base_config_sha256':'bad'}
    with pytest.raises(ValueError,match='fingerprint'):load_saved_adapter(run,vocab,adapter,digest,device='cpu')
