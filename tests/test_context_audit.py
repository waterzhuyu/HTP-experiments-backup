import ast
import pandas as pd
from htp_reproduction.context_audit import placeholder_tokens,training_text
from stage2_main import prepare_chat_dataset


def test_training_formatter_is_exact_vendor_text(tmp_path):
    frame=pd.DataFrame(dict(desc=['known route','第二条路线'],answer=['<t_0>, <|t_begin|><|t_end|>','<t_7>, sample']))
    path=tmp_path/'input.parquet';frame.to_parquet(path,index=False)
    expected=prepare_chat_dataset(path,local_rank=1)['text']
    assert [training_text(x.desc,x.answer) for x in frame.itertuples()]==list(expected)


def test_native_point_count_exactly_determines_three_bits_and_tuple_count():
    for n in range(1,201):
        row=placeholder_tokens(7,n,[0,1,4]);category=int(row['len_type_token'][3:-1])
        bits=[int(c) for c in f'{category:03b}'];reconstructed=len(row['latent_token'])
        for b in reversed(bits):reconstructed=2*reconstructed-b
        assert reconstructed==n
        assert len(row['latent_token'])==(n+7)//8
