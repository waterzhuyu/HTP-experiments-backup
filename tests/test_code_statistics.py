import numpy as np
from htp_reproduction.corpus import global_code_statistics


def test_global_perplexity_counts_positions_and_full_tuples():
    latent=[dict(latent_code=np.array([[0,1,2,3],[0,1,2,3]])),
            dict(latent_code=np.array([[1,1,3,4]]))]
    result=global_code_statistics(latent)
    assert result['valid_tuples']==3 and result['unique_full_tuples']==2
    assert result['maximum_full_tuple_share']==2/3
    layer=result['layers'][0]
    assert layer['used_codes']==2 and layer['maximum_share']==2/3
    expected=np.exp(-(2/3*np.log(2/3)+1/3*np.log(1/3)))
    assert np.isclose(layer['perplexity'],expected)
    assert np.isclose(layer['normalized_perplexity'],expected/32)
    assert result['layers'][1]['perplexity']==1
    assert result['layers'][1]['normalized_perplexity']==1/64
