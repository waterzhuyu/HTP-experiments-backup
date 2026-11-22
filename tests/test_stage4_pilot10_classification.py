import numpy as np
import pytest

from htp_reproduction.stage4_pilot10_classification import class_scores, majority


def test_capped_and_out_of_ontology_predictions_stay_in_macro_f1_denominator():
    ids=[11,12,13,14]
    truth=[0,1,1,-1]
    answers=['0','bad','1','1']
    rows=[dict(traj_id=i,answer_text=x,stopped_on_eos=j!=2,hit_generation_cap=j==2)
          for j,(i,x) in enumerate(zip(ids,answers,strict=True))]
    score=class_scores(ids,truth,[0,1],rows)
    assert score['requested']==4 and score['unsupported']==1 and score['invalid_labeled_predictions']==2
    assert score['accuracy']==pytest.approx(1/3) and score['macro_f1']==.5
    with pytest.raises(ValueError,match='every|Every'):
        class_scores(ids,truth,[0,1],rows[:-1])


def test_majority_baseline_uses_train_and_keeps_fixed_ontology_on_val():
    result=majority(np.array([8,9]),np.array([4,4,6,8]),np.array([6,6]),[4,6,8])
    assert result['majority_class']==4
    assert result['validation']['macro_f1']==0.
    assert result['validation']['class_ids']==[4,6,8]
