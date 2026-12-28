from unittest.mock import Mock
import pytest
from training_cases import configure,cohort,run
from sepsis_most.training import trainer
from sepsis_most.evaluation.discrimination import mean_cause_specific_cindex

@pytest.mark.parametrize("value",[float("nan"),float("inf"),-float("inf")])
def test_masked_invalid_predictions_cannot_select_an_unusable_checkpoint(monkeypatch,value):
    config,_=configure(monkeypatch,value)
    metric=Mock(wraps=mean_cause_specific_cindex)
    monkeypatch.setattr(trainer,"mean_cause_specific_cindex",metric)
    data=cohort()
    data.atrisk[2,0]=0
    data.evt[2,:]=1
    data.cause[2,:]=0
    data.etime[3,:]=2
    with pytest.raises(ValueError,match="validation predictions"):
        run(data,config)
    metric.assert_not_called()

def test_valid_validation_predictions_keep_the_existing_training_result(monkeypatch):
    config,metric=configure(monkeypatch)
    model,best,history=run(cohort(),config)
    assert best == .75 and history == [.75]
    assert not model.training
    metric.assert_called_once()
