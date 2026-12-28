import gc
import numpy as np
import pytest
import torch
from training_cases import configure,cohort,run

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA is unavailable")
def test_unused_cohort_rows_do_not_occupy_accelerator_memory(monkeypatch):
    config,_=configure(monkeypatch)
    run(cohort(n=4,t=64,f=16),config,device="cuda")
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    data=cohort(n=8192,t=64,f=16)
    baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model,best,history=run(data,config,device="cuda")
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()-baseline
    assert best == .75 and history == [.75]
    assert next(model.parameters()).device.type == "cuda"
    assert peak < 8*1024*1024

def test_unused_rows_do_not_change_cpu_training_or_model_selection(monkeypatch):
    config,_=configure(monkeypatch)
    first,best,history=run(cohort(n=4),config)
    second,again,again_history=run(cohort(n=100),config)
    assert (best,history) == (again,again_history)
    for name,value in first.state_dict().items():
        torch.testing.assert_close(value,second.state_dict()[name],rtol=0,atol=0)
