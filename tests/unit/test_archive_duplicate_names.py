import io
import warnings
import zipfile
import numpy as np
import pytest
from sepsis_most.training.data import load_cohort,load_scoring_inputs
from sepsis_most.graph import build_sofae_graph,SOFAEGraph

def duplicate(path,name,value):
    stream=io.BytesIO()
    np.save(stream,value,allow_pickle=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        with zipfile.ZipFile(path,"a") as archive:
            archive.writestr(name+".npy",stream.getvalue())

@pytest.mark.parametrize("loader",[load_cohort,load_scoring_inputs])
@pytest.mark.parametrize("file_index,name",[(0,"X"),(1,"S")])
def test_ambiguous_cohort_arrays_are_rejected_before_decoding(cohort_files,loader,file_index,name):
    paths=cohort_files
    with np.load(paths[file_index],allow_pickle=False) as archive:
        value=archive[name]
    duplicate(paths[file_index],name,value)
    with pytest.raises(ValueError,match="duplicate"):
        loader(*paths)

def test_ambiguous_graph_arrays_are_rejected(tmp_path,onsets):
    graph=build_sofae_graph(onsets,min_support=1,dim=2)
    path=tmp_path/"graph.npz"
    graph.save(path)
    duplicate(path,"embeddings",graph.embeddings)
    with pytest.raises(ValueError,match="duplicate"):
        SOFAEGraph.load(path)
