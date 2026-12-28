import numpy as np
from sepsis_most.graph import SOFAEGraph,build_sofae_graph

def test_graph_roundtrip_preserves_relations_embeddings_and_node_order(tmp_path,onsets):
    graph=build_sofae_graph(onsets,min_support=1,dim=2)
    path=tmp_path/"graph.npz"
    graph.save(path)
    restored=SOFAEGraph.load(path)
    assert restored.nodes == graph.nodes and restored.min_support == graph.min_support
    for field in ("embeddings","singular_values","organ_embeddings","coupling"):
        np.testing.assert_array_equal(getattr(restored,field),getattr(graph,field))
    for field in ("precedence","cooccurrence","trigger","counts"):
        np.testing.assert_array_equal(getattr(restored.relations,field),getattr(graph.relations,field))
    assert restored.edges().equals(graph.edges())
