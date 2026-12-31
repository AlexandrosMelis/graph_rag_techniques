import json

import numpy as np
import pytest

from graph_rag.models.graph_ranker import RankerTrainingConfig
from graph_rag.models.graph_reranker import RerankerTrainingConfig
from graph_rag.pipelines import evaluation, training
from graph_rag.retrieval import factory


def test_evaluate_retrieval_end_to_end(toy_artifacts, tmp_path):
    result = evaluation.evaluate_retrieval(
        retrievers=["bm25", "hybrid", "ppr", "expand", "entity"],
        split="dev",
        baselines=["dense", "hybrid"],
        k_values=[1, 3],
        tune_first=True,
        output_dir=tmp_path,
        log=lambda _: None,
    )
    assert set(result["metrics"]) == {"dense", "bm25", "hybrid", "ppr", "expand", "entity"}
    assert (tmp_path / "summary.md").read_text().startswith("| retriever |")
    ppr = json.loads((tmp_path / "ppr_summary.json").read_text())
    assert set(ppr["vs_baseline"]) == {"dense", "hybrid"}
    hybrid = json.loads((tmp_path / "hybrid_summary.json").read_text())
    assert set(hybrid["vs_baseline"]) == {"dense"}


def test_default_baselines_are_hybrid_and_cross_encoder(toy_artifacts, tmp_path, monkeypatch):
    class FakeCrossEncoder:
        def __init__(self, model_name):
            pass

        def score(self, query, passages):
            return np.arange(len(passages), dtype=np.float32)

    monkeypatch.setattr("graph_rag.llm.reranker.CrossEncoderReranker", FakeCrossEncoder)
    result = evaluation.evaluate_retrieval(
        retrievers=["ppr", "ppr_ce"],
        split="dev",
        k_values=[1, 3],
        output_dir=tmp_path,
        log=lambda _: None,
    )
    assert list(result["metrics"]) == ["hybrid", "hybrid_ce", "ppr", "ppr_ce"]
    ppr = json.loads((tmp_path / "ppr_summary.json").read_text())
    assert set(ppr["vs_baseline"]) == {"hybrid", "hybrid_ce"}


def test_cross_encoder_reads_the_candidates_it_is_named_after(index, graph, encoder, monkeypatch):
    monkeypatch.setattr("graph_rag.llm.reranker.CrossEncoderReranker", lambda model_name: None)
    built = factory.RetrieverFactory(index, encoder, graph)
    assert built.build("hybrid_ce").first_stage.name == "hybrid"
    retriever = built.build("ppr_ce", candidate_k=4)
    assert (retriever.name, retriever.candidate_k) == ("ppr_ce", 4)
    walk, ranker = retriever.first_stage, RankerTrainingConfig()
    assert walk.name == "ppr"
    assert (walk.damping, walk.entity_seed_share) == (ranker.damping, ranker.entity_seed_share)
    assert built.build("ppr_ce", damping=0.3).first_stage.damping == 0.3


@pytest.mark.parametrize("first_stage", ["ppr", "hybrid"])
def test_reranker_uses_its_training_candidates_at_inference(
    toy_artifacts, index, graph, encoder, tmp_path, monkeypatch, first_stage
):
    monkeypatch.setattr(factory, "encoder_from_index", lambda index: encoder)
    config = RerankerTrainingConfig(
        first_stage=first_stage, candidate_k=4, hidden=8, heads=1, epochs=1, eval_k=2
    )
    training.train_reranker(config=config, output_dir=tmp_path, log=lambda _: None)
    built = factory.RetrieverFactory(index, encoder, graph, reranker_dir=tmp_path)
    retriever = built.build("graph_reranker")
    expected = built.build(first_stage, **config.first_stage_params())
    query = "what treats tumours in carriers of brca1 mutations"
    assert retriever.first_stage.name == first_stage
    assert retriever.first_stage.retrieve(query, 4) == expected.retrieve(query, 4)
    assert retriever.retrieve(query, 3)

    # Models saved before the first stage was recorded were trained on hybrid candidates.
    path = tmp_path / "reranker.json"
    saved = json.loads(path.read_text())
    del saved["first_stage"], saved["first_stage_params"]
    path.write_text(json.dumps(saved))
    assert built.build("graph_reranker").first_stage.name == "hybrid"


def test_unknown_first_stage_is_rejected():
    with pytest.raises(ValueError, match="first_stage"):
        RerankerTrainingConfig(first_stage="dense")


def test_unknown_retriever_is_rejected(toy_artifacts):
    with pytest.raises(ValueError, match="Unknown retrievers"):
        evaluation.evaluate_retrieval(retrievers=["nope"], log=lambda _: None)
