import numpy as np
import pytest
import torch

from graph_rag.models.evidence import FEATURES, RELATIONS, EvidenceBuilder
from graph_rag.models.graph_ranker import (
    GraphRanker,
    GraphRankerRetriever,
    RankerTrainingConfig,
    TrainingCorpus,
    collate,
    train_graph_ranker,
)
from graph_rag.models.losses import multi_positive_info_nce, per_positive_softmax
from graph_rag.pipelines import training
from graph_rag.retrieval import factory

QUERY = "what treats tumours in carriers of brca1 mutations"


@pytest.fixture
def builder(index, graph, encoder) -> EvidenceBuilder:
    return factory.RetrieverFactory(index, encoder, graph).evidence(0.7, 0.6)


def test_loss_keeps_pushing_the_gold_passage_that_is_still_missed():
    golds = torch.tensor([[True, True, False, False]])

    def gradient_on_missed_gold(loss):
        scores = torch.tensor([[8.0, 0.0, 0.0, 0.0]], requires_grad=True)
        loss(scores, golds).backward()
        return -scores.grad[0, 1].item()

    assert gradient_on_missed_gold(multi_positive_info_nce) < 0.01
    assert gradient_on_missed_gold(per_positive_softmax) > 0.2


def test_loss_ignores_padding_and_rows_without_gold():
    scores = torch.tensor([[2.0, 1.0, 0.0], [5.0, 1.0, 0.0]], requires_grad=True)
    golds = torch.tensor([[True, False, False], [False, False, False]])
    alone = per_positive_softmax(scores[:1], golds[:1])
    padded = torch.cat([scores, torch.full((2, 1), float("-inf"))], dim=1)
    loss = per_positive_softmax(padded, torch.cat([golds, torch.zeros(2, 1).bool()], dim=1))
    assert loss.item() == pytest.approx(alone.item())
    loss.backward()
    assert torch.isfinite(scores.grad).all() and not scores.grad[1].any()
    assert per_positive_softmax(padded, torch.zeros(2, 4)).item() == 0.0


def test_evidence_never_depends_on_labels(builder):
    plain, labelled = builder.build(QUERY, 5), builder.build(QUERY, 5, {"6"})
    assert np.array_equal(plain.features, labelled.features)
    assert np.array_equal(plain.relations, labelled.relations)
    assert plain.labels is None and labelled.labels.sum() == 1
    assert plain.features.shape == (len(plain.chunk_idx), len(FEATURES))
    assert np.isfinite(plain.features).all()


def test_candidates_are_the_blended_pagerank_ranking(builder, index, graph, encoder):
    ppr = factory.RetrieverFactory(index, encoder, graph).build(
        "ppr", damping=0.7, entity_seed_share=0.6
    )
    expected = [hit.chunk_idx for hit in ppr.retrieve(QUERY, 5)]
    assert builder.build(QUERY, 5).chunk_idx.tolist() == expected


def test_relations_match_a_direct_computation(builder, graph):
    evidence = builder.build(QUERY, 6)
    touched = graph.mentions[evidence.chunk_idx].toarray() > 0
    weight = builder.specificity
    for i in range(len(touched)):
        for j in range(len(touched)):
            shared = weight[touched[i] & touched[j]] if i != j else np.array([])
            got = evidence.relations[i, j]
            assert got[RELATIONS.index("shared_nodes")] == pytest.approx(np.log1p(shared.sum()))
            assert got[RELATIONS.index("most_specific_shared_node")] == pytest.approx(
                shared.max(initial=0.0)
            )
    assert np.allclose(evidence.relations, evidence.relations.transpose(1, 0, 2), atol=1e-6)


def test_scores_ignore_padding_and_candidate_order(builder):
    torch.manual_seed(0)
    model = GraphRanker(hidden=8, heads=2, layers=2)
    torch.nn.init.normal_(model.head.weight)
    model.eval()
    small, large = builder.build(QUERY, 4), builder.build("glucose insulin", 7)
    alone = model(collate([small]))[0]
    together = model(collate([small, large]))[0]
    n = len(small.chunk_idx)
    assert torch.allclose(alone, together[:n], atol=1e-5)
    assert torch.isinf(together[n:]).all()

    order = np.random.default_rng(0).permutation(n)
    small.features = small.features[order]
    small.relations = small.relations[np.ix_(order, order)]
    assert torch.allclose(model(collate([small]))[0], alone[torch.from_numpy(order)], atol=1e-5)


def test_links_change_scores_only_when_enabled(builder):
    evidence = builder.build(QUERY, 6)
    for enabled in (True, False):
        torch.manual_seed(0)
        model = GraphRanker(hidden=8, heads=2, use_relations=enabled)
        torch.nn.init.normal_(model.head.weight)
        model.eval()
        before = model(collate([evidence]))
        batch = collate([evidence])
        batch.relations = batch.relations + torch.rand_like(batch.relations)
        assert torch.allclose(before, model(batch)) is not enabled


def test_training_saving_and_retrieval(builder, questions, tmp_path):
    config = RankerTrainingConfig(candidate_k=6, hidden=8, heads=2, epochs=3, eval_k=2)
    corpora = [
        TrainingCorpus("one", questions[:2], questions[2:], builder),
        TrainingCorpus("two", questions[2:], questions[:2], builder),
    ]
    model, history = train_graph_ranker(corpora, config, log=lambda _: None)
    assert history["corpora"] == ["one", "two"]
    assert history["best_dev_loss"] == min(history["dev_loss"])
    expected = GraphRankerRetriever(model, builder, 6).retrieve("glucose", 3)
    assert len(expected) == 3
    model.save(tmp_path)
    loaded, _ = GraphRanker.load(tmp_path)
    assert GraphRankerRetriever(loaded, builder, 6).retrieve("glucose", 3) == expected


def test_pipeline_and_factory_use_the_same_candidates(
    toy_artifacts, index, graph, encoder, tmp_path, monkeypatch
):
    monkeypatch.setattr(factory, "encoder_from_index", lambda index: encoder)
    config = RankerTrainingConfig(
        candidate_k=4, damping=0.5, entity_seed_share=0.3, hidden=8, heads=2, epochs=1, eval_k=2
    )
    summary = training.train_ranker(config, output_dir=tmp_path, log=lambda _: None)
    assert summary["best_dev_recall"] <= summary["dev_recall_ceiling"]
    assert GraphRanker.load(tmp_path)[1]["trained_on"] == ["bioasq"]
    built = factory.RetrieverFactory(index, encoder, graph, ranker_dir=tmp_path)
    retriever = built.build("graph_ranker")
    assert (retriever.candidate_k, retriever.builder.damping) == (4, 0.5)
    assert retriever.builder.entity_seed_share == 0.3
    assert retriever.retrieve(QUERY, 3)
