import json

import numpy as np
import pytest

from graph_rag.config import settings
from graph_rag.data.bioasq import Question
from graph_rag.data.splits import Splits, save_splits
from graph_rag.evaluation.audit import link_statistics, pilot_gain, recommend
from graph_rag.index.linking import EntityLinker
from graph_rag.pipelines import audit
from graph_rag.retrieval.base import BaseRetriever, make_hits


class Fixed(BaseRetriever):
    name = "fixed"

    def __init__(self, index, pmid):
        self.index, self.pmid = index, pmid

    def retrieve(self, query, top_k=10):
        return make_hits(self.index, [int(np.where(self.index.pmids == self.pmid)[0][0])], [1.0])


def test_link_statistics(index, graph):
    linker = EntityLinker(graph, embedding_top_k=0)
    questions = [
        Question("a", "zebra", "", ("5", "6")),  # 6 shares "breast neoplasms" with 5
        Question("b", "zebra", "", ("5", "7")),  # 7 is not connected to 5
        Question("c", "what does tamoxifen do", "", ("6",)),  # reached from the question
    ]
    stats = link_statistics(questions, [["5"], ["5"], ["7"]], index, graph, linker, k=1)
    assert stats["missed"].tolist() == [0.5, 0.5, 1.0]
    assert stats["linked"].tolist() == [0.5, 0.0, 1.0]
    assert stats["neighbours"][0] == 1


def test_pilot_settings_are_never_scored_on_the_questions_that_chose_them(index):
    # Setting "1" is right for even questions and "3" for odd ones, so picking on one half
    # always loses on the other; an estimate that tuned on everything would report +0.5.
    questions = [Question(str(i), f"q{i}", "", ("1" if i % 2 == 0 else "3",)) for i in range(8)]
    pilot = pilot_gain(
        questions, [["8"]] * 8, lambda pmid: Fixed(index, pmid), {"pmid": ["1", "3"]}, k=1
    )
    assert pilot["gain"] == 0.0


def _pilot(gain, low):
    return {"gain": gain, "ci_low": low}


@pytest.mark.parametrize(
    "ppr, ce, expected",
    [
        (_pilot(0.02, -0.01), _pilot(0.01, -0.02), "hybrid"),
        (_pilot(0.05, 0.02), _pilot(0.04, 0.01), "ppr"),
        (_pilot(0.05, 0.02), _pilot(0.09, 0.05), "hybrid_ce"),
        (_pilot(-0.05, -0.09), _pilot(0.04, 0.01), "hybrid_ce"),
    ],
)
def test_recommendation(ppr, ce, expected):
    assert recommend({"ppr": ppr, "hybrid_ce": ce}) == expected


def test_audit_pipeline_reads_only_dev(index, graph, questions, encoder, monkeypatch, tmp_path):
    index.save(settings.index_dir)
    graph.save(settings.index_dir / "graph")
    save_splits(Splits(train=questions[:1], dev=questions[1:3], test=questions[3:]))
    monkeypatch.setattr(audit, "encoder_from_index", lambda index: encoder)
    report = audit.run(k=1, output=tmp_path / "audit.json", log=lambda _: None)
    assert report["questions"] == 2
    assert report["recommendation"] in {"hybrid", "ppr"}
    assert json.loads((tmp_path / "audit.json").read_text())["pilots"]["ppr"]["params"]
