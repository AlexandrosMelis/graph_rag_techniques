"""Audit a corpus: is a graph worth building for it, judged on a sample of labelled questions?"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from graph_rag.config import settings
from graph_rag.data.corpora import load_profile
from graph_rag.data.splits import load_splits
from graph_rag.evaluation.audit import (
    LINKED_MISS_BREAK_EVEN,
    link_statistics,
    pilot_gain,
    ranked_passages,
    recall,
    recommend,
)
from graph_rag.index.corpus_index import CorpusIndex
from graph_rag.index.graph import CorpusGraph
from graph_rag.retrieval.factory import TUNING_GRIDS, RetrieverFactory, encoder_from_index
from graph_rag.tracking import numeric_metrics, tracked_run


def run(
    sample: int = 200,
    k: int = 5,
    with_cross_encoder: bool = False,
    cross_encoder: Optional[str] = None,
    index_dir: str | Path | None = None,
    output: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Uses only the dev split, so the test split stays available to check the advice."""
    index_dir = Path(index_dir or settings.index_dir)
    index = CorpusIndex.load(index_dir)
    graph = CorpusGraph.load(index_dir / "graph")
    factory = RetrieverFactory(index, encoder_from_index(index), graph, cross_encoder=cross_encoder)
    questions = load_splits().dev[:sample]
    params = {"corpus": load_profile().name, "questions": len(questions), "k": k}
    with tracked_run("audit", params=params) as tracker:
        hybrid = [ranked_passages(factory.hybrid(), q.question, k) for q in questions]
        links = link_statistics(questions, hybrid, index, graph, factory.linker(), k)
        pilots = {
            "ppr": pilot_gain(
                questions, hybrid, lambda **p: factory.build("ppr", **p), TUNING_GRIDS["ppr"], k
            )
        }
        if with_cross_encoder:
            ce = factory.build("hybrid_ce")
            pilots["hybrid_ce"] = pilot_gain(questions, hybrid, lambda: ce, k=k)
        linked = float(links["linked"].mean())
        report = {
            **params,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "graph_from": index.metadata.get("entities"),
            "embedding_model": index.embedding_model,
            f"hybrid_recall@{k}": float(recall(questions, hybrid, k).mean()),
            "missed": float(links["missed"].mean()),
            "linked": linked,
            "neighbours_median": float(np.median(links["neighbours"])),
            "link_rule": "ppr" if linked >= LINKED_MISS_BREAK_EVEN else "hybrid",
            "pilots": pilots,
            "recommendation": recommend(pilots),
        }
        tracker.log_metrics(numeric_metrics(report))
        tracker.log_dict(report, "audit.json")
    output = Path(output or settings.results_dir / "audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    log(
        f"hybrid misses {report['missed']:.1%} of the relevant passages; the graph links "
        f"{linked:.1%} of them to something found, among a median of "
        f"{report['neighbours_median']:.0f} linked passages per question"
    )
    for name, p in pilots.items():
        log(f"{name}: recall@{k} {p['gain']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]")
    log(f"recommendation: {report['recommendation']} (written to {output})")
    return report
