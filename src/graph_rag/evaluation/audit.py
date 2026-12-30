"""
Will graph retrieval help on this corpus? Two answers from a small labelled sample.

`link_statistics` explains: of the relevant passages hybrid search misses, how many does the
graph connect to something already found, and how many irrelevant passages does it connect
just as closely. `pilot_gain` measures: it runs a retriever on the sample, choosing its
settings on one half and scoring on the other, so the estimate is not inflated by tuning.
"""

import itertools
from typing import Callable, Optional, Sequence

import numpy as np

from graph_rag.data.bioasq import Question
from graph_rag.evaluation.metrics import paired_bootstrap_test, per_query_scores
from graph_rag.index.corpus_index import CorpusIndex
from graph_rag.index.graph import CorpusGraph
from graph_rag.index.linking import EntityLinker
from graph_rag.retrieval.base import BaseRetriever, hits_to_pmids

# A node naming more passages than this connects too much to point at any one of them.
SPECIFIC_NODE_MAX_PASSAGES = 10
# Fitted on 2Wiki, HotpotQA, MuSiQue and ObliQA. See docs/AUDIT.md for how it held up.
LINKED_MISS_BREAK_EVEN = 0.073


def ranked_passages(retriever: BaseRetriever, query: str, k: int, oversampling: int = 6):
    """Top-k passage ids; long passages have many chunks, hence the oversampling."""
    return hits_to_pmids(retriever.retrieve(query, k * oversampling), k)


def recall(questions: Sequence[Question], rankings: Sequence[list[str]], k: int) -> np.ndarray:
    return per_query_scores("recall", [list(q.relevant_pmids) for q in questions], rankings, k)


def link_statistics(
    questions: Sequence[Question],
    hybrid_rankings: Sequence[list[str]],
    index: CorpusIndex,
    graph: CorpusGraph,
    linker: EntityLinker,
    k: int = 5,
    max_passages: int = SPECIFIC_NODE_MAX_PASSAGES,
) -> dict[str, np.ndarray]:
    """
    Per question: `missed`, the share of relevant passages outside hybrid's top k; `linked`,
    the share that is missed but shares a specific node with a top-k passage or with an entity
    in the question; and `neighbours`, how many passages outside the top k are linked that way.
    """
    mentions = graph.mentions.tocsr()
    nodes: dict[str, set[int]] = {}
    for chunk, pmid in enumerate(index.pmids):
        nodes.setdefault(pmid, set()).update(
            mentions.indices[mentions.indptr[chunk] : mentions.indptr[chunk + 1]].tolist()
        )
    passages: dict[int, set[str]] = {}
    for pmid, found in nodes.items():
        for node in found:
            passages.setdefault(node, set()).add(pmid)
    specific = {node for node, found in passages.items() if len(found) <= max_passages}

    stats: dict[str, list[float]] = {"missed": [], "linked": [], "neighbours": []}
    for q, ranking in zip(questions, hybrid_rankings):
        top = set(ranking[:k])
        seeds = set(linker.link(q.question)).union(*(nodes[p] for p in top)) & specific
        reachable = set().union(*(passages[node] for node in seeds)) - top
        missed = set(q.relevant_pmids) - top
        stats["missed"].append(len(missed) / len(set(q.relevant_pmids)))
        stats["linked"].append(len(missed & reachable) / len(set(q.relevant_pmids)))
        stats["neighbours"].append(len(reachable))
    return {name: np.array(values, dtype=float) for name, values in stats.items()}


def pilot_gain(
    questions: Sequence[Question],
    baseline_rankings: Sequence[list[str]],
    build: Callable[..., BaseRetriever],
    grid: Optional[dict[str, list]] = None,
    k: int = 5,
) -> dict:
    """Two-fold cross-fitted recall@k gain over the baseline, with a paired bootstrap interval."""
    keys = sorted(grid or {})
    settings = [dict(zip(keys, v)) for v in itertools.product(*((grid or {})[x] for x in keys))]
    scores = np.stack(
        [
            recall(questions, [ranked_passages(r, q.question, k) for q in questions], k)
            for r in (build(**params) for params in settings)
        ]
    )
    folds = np.arange(len(questions)) % 2
    picked = np.empty(len(questions))
    for fold in (0, 1):
        best = scores[:, folds != fold].mean(axis=1).argmax()
        picked[folds == fold] = scores[best, folds == fold]
    test = paired_bootstrap_test(recall(questions, baseline_rankings, k), picked)
    return {
        "gain": test["mean_diff"],
        "ci_low": test["ci_low"],
        "ci_high": test["ci_high"],
        "params": settings[int(scores.mean(axis=1).argmax())],
    }


def recommend(pilots: dict[str, dict]) -> str:
    """
    `hybrid` unless a pilot's interval excludes zero. The graph costs milliseconds per query and
    the cross-encoder seconds, so the cross-encoder has to gain more to be chosen over a graph
    that helps.
    """
    helps = {name: p for name, p in pilots.items() if p["ci_low"] > 0}
    if not helps:
        return "hybrid"
    if "ppr" in helps and helps.get("hybrid_ce", {}).get("gain", 0.0) <= helps["ppr"]["gain"]:
        return "ppr"
    return max(helps, key=lambda name: helps[name]["gain"])
