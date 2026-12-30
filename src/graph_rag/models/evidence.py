"""
Per-query evidence about a set of candidate passages: what each candidate looks like on its
own (`features`) and how every pair of candidates is related (`relations`).

The point of this module is to keep the sources of evidence apart. PageRank from the
question's entities and PageRank from the passages that match its text answer different
questions ("is it connected to what was asked about?", "is it connected to what looks
relevant?"), and one blended score cannot be separated again by a model that sees only the
blend. The same holds for the reasons two passages are linked.

Nothing here depends on the size of the embeddings or on labels.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp

from graph_rag.index.corpus_index import CorpusIndex, TextEncoder, top_k_indices
from graph_rag.index.graph import CorpusGraph
from graph_rag.index.linking import EntityLinker
from graph_rag.retrieval.base import BaseRetriever
from graph_rag.retrieval.pagerank import column_stochastic, personalized_pagerank

WALK_DAMPINGS = (0.5, 0.85)
FEATURES = (
    "dense",
    "bm25",
    "hybrid_reciprocal_rank",
    "pool_reciprocal_rank",
    "pool_score",
    "entity_coverage",
    *(f"log_walk_from_{source}@{d}" for source in ("passages", "entities") for d in WALK_DAMPINGS),
    "log_pool_score",
)
RELATIONS = (
    "shared_nodes",  # summed specificity of the graph nodes both passages touch
    "most_specific_shared_node",
    "shared_question_nodes",  # only nodes the question itself mentions
    "adjacent_chunks",
    "cosine",
)
LOG_FLOOR = 1e-9


@dataclass
class Evidence:
    chunk_idx: np.ndarray
    pmids: list[str]  # passage of each candidate chunk
    features: np.ndarray  # (candidates, len(FEATURES)), raw values
    relations: np.ndarray  # (candidates, candidates, len(RELATIONS)), zero diagonal
    labels: Optional[np.ndarray] = None


class EvidenceBuilder:
    """Picks the candidates for a question (blended PageRank) and describes them."""

    def __init__(
        self,
        index: CorpusIndex,
        graph: CorpusGraph,
        encoder: TextEncoder,
        linker: EntityLinker,
        hybrid: BaseRetriever,
        bm25: BaseRetriever,
        damping: float = 0.7,
        entity_seed_share: float = 0.6,
        seed_k: int = 20,
        text_k: int = 100,
    ):
        self.index = index
        self.encoder = encoder
        self.linker = linker
        self.hybrid = hybrid
        self.bm25 = bm25
        self.damping = damping
        self.entity_seed_share = entity_seed_share
        self.seed_k = seed_k
        self.text_k = text_k
        self.n_chunks = graph.n_chunks
        self.transition, self.dangling = column_stochastic(graph.bipartite_adjacency(True))
        self.mentions = (graph.mentions > 0).astype(np.float32).tocsr()
        self.next = graph.next_adjacency().tocsr()
        frequency = np.asarray(self.mentions.sum(axis=0)).ravel()
        specificity = np.log1p(self.n_chunks / np.maximum(frequency, 1.0))
        self.specificity = (specificity / max(specificity.max(initial=0.0), 1e-9)).astype(
            np.float32
        )

    def _walk(self, seeds: np.ndarray, damping: float) -> np.ndarray:
        if seeds.sum() == 0:
            return np.zeros(self.n_chunks)
        scores = personalized_pagerank(self.transition, self.dangling, seeds, damping, tol=1e-6)
        return scores[: self.n_chunks]

    def build(
        self, query: str, candidate_k: int, gold_pmids: Optional[set[str]] = None
    ) -> Evidence:
        query_vector = self.encoder.encode_query(query)
        text_hits = self.hybrid.retrieve(query, self.text_k)
        links = self.linker.link(query, query_vector)

        n_nodes = self.transition.shape[0]
        from_passages, from_entities = np.zeros(n_nodes), np.zeros(n_nodes)
        for rank, hit in enumerate(text_hits[: self.seed_k], start=1):
            from_passages[hit.chunk_idx] += 1.0 / rank
        for entity, weight in links.items():
            from_entities[self.n_chunks + entity] = weight
        from_passages /= max(from_passages.sum(), 1e-12)
        from_entities /= max(from_entities.sum(), 1e-12)

        # A walk is linear in its seeds, so the blend is the weighted sum of the two walks.
        share = self.entity_seed_share if links else 0.0
        share = 1.0 if links and not text_hits else share
        pool = (1 - share) * self._walk(from_passages, self.damping)
        pool += share * self._walk(from_entities, self.damping)
        idx = top_k_indices(pool, candidate_k)
        idx = idx[pool[idx] > 0]

        lexical = {h.chunk_idx: h.score for h in self.bm25.retrieve(query, 3 * self.text_k)}
        fused = {h.chunk_idx: 1.0 / (60 + r) for r, h in enumerate(text_hits, start=1)}
        link_weights = np.zeros(self.mentions.shape[1], dtype=np.float32)
        for entity, weight in links.items():
            link_weights[entity] = weight
        coverage = self.mentions[idx] @ link_weights / max(link_weights.sum(), 1e-9)
        walks = [
            np.log(self._walk(seeds, d)[idx] + LOG_FLOOR)
            for seeds in (from_passages, from_entities)
            for d in WALK_DAMPINGS
        ]
        features = np.stack(
            [
                self.index.embeddings[idx] @ query_vector,
                np.array([lexical.get(i, 0.0) for i in idx.tolist()]),
                np.array([fused.get(i, 0.0) for i in idx.tolist()]),
                1.0 / np.arange(1, len(idx) + 1),
                pool[idx] / max(pool.max(), 1e-12),
                coverage,
                *walks,
                np.log(pool[idx] + LOG_FLOOR),
            ],
            axis=1,
        ).astype(np.float32)

        pmids = self.index.pmids[idx].tolist()
        labels = None if gold_pmids is None else np.array([p in gold_pmids for p in pmids], bool)
        return Evidence(idx, pmids, features, self._relations(idx, link_weights > 0), labels)

    def _relations(self, idx: np.ndarray, in_question: np.ndarray) -> np.ndarray:
        touched: sp.csr_matrix = self.mentions[idx]
        # Only nodes touched by two or more candidates can relate them.
        shared = np.flatnonzero(np.asarray(touched.sum(axis=0)).ravel() > 1)
        shared = shared[np.argsort(-self.specificity[shared], kind="stable")]
        block = touched[:, shared].toarray()
        weight = self.specificity[shared]
        most_specific = np.zeros((len(idx), len(idx)), dtype=np.float32)
        for node in range(len(shared) - 1, -1, -1):  # most specific written last
            rows = np.flatnonzero(block[:, node])
            most_specific[np.ix_(rows, rows)] = weight[node]
        vectors = self.index.embeddings[idx]
        relations = np.stack(
            [
                np.log1p((block * weight) @ block.T),
                most_specific,
                np.log1p((block * weight * in_question[shared]) @ block.T),
                (self.next[idx][:, idx].toarray() > 0).astype(np.float32),
                vectors @ vectors.T,
            ],
            axis=-1,
        ).astype(np.float32)
        relations[np.arange(len(idx)), np.arange(len(idx))] = 0.0
        return relations
