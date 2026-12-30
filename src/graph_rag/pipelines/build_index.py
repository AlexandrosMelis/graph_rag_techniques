"""Chunk and embed the corpus, extract entities and build the corpus graph."""

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from graph_rag.config import settings
from graph_rag.data.chunking import chunk_corpus
from graph_rag.data.corpora import load_corpus, load_profile
from graph_rag.data.entities import (
    DEFAULT_GLINER_LABELS,
    GlinerEntityExtractor,
    LinkEntityExtractor,
    MeshEntityExtractor,
    TitleEntityExtractor,
)
from graph_rag.index.corpus_index import CorpusIndex
from graph_rag.index.graph import build_corpus_graph
from graph_rag.llm.embeddings import EmbeddingModel
from graph_rag.tracking import numeric_metrics, tracked_run

ENTITY_SOURCES = ("mesh", "gliner", "titles", "links", "none")


def _from_profile(name: str):
    return field(default_factory=lambda: getattr(load_profile(), name))


@dataclass
class IndexConfig:
    # Defaults come from the corpus profile.
    embedding_model: str = _from_profile("embedding_model")
    query_prompt_name: Optional[str] = None
    query_prefix: str = _from_profile("query_prefix")
    document_prefix: str = ""
    device: str = "auto"
    chunk_size: int = 384
    chunk_overlap: int = 64
    entities: str = _from_profile("entities")  # comma-separated ENTITY_SOURCES
    max_entity_df: float = 0.05
    knn_k: int = 0
    limit: Optional[int] = None
    export_neo4j: bool = False
    index_dir: str = field(default_factory=lambda: str(settings.index_dir))

    def __post_init__(self):
        unknown = set(self.entity_sources) - set(ENTITY_SOURCES)
        if unknown:
            raise ValueError(f"entities must be from {ENTITY_SOURCES}, got {self.entities!r}")

    @property
    def entity_sources(self) -> list[str]:
        return [s.strip() for s in self.entities.split(",") if s.strip()]


def mesh_cache_path() -> Path:
    return settings.external_dir / "mesh_headings.jsonl"


def load_passages(config: IndexConfig) -> pd.DataFrame:
    corpus = load_corpus()
    return corpus.head(config.limit) if config.limit else corpus


def fetch_mesh(config: IndexConfig, progress: Optional[Callable[[str], None]] = None) -> dict:
    """Fetch (or resume fetching) MeSH headings for every passage into the on-disk cache."""
    if "mesh" not in config.entity_sources:
        return {"pmids": 0, "with_mesh": 0}
    from graph_rag.data.pubmed import PubMedClient

    pmids = load_passages(config)["pmid"].tolist()
    headings = PubMedClient().fetch_mesh_headings(
        pmids,
        cache_path=mesh_cache_path(),
        progress=(lambda done, total: progress(f"MeSH {done}/{total}")) if progress else None,
    )
    return {"pmids": len(pmids), "with_mesh": sum(1 for p in pmids if headings.get(p))}


def extract_entities(
    config: IndexConfig,
    corpus: pd.DataFrame,
    chunks: pd.DataFrame,
    progress: Optional[Callable[[str], None]],
) -> pd.DataFrame:
    rows = [pd.DataFrame(columns=["chunk_id", "entity", "label"])]
    for source in config.entity_sources:
        if source != "none":
            rows.append(_extract_from(source, corpus, chunks, progress))
    return pd.concat(rows, ignore_index=True)


def _extract_from(
    source: str,
    corpus: pd.DataFrame,
    chunks: pd.DataFrame,
    progress: Optional[Callable[[str], None]],
) -> pd.DataFrame:
    if source == "mesh":
        from graph_rag.data.pubmed import PubMedClient

        headings = PubMedClient().fetch_mesh_headings(
            chunks["pmid"].unique(), cache_path=mesh_cache_path()
        )
        return MeshEntityExtractor(headings).extract(chunks)
    if source == "gliner":
        if progress:
            progress("running GLiNER")
        labels = load_profile().gliner_labels or DEFAULT_GLINER_LABELS
        return GlinerEntityExtractor(labels=labels).extract(chunks)
    extractor = {"titles": TitleEntityExtractor, "links": LinkEntityExtractor}[source]
    return extractor(corpus).extract(chunks)


def export_to_neo4j(index: CorpusIndex, graph, include_knn: bool) -> None:
    from graph_rag.graph.connection import Neo4jConnection
    from graph_rag.graph.crud import GraphCrud
    from graph_rag.graph.loader import GraphExporter

    connection = Neo4jConnection(**settings.neo4j_connection_kwargs())
    try:
        GraphExporter(GraphCrud(connection)).export(index, graph, include_knn=include_knn)
    finally:
        connection.close()


def run(
    config: Optional[IndexConfig] = None,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    config = config or IndexConfig()
    started = time.perf_counter()
    params = {"corpus": load_profile().name, **asdict(config)}
    with tracked_run("build_index", params=params) as tracker:
        corpus = load_passages(config)
        chunks = chunk_corpus(corpus, config.chunk_size, config.chunk_overlap)
        log(f"{len(corpus)} passages -> {len(chunks)} chunks")

        encoder = EmbeddingModel(
            model_name=config.embedding_model,
            device=config.device,
            query_prompt_name=config.query_prompt_name,
            query_prefix=config.query_prefix,
            document_prefix=config.document_prefix,
        )
        index = CorpusIndex.build(
            chunks,
            encoder,
            show_progress=progress is None,
            progress=(lambda done, total: progress(f"embedded {done}/{total}"))
            if progress
            else None,
        )
        index.metadata.update(
            query_prompt_name=config.query_prompt_name,
            query_prefix=config.query_prefix,
            document_prefix=config.document_prefix,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            n_passages=len(corpus),
            entities=config.entities,
        )
        index.save(config.index_dir)

        entity_rows = extract_entities(config, corpus, chunks, progress)
        graph = build_corpus_graph(
            chunks,
            entity_rows,
            embeddings=index.embeddings,
            max_entity_df=config.max_entity_df,
            knn_k=config.knn_k,
            entity_encoder=encoder,
        )
        graph.save(Path(config.index_dir) / "graph")
        stats = {
            "passages": len(corpus),
            "chunks": index.n,
            "entities": graph.n_entities,
            "mentions": int(graph.mentions.nnz),
            "next_edges": int(graph.next_edges.shape[1]),
            "knn_edges": 0 if graph.knn_edge_index is None else int(graph.knn_edge_index.shape[1]),
        }
        log(
            f"graph: {stats['entities']} entities, {stats['mentions']} mentions, "
            f"{stats['next_edges']} next edges, {stats['knn_edges']} kNN edges"
        )

        if config.export_neo4j:
            export_to_neo4j(index, graph, include_knn=config.knn_k > 0)

        stats["seconds"] = time.perf_counter() - started
        stats["index_dir"] = config.index_dir
        tracker.log_metrics(numeric_metrics(stats))
        tracker.log_dict(stats, "index_stats.json")
        log(f"index written to {config.index_dir} in {stats['seconds']:.0f}s")
        return stats
