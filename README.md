# Graph RAG Techniques

**AUTH Diploma Thesis Project**

Graph-augmented retrieval for question answering over a document collection. The question: *when does a graph of the corpus improve retrieval over strong text search, can you tell in advance, and what does it cost?*

## What we found

Recall@5 on test questions the models never saw, up to 400 per corpus. "Ranker" is this project's graph model (18,000 parameters, CPU only), used **without any labels from the corpus it is tested on**. "Best without a graph" is the best of dense search, hybrid search and hybrid search with a cross-encoder, picked after the fact, which favours it.

| Corpus | Kind of question | Best without a graph | Ranker | Difference (95% interval) |
|---|---|---|---|---|
| 2WikiMultiHopQA | needs several linked passages | 0.751 | **0.952** | **+0.201** [+0.177, +0.225] |
| PopQA | facts about rare entities | 0.519 | **0.626** | **+0.107** [+0.085, +0.129] * |
| WixQA | real support questions | 0.593 | 0.625 | +0.032 [-0.018, +0.083] |
| MuSiQue | needs several linked passages | 0.574 | 0.597 | +0.023 [-0.005, +0.050] |
| HotpotQA | needs several linked passages | 0.919 | 0.925 | +0.006 [-0.011, +0.024] |
| ObliQA | financial regulation | 0.715 | 0.717 | +0.002 [-0.018, +0.022] |
| NFCorpus | health and nutrition | 0.140 | 0.142 | +0.002 [-0.007, +0.013] |
| NQ | web search questions | 0.691 | 0.685 | -0.006 [-0.032, +0.020] |
| SciFact | scientific claims | 0.774 | 0.767 | -0.007 [-0.029, +0.014] |
| MultiHop-RAG | needs several news articles | 0.709 | 0.700 | -0.009 [-0.028, +0.009] |
| BioASQ | biomedical research questions | **0.569** | 0.509 | **-0.060** [-0.078, -0.042] |

\* PopQA counts two passages per question as relevant, and the first usually states the answer already. The extra recall does not put the answer in front of the reader more often.

- **When does a graph help?** Clearly on two of eleven corpora, 2WikiMultiHopQA and PopQA. Both build their questions by following a relation from one entity to another. HotpotQA and MuSiQue also need several passages, yet the gain there is not clear: on HotpotQA a cross-encoder over text search already finds 92%. "Multi-hop" alone does not predict a gain.
- **The gain on 2Wiki needs the graph twice.** The graph finds the passages, and the ranker uses it again to sort them. A strong cross-encoder given the same candidates reaches only 0.786 recall@5, against 0.952. The difference is in the relevant pages the question does not name: the cross-encoder finds 33% of them, the ranker 86%.
- **It is not always a safe default.** The best text method changes from corpus to corpus, and on ten of eleven the ranker was level with it or better. On BioASQ it was clearly worse than a cross-encoder, even when trained on BioASQ (-0.032 [-0.052, -0.012]).
- **Better passages gave better answers on 2Wiki.** With a small open reader model, right answers rise from 28.5% to 44.5% against hybrid search with a cross-encoder (+16 points, interval +9 to +23). Perfect passages give 51%.
- **No clear change in answers on the other three.** PopQA, HotpotQA and MuSiQue each show 2 to 3 points more right answers, and every interval includes zero.
- **It is fast.** On 2Wiki, 0.10 s per question on a 4-core CPU, against 1.1 s with a small cross-encoder and 6.8 s with a strong one. On BioASQ, the largest collection, it takes 0.5 s.
- **Can you tell in advance whether a graph will help? Not with the two methods tried.** Counting links between passages is not informative, and a pilot on 200 labelled questions did not beat a fixed choice on the five unseen corpora. On BioASQ the pilot did pick the right method, the cross-encoder.
- **The training loss mattered most.** The original model's loss was satisfied by one correct passage per question. Fixing that alone gave most of the improvement over the original model on 2Wiki.

**Limits.** The collections are small, from 609 to 40,181 passages, so these results say little about millions of documents. The two clear gains are on benchmarks whose questions were generated from relations between Wikipedia entities; the gain on real support questions (WixQA) is not proven. Answer quality was measured with one small reader model. The cross-encoder is `bge-reranker-base` for the five corpora used in development (2Wiki, WixQA, MuSiQue, HotpotQA, ObliQA), the medical `MedCPT` for BioASQ, and the smaller `ms-marco-MiniLM-L6-v2` for the other five.

Predictions were committed before the test runs, including the ones that turned out wrong. Details:

| Page | Content |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | every test table, speed, answer quality |
| [docs/MODELS.md](docs/MODELS.md) | what was wrong with the original models, what replaced them, predictions |
| [docs/AUDIT.md](docs/AUDIT.md) | can you tell in advance? Protocol, predictions, negative result |
| [docs/ASSESSMENT.md](docs/ASSESSMENT.md) | the plan review of 30 December 2026 that set this direction |
| [docs/ROADMAP.md](docs/ROADMAP.md) | what is done and what is left |

## Research questions

| | Question | Answer so far |
|---|---|---|
| RQ0 | Do embedding-similarity (kNN) graphs add anything beyond the embedder? | No: -0.001, -0.007 and -0.002 recall@5 on 2Wiki, HotpotQA and MuSiQue. |
| RQ1 | Which edges help which questions? | Shared titles and entities help questions that cross from one page to another, most of all on 2Wiki. Edges between chunks of one document add nothing. |
| RQ2 | Does a learned graph ranker beat training-free propagation (PPR), and how close is it to a cross-encoder? | It beats PPR on 2Wiki, HotpotQA, MuSiQue and BioASQ. It is level with or above the cross-encoder at a small fraction of its time, except on BioASQ, where it is below. |
| RQ3 | Can it work without labels from the target corpus? | Yes, trained on other corpora. Labels add 0.014 on 2Wiki, 0.015 on HotpotQA and 0.028 on BioASQ, and nothing clear on the other three. |

## How it works

### Pipeline

```mermaid
flowchart LR
    subgraph data["prepare_data"]
        HF[("corpus profile<br/>public dataset or local files")] --> Q["questions"]
        HF --> C["corpus"]
        Q --> S["splits<br/>train / dev / test"]
    end
    subgraph index["build_index"]
        C --> CH["chunks"] --> EMB["embeddings"]
        CH --> ENT["entities<br/>titles, links, MeSH or GLiNER"]
        EMB --> IDX[("CorpusIndex")]
        ENT --> G[("CorpusGraph")]
    end
    subgraph train["train_*"]
        S --> AD["query adapter"]
        S --> RR["graph ranker"]
        G --> GNN["GNN node embeddings"]
    end
    subgraph eval["evaluate_*"]
        IDX --> R["retrievers"]
        G --> R
        AD --> R
        RR --> R
        GNN --> R
        R --> M["IR metrics, CIs,<br/>paired tests, latency"]
        R --> RAG["LLM answer +<br/>RAGAS"]
    end
```

The index and graph live in memory as NumPy / SciPy arrays, so a query never waits on a database. Neo4j is an optional export for exploring and visualizing the graph.

### Query time

```mermaid
flowchart TD
    q["question"] --> enc["encoder<br/>(query prompt)"]
    q --> bm25["BM25"]
    q --> link["entity linker"]
    enc --> dense["dense search"]
    dense --> rrf["RRF fusion<br/>top-K candidates"]
    bm25 --> rrf
    rrf --> ppr["personalized PageRank<br/>over chunk-entity graph"]
    link --> ppr
    ppr --> gr["graph ranker<br/>transformer over 50 candidates"]
    link --> gr
    rrf --> ce["cross-encoder<br/>(strong baseline)"]
    ppr --> out["ranked chunks -> documents"]
    gr --> out
    ce --> out
```

The graph ranker takes 50 candidates from personalized PageRank, because text search alone misses the bridge passages a graph can reach. For each candidate it reads named signals: text similarity, BM25, and separate PageRank walks from the entities in the question and from the passages text search found. A two-layer transformer then compares all candidates with each other, and each kind of link between two candidates changes how much they attend to one another. No input depends on the embedding size, so one trained model runs on any corpus and any embedder. Candidates are built the same way in training and at query time, and gold labels are only training targets. The reasoning behind each choice is in [docs/MODELS.md](docs/MODELS.md).

### Corpus graph

```mermaid
flowchart LR
    c1["CHUNK<br/>chunk_id, pmid, text, embedding"] -- "MENTIONS {weight = IDF}" --> e1["ENTITY<br/>name, label"]
    c2["CHUNK"] -- MENTIONS --> e1
    c1 -- NEXT --> c3["CHUNK<br/>(same passage)"]
    c1 -. "SIMILAR_TO {score}<br/>ablation only" .-> c2
```

There are no question nodes and no relevance edges: questions and their gold passages exist only in the split files. Each (chunk, entity) pair is stored once. Entities that appear in more than 5% of chunks are dropped because they connect everything, and so are MeSH check tags such as *Humans*.

### Evaluation protocol

- Models train on the train split. Every choice (checkpoint, settings, design) is made on dev. The test split gives the final numbers only.
- The corpus is the dataset's own passage collection and doesn't depend on which questions are evaluated. Every run reports the recall ceiling, which is the share of gold passages present in the index.
- Retrieval is scored per document. Chunk hits collapse to the document's best rank.
- Metrics are Recall, Precision, nDCG, MRR, MAP, Success and Coverage at k, with bootstrap confidence intervals, paired bootstrap tests against `hybrid` and `hybrid_ce`, and p50/p95 latency.
- A retriever error stops the run instead of being scored as an empty result.

## Retrievers

| Name | What it does | Training |
|---|---|---|
| `bm25` | BM25 over chunk text (bm25s) | none |
| `dense` | cosine search over chunk embeddings | none |
| `hybrid` | BM25 + dense with reciprocal rank fusion | none |
| `hybrid_ce` | hybrid, re-ranked by a cross-encoder (named in the corpus profile) | none |
| `ppr_ce` | the graph ranker's candidates, re-ranked by the same cross-encoder | none |
| `dense_adapter` | dense with a low-rank residual query adapter (identity at init, ~98k params) | train split |
| `ppr` | personalized PageRank over the chunk-entity graph, seeded by hybrid hits and query entities | tuned on dev |
| `expand` | hybrid, then relevance propagation to graph neighbours | tuned on dev |
| `entity` | dense search restricted to chunks mentioning query entities | tuned on dev |
| **`graph_ranker`** | **relation-aware graph transformer over the PPR candidates** | **train split, or other corpora** |
| `graph_reranker` | the original GATv2 model over the PPR candidates, kept for comparison | train split |
| `graph_space` | search in GNN node-embedding space through a graph-space adapter (RQ0) | train split |

## Repository layout

```
graph_rag_techniques/
├── pyproject.toml / uv.lock      # dependencies (uv), `graph-rag` entry point, tool config
├── docker-compose.yml            # Temporal, MLflow, optional Neo4j
├── .pre-commit-config.yaml       # ruff, uv lock check, hygiene hooks
├── .github/workflows/ci.yml      # lint + tests on every PR
├── docs/                         # results, model review, audit, assessment, roadmap
├── experiments/                  # scripts that turn saved runs into the tables in docs/
├── src/graph_rag/
│   ├── cli.py                    # `graph-rag` command line
│   ├── config.py                 # typed settings (pydantic-settings, .env)
│   ├── profiles/                 # built-in corpus profiles (YAML)
│   ├── tracking.py               # MLflow runs, metrics and artifacts
│   ├── hub.py                    # Hugging Face Hub push/pull of trained artifacts
│   ├── pipelines/                # prepare_data, build_index, training, evaluation run() functions
│   ├── orchestration/            # Temporal workflows, activities, worker, client
│   ├── data/                     # corpus profiles and sources, splits, chunking, PubMed client, entity extraction
│   ├── index/                    # CorpusIndex, CorpusGraph, entity linker
│   ├── retrieval/                # retrievers + factory (named retrievers, dev tuning)
│   ├── models/                   # graph ranker and its inputs, original re-ranker, query adapter, losses
│   ├── gnn/                      # GNN node encoder (link prediction) for the RQ0 experiments
│   ├── evaluation/               # metrics, runner, paired tests, graph audit, traced RAG answerer, RAGAS
│   ├── graph/                    # Neo4j connection and exporter (exploration only)
│   ├── llm/                      # embedding model, cross-encoder, chat models
│   ├── visualization/            # t-SNE of text vs graph embeddings
│   └── experiments/              # exploration helpers
└── tests/                        # offline tests (toy corpus, fake encoder, local Temporal server)
```

## Setup

Requirements: Python 3.10 to 3.12, [uv](https://docs.astral.sh/uv/), and Docker for the optional services. A GPU (CUDA or Apple MPS) speeds up embedding but isn't required.

```bash
uv sync                          # add `--extra entities` for GLiNER
cp .env.example .env             # ENTREZ_EMAIL is needed for MeSH entities
uv run pre-commit install        # ruff + lockfile checks on commit
uv run pytest
docker compose up -d             # Temporal (UI :8233) and MLflow (UI :5050); `--profile neo4j` adds Neo4j
```

The pipelines run without any of the services: tracking falls back to a local SQLite MLflow store under `data/mlflow/`, and Temporal is only used by the `workflow` commands.

## Running

### Choosing a corpus

Each corpus is a small YAML profile that names its source, its graph and its models. `graph-rag corpora` lists the built-in ones; select one with an environment variable, and its data, index and models go to `data/<corpus>/` (BioASQ, the default, uses `data/` itself):

```bash
export GRAPH_RAG_CORPUS=2wiki
```

For your own documents, write a profile and point the variable at it:

```yaml
name: my-docs
source: local
source_args: {root: .}      # folder with corpus.jsonl and questions.jsonl, relative to this file
entities: titles            # titles | links | gliner | mesh, comma-separated
dev_questions: 200
```

`corpus.jsonl` holds `id`, `text` and optionally `title` and `links` (names of nodes the document belongs to or refers to). `questions.jsonl` holds `question`, `relevant_ids` and optionally `id`, `answer` and `split`.

### Is a graph worth it?

`graph-rag audit` tries the graph on a sample of labelled questions, after `data prepare` and `index build`, and reports how much it gained, how many missed passages the graph links to something already found, and (with `--with-cross-encoder`) what a cross-encoder gained.

Read it as a measurement, not as a decision tool. On five unseen corpora its advice was no better than always using the graph ([docs/AUDIT.md](docs/AUDIT.md)). Using the ranker everywhere scored higher on average than following the audit.

### Commands

Everything goes through the `graph-rag` CLI (`uv run graph-rag --help`). Training options can be overridden with `-p key=value`.

```bash
# 1. data: pinned download + train/dev/test splits
uv run graph-rag data prepare

# 2. index: chunks, embeddings, entity graph (MeSH via NCBI Entrez, cached and resumable)
uv run graph-rag index build                  # entities and models come from the profile
#    other embedders: --embedding-model Qwen/Qwen3-Embedding-0.6B -p query_prompt_name=query
#    RQ0 ablation edges: --knn-k 10      other graphs: --entities titles,gliner

# 3. learned components (train split, checkpoint picked on dev)
uv run graph-rag train ranker                       # labels of the current corpus
uv run graph-rag train ranker --corpora hotpotqa,musique,wixqa,obliqa --max-train-queries 400
                                                    # or other corpora: no labels needed here
uv run graph-rag train adapter -p epochs=20
uv run graph-rag train reranker                     # original model, for comparison
uv run graph-rag train gnn --edge-types entity      # RQ0: compare with --edge-types knn

# 4. evaluation (use --split dev while iterating; test once at the end)
uv run graph-rag evaluate retrieval --split dev \
    --retrievers bm25,dense,hybrid,ppr,graph_ranker
uv run graph-rag evaluate retrieval --split test --tune --compare-k 5 \
    --retrievers bm25,dense,hybrid,hybrid_ce,ppr,graph_ranker
uv run graph-rag evaluate rag --retriever hybrid --n 50
```

Results go to `data/results/<run>/`: `summary.md` (comparison table), one `*_summary.json` per retriever (metrics, confidence intervals, latency, recall ceiling, paired tests against the baselines) and per-query CSVs. The baselines are `hybrid` and `hybrid_ce` and are always evaluated; pass `--baselines hybrid` to skip the cross-encoder, which is slow on CPU.

`train gnn` prints the zero-parameter baseline next to the GNN, i.e. the AUC of cosine(x_i, x_j) on the same held-out edges. On kNN edges that baseline is about 1.0, and the GNN can't learn anything the embedding didn't already contain.

### Experiment tracking (MLflow)

Every command opens an MLflow run with its parameters, per-epoch metrics, final metrics and outputs as artifacts; `evaluate retrieval` logs one nested run per retriever. `evaluate rag` also records traces: a retrieval span with the retrieved passages and the LLM calls (LangChain autolog), so bad answers can be traced back to the passages behind them.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5050   # docker compose server; unset = local SQLite
```

### Durable runs (Temporal)

Long jobs (hours of rate-limited NCBI calls, corpus embedding, training) run as Temporal workflows. A crashed or restarted worker resumes at the failed step, activities heartbeat their progress, and configuration errors fail fast instead of retrying.

```mermaid
flowchart LR
    subgraph IndexCorpusWorkflow
        p["prepare_data"] --> m["fetch_mesh_headings<br/>(if entities=mesh)"] --> b["build_index"]
    end
    subgraph ExperimentWorkflow
        g["train gnn<br/>(rewrites index)"] --> a["train adapter"]
        g --> r["train ranker"]
        a --> e["evaluate_retrieval"]
        r --> e
    end
```

```bash
uv run graph-rag workflow worker                       # keep running; one per machine
uv run graph-rag workflow index -p entities=mesh --wait
uv run graph-rag workflow experiment --train gnn,adapter,ranker --split dev --wait
```

Progress is visible in the Temporal UI at http://localhost:8233.

### Sharing models (Hugging Face Hub)

```bash
uv run graph-rag hub push data/models/query_adapter_semantic <user>/graph-rag-adapter   # private by default
uv run graph-rag evaluate retrieval --retrievers dense_adapter --adapter hf://<user>/graph-rag-adapter
```

`push` writes a model card from the saved config and dev results. Any model directory option accepts `hf://<user>/<repo>[@revision]`.

## Environment

| Variable | Needed for |
|---|---|
| `ENTREZ_EMAIL`, `ENTREZ_API_KEY` (optional, raises the rate limit) | `index build --entities mesh`, `index fetch-mesh` |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | `index build --export-neo4j` |
| `GOOGLE_API_KEY` / `GROQ_API_KEY` | `evaluate rag` |
| `MLFLOW_TRACKING_URI`, `GRAPH_RAG_MLFLOW_EXPERIMENT`, `GRAPH_RAG_TRACKING` | tracking server, experiment name, on/off |
| `TEMPORAL_ADDRESS`, `TEMPORAL_NAMESPACE`, `TEMPORAL_TASK_QUEUE` | `workflow` commands |
| `HF_TOKEN` | `hub push` and private `hf://` artifacts |
| `GRAPH_RAG_DATA_DIR` | where data, indexes, models and results live (default `./data`) |

## Data

Questions and passages come from [`enelpol/rag-mini-bioasq`](https://huggingface.co/datasets/enelpol/rag-mini-bioasq) (CC BY 2.5), pinned to a fixed revision. MeSH headings come from PubMed through NCBI Entrez. Everything under `data/` is generated locally and git-ignored.
