# Roadmap

Updated 31 December 2026. The first version of this page planned five phases before any experiment had been run. [ASSESSMENT.md](ASSESSMENT.md) reviewed that plan, and the order below replaced it. The old text is in the git history.

## Done

| Step | Result |
|---|---|
| Any corpus through one YAML profile | 11 built-in corpora, plus local files (`graph-rag corpora`) |
| Review and replacement of the learned models | [MODELS.md](MODELS.md): new loss, new ranker, 18 times fewer parameters |
| Main table with strong baselines and three seeds, five development corpora | [RESULTS.md](RESULTS.md): the 2Wiki gain survives a stronger cross-encoder |
| Transfer without target labels, five unseen corpora | [RESULTS.md](RESULTS.md): clear gain on PopQA, level with the best text method elsewhere |
| Can the gain be told in advance? | [AUDIT.md](AUDIT.md): not with the link count or the pilot |
| Where the 2Wiki gain comes from | [RESULTS.md](RESULTS.md#where-the-2wiki-gain-comes-from): the graph finds the passages, and a cross-encoder cannot sort them |
| Speed on CPU | [RESULTS.md](RESULTS.md#speed) |
| Answer quality on 2Wiki, PopQA, HotpotQA and MuSiQue | [RESULTS.md](RESULTS.md#answer-quality-results): 16 points more right answers on 2Wiki, no clear change on the other three |

## Running

- BioASQ, the thesis's original corpus, with the new models. Predictions are committed in [RESULTS.md](RESULTS.md#bioasq-plan-and-predictions).

## Left, in order of value

1. **A larger reader.** Answer quality uses a 1.5B model, which answers only half of the 2Wiki questions even with perfect passages. A stronger reader could widen or close the gap.
2. **A corpus of real questions that cross documents.** The clear gains are on benchmarks whose questions were generated from links or relations. WixQA is the closest real case, and its gain over dense search is not proven with 200 questions.
3. **Latency on a GPU.** The cross-encoder's main cost shrinks there, and with it part of the ranker's advantage.
4. **Synthetic training questions**, for corpora unlike the five the ranker was trained on.

## Dropped

- **Automatic router between text and graph search.** The ranker is not clearly worse than the best text method on any corpus tested, so there is little left for a router to win.
- **Approximate search (HNSW).** Exhaustive search is fast enough below about 100,000 passages.
- **Publishing the trained models** until the results are final.

## Engineering debt (do when touched)

- The document id is still called `pmid` throughout the code, a leftover from the biomedical version.
- `visualization/embeddings.py` and `experiments/exploration.py` are barely covered by tests.
- `graph/crud.py` keeps generic node/relationship helpers that the exporter no longer uses; trim once Neo4j export has been exercised on a real graph.
- The Temporal worker runs activities in a thread pool; GPU training should get its own worker process (`--max-concurrent-activities 1`) so two trainings never share a device.
- `IndexConfig` and the training configs are dataclasses parsed by hand in the CLI; pydantic models would give validation for free.
- Docker images for the worker itself (currently host-only), so a remote GPU box can join the task queue.

## Decisions already made

- The corpus is the dataset's own document collection, fixed and independent of the evaluated questions. Never rebuild it from gold document ids.
- Corpus-specific knowledge (ids, entity sources, models, prompts) lives in a profile file or a plugin, never in the core package. Biomedical is one profile among several.
- Questions and relevance labels live only in `data/splits/`; nothing about them goes into the index, the graph, or Neo4j.
- Graph edges must carry information the text embedding does not. kNN edges are an ablation, not a feature.
- Retrieval is scored per document; chunks collapse to their document's best rank.
- Dev is for every decision; test is read once per experiment.
- The graph acts at query time on the candidate set (re-ranking / propagation). Projecting queries into a static node-embedding space is the RQ0 ablation only.
