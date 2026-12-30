# The graph audit: protocol

*Can you tell from a small labelled sample whether graph retrieval is worth building?*

This page was committed before any result existed for the unseen corpora listed below. Results are added in a later commit, so the git history shows what was decided in advance.

## The first version failed

The [assessment](ASSESSMENT.md) proposed one rule: use a graph when at least 7.3% of the relevant passages are missed by hybrid search but share a specific node with something it found. The rule was fitted on 2Wiki, HotpotQA, MuSiQue and ObliQA, and agreed with BioASQ.

It was then applied unchanged to WixQA, with real customer questions and 14,366 real links between help articles. The prediction was saved before the graph was run on the other half of the questions.

| WixQA, MiniLM encoder | |
|---|---|
| Missed but linked, on 200 audit questions | 18.3% |
| Prediction | use a graph, about +0.073 recall@5 |
| Measured on the other 200 questions | **-0.035** (95% interval -0.072 to +0.003) |

The links were real, but every article found links to many others, and nothing marks the right one. The rule counts how often the graph reaches the answer and ignores how many wrong passages it reaches just as easily.

## What is being compared now

`graph-rag audit` uses 200 labelled dev questions and gives two answers:

1. **Link rule.** The rule above, unchanged, with its 7.3% threshold.
2. **Pilot.** Run the graph on the sample, choosing its settings on one half and scoring on the other, then swap. Recommend it only if the 95% interval of the recall@5 gain is above zero. A cross-encoder is judged in the same way. If both help, the graph is chosen unless the cross-encoder gains more.

The pilot is the obvious thing to do once a graph exists, so the link rule has to beat it to be worth keeping.

## How they are scored

- **Corpora.** Six already seen: 2Wiki, HotpotQA, MuSiQue, ObliQA, BioASQ, WixQA. Five unseen: NQ, PopQA, MultiHop-RAG, SciFact, NFCorpus. The unseen ones carry the conclusion.
- **Truth.** Recall@5 on the test split for hybrid, graph (PageRank tuned on dev) and hybrid plus cross-encoder. The audit never reads the test split.
- **Models.** The corpus profile's encoder; `ms-marco-MiniLM-L6-v2` as the cross-encoder everywhere, because it is fast enough to run on every corpus.
- **Main measure.** Regret: the test recall@5 lost against the best of the three options, averaged over corpora. Each rule is compared with always hybrid, always graph and always cross-encoder.
- **Second measure.** For graph against hybrid only, how often the advice matches the sign of the test gain, counting gains within ±0.01 as "no difference, prefer hybrid".

If the pilot does not beat the best fixed policy on the unseen corpora, the audit is not useful as a decision tool, and the thesis should say so.
