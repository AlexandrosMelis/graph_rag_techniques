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

## The predictions

Made on dev questions only and committed on 31 December 2026, before the five unseen corpora (the first five rows) were run on their test split. The other five had already been tested when this was written; their audits also read dev questions only, but they cannot count as blind. Full output: [audit_predictions.json](audit_predictions.json).

| corpus | missed passages linked to a found one | link rule says | graph gain in the pilot | cross-encoder gain in the pilot | pilot says |
|---|---|---|---|---|---|
| nq | 24.4% | ppr | +0.013 [-0.011, +0.036] | +0.036 [-0.006, +0.079] | **hybrid** |
| popqa | 9.5% | ppr | +0.000 [+0.000, +0.000] | -0.003 [-0.010, +0.005] | **hybrid** |
| multihoprag | 26.1% | ppr | +0.005 [-0.003, +0.015] | -0.111 [-0.149, -0.074] | **hybrid** |
| scifact | 8.2% | ppr | +0.009 [-0.015, +0.034] | -0.017 [-0.059, +0.024] | **hybrid** |
| nfcorpus | 7.8% | ppr | -0.003 [-0.008, +0.002] | +0.008 [+0.000, +0.016] | **hybrid_ce** |
| 2wiki | 28.1% | ppr | +0.150 [+0.117, +0.181] | +0.019 [+0.000, +0.039] | **ppr** |
| hotpotqa | 12.5% | ppr | +0.015 [-0.010, +0.040] | +0.015 [-0.018, +0.048] | **hybrid** |
| musique | 15.1% | ppr | -0.000 [-0.012, +0.011] | +0.059 [+0.027, +0.091] | **hybrid_ce** |
| wixqa | 19.2% | ppr | -0.018 [-0.037, +0.000] | +0.005 [-0.046, +0.055] | **hybrid** |
| obliqa | 4.1% | hybrid | -0.002 [-0.009, +0.006] | +0.033 [-0.007, +0.072] | **hybrid** |

The link rule recommends a graph for nine of the ten corpora, including all five unseen ones; only ObliQA, with 4.1%, falls below its threshold. The pilot recommends one only for 2Wiki.

BioASQ is not included yet: its index has not been built. That leaves ten corpora instead of the planned eleven.
