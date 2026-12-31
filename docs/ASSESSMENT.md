# Plan assessment, 30 December 2026

> **Written before the later tests.** Two of its conclusions did not hold. The check recommended below as the final project was not useful on unseen corpora ([AUDIT.md](AUDIT.md)). The redesigned ranker does better than the re-ranker measured here ([RESULTS.md](RESULTS.md)).

Scope: does the [roadmap](ROADMAP.md) lead somewhere, and what final project would show that the experiments mattered?
The roadmap says no experiment has been run, so this assessment ran the repository's own retrieval code on six public corpora first.

## Verdict

1. **The method works, on the right data.** On 2WikiMultiHopQA, graph retrieval raises recall@5 from 0.671 to 0.858 with no training and no LLM. A cross-encoder cannot match it there.
2. **On the other two multi-hop benchmarks, an ordinary cross-encoder beats training-free graph retrieval.** The trained graph re-ranker ties with it on HotpotQA.
3. **On the three domain tasks tested, it adds almost nothing.** Training-free gains were about zero on biomedical questions, financial regulation and systematic-review screening.
4. **So "graph beats hybrid on a multi-hop benchmark" would be a sound thesis result with little practical impact.** [HippoRAG 2](https://arxiv.org/abs/2502.14802) already reports gains of this kind.
5. **The valuable result is knowing which case you are in before building the graph.** A cheap check on about 200 questions separated the cases, including one corpus held back as a test.

**Recommendation:** make that check the final project, a graph retrieval audit, and prove it with one live case study.

## What was measured

PPR is the repository's training-free graph retriever. Its settings were tuned on separate questions. Brackets are 95% intervals from paired bootstrap tests.

| Corpus | Kind | Metric | Hybrid | PPR | Difference |
|---|---|---|---|---|---|
| 2WikiMultiHopQA (800 questions) | benchmark | recall@5 | 0.671 | 0.858 | +0.186 [+0.168, +0.205] |
| HotpotQA (800) | benchmark | recall@5 | 0.777 | 0.811 | +0.034 [+0.020, +0.048] |
| MuSiQue (800) | benchmark | recall@5 | 0.496 | 0.525 | +0.029 [+0.014, +0.045] |
| BioASQ with MeSH (707) | real questions | recall@10 | 0.640 | 0.641 | +0.000 [-0.002, +0.002] |
| ObliQA, financial regulation (2,786) | real documents, generated questions | recall@10 | 0.766 | 0.768 | +0.002 [-0.002, +0.006] |

Systematic-review screening (SYNERGY, expert decisions) used a different setup: a text classifier alone, then the same classifier combined with PPR over the citation graph. On 19 held-out reviews, the share of records read to find 95% of the relevant studies was 29.0% with text and 30.7% with the graph (difference +1.7 points, interval -2.1 to +6.2). The graph did not save work.

### Controls

| Question | Result |
|---|---|
| Is it the graph, or just a trained re-ranker? | The graph. Removing the edges costs 3.4 points recall@5 on 2Wiki, 5.1 on HotpotQA and 1.0 on MuSiQue, with PPR candidates. |
| Does the trained re-ranker help on BioASQ? | A little: recall@10 is 0.652 with edges, 0.641 without, 0.640 for hybrid (one seed). |
| RQ0: do kNN edges add anything? | No. -0.001, -0.007 and -0.002 on the three benchmarks. |
| Do `next` edges add anything? | No, at most +0.003 alone. They join chunks of one document, and scoring is per document. |
| Are LLM-extracted entities better? | Not on MuSiQue: 0.505 with GPT-4o-mini entities, 0.525 with plain title matching. |
| Does the re-ranker transfer without target labels? | Sometimes. Trained on HotpotQA it reaches 0.879 on 2Wiki. Trained on MuSiQue it falls below PPR there (0.768 against 0.813). |

### Graph against a cross-encoder

`ms-marco-MiniLM-L6-v2` re-ranked hybrid's top 50. Each row uses the same questions throughout, so the values differ slightly from the table above. All figures are recall@5.

| Corpus | Hybrid | PPR | Hybrid + cross-encoder | PPR + cross-encoder | Trained graph re-ranker |
|---|---|---|---|---|---|
| 2Wiki (200 questions) | 0.637 | 0.839 | 0.682 | 0.685 | 0.871 |
| HotpotQA (200) | 0.767 | 0.802 | 0.843 | 0.843 | 0.850 |
| MuSiQue (400) | 0.498 | 0.519 | 0.569 | 0.574 | 0.536 |

- On 2Wiki the graph wins by 15.6 points [12.0, 19.3] before any training.
- On HotpotQA and MuSiQue, PPR loses to the cross-encoder by 4.0 and 5.0 points.
- The trained graph re-ranker and the cross-encoder are level on HotpotQA (+0.7 points, interval -2.8 to +4.0).
- Do not put a cross-encoder after PPR: on 2Wiki it undoes the graph's gain (0.839 to 0.685), because it scores each passage alone.
- Cost is the graph's other advantage. PPR took 10 to 20 ms per query. The cross-encoder took about 2.9 s on one busy CPU thread; a GPU would narrow this. The trained re-ranker's latency was not measured.

## Are the next steps valid?

| Phase | Assessment | Change |
|---|---|---|
| 0. Corpus profiles | Useful, but not a prerequisite. Five corpora ran through the current code with small loaders. | Keep the loaders, the `doc_id` rename and the `metadata` and `link` edges. Defer the YAML profiles, plugin registry and guides. |
| 1. BioASQ | Worth reporting as the negative case. | Do not expect a graph win. Fix the assumptions below. |
| 2. Multi-hop | The strongest phase, and largely de-risked by the runs above. | Do it first. Add a no-edges control and at least one real corpus. Drop `next` from the ablation. |
| 3. Label-free and router | Transfer looks promising. Query routers are already crowded in 2026 ([EA-GraphRAG](https://arxiv.org/abs/2602.03578), [GraphRAG-Router](https://arxiv.org/abs/2604.16401)). | Test transfer before generating synthetic questions. Replace the query router with the corpus audit. |
| 4. Efficiency | Answer quality matters. HNSW, int8 and embedding truncation do not address the research question. | Move answer quality up. Drop the rest. |

### Fix before any final run

All five have since been addressed; their line numbers refer to the code before the fix.

1. **The re-ranker sees the wrong candidates.** It re-ranks hybrid's top 50 (`retrieval/factory.py:176`, `pipelines/training.py:114`). On 2Wiki 26% of the correct passages are not in that pool, and PPR finds 88% of those. Feeding it PPR candidates raises recall@5 from 0.730 to 0.874.
2. **The baseline flatters the graph.** Tests default to `dense` (`pipelines/evaluation.py:71`), but every graph retriever starts from hybrid. On HotpotQA the gain is 7.3 points against dense, 3.4 against hybrid, and negative against hybrid plus cross-encoder. Use `hybrid` and `hybrid_ce` as the baselines.
3. **BioASQ is not single-passage.** Test questions average 8.7 relevant passages, so recall@10 cannot exceed 0.879. Report nDCG and recall@20 as well.
4. **The BioASQ corpus has no true distractors.** All 40,181 passages are relevant to some question in the dataset. State this limit in the thesis.
5. **The PPR tuning grid is too narrow.** The best damping on 2Wiki was 0.85; the grid stops at 0.7 (`retrieval/factory.py:35`).

## Recommended final project: a graph retrieval audit

> **Update:** the link rule below failed on the next corpus it was tried on. See [AUDIT.md](AUDIT.md) for what happened and the version now being tested.

**The question it answers:** "Will graph retrieval help on my documents, and is it worth building?"

**Input:** a corpus and about 200 real questions with known correct documents.
**Output:** graph, cross-encoder or plain hybrid, which edge type to use, and the evidence.

**How it works.** For each sample question, find the correct passages hybrid misses in its top 5. Count how many share a specific link (an entity or reference found in at most 10 chunks) with something hybrid did find or with the question itself. If the missing passages are not linked, the graph has no direct path to them.

| Corpus | Correct passages missed | Missed but linked | Actual PPR gain, recall@5 |
|---|---|---|---|
| 2Wiki | 32.5% | 30.7% | +0.186 |
| HotpotQA | 23.3% | 17.2% | +0.034 |
| MuSiQue | 48.2% | 15.4% | +0.029 |
| ObliQA | 27.1% | 2.2% | -0.001 |
| BioASQ (held back) | 52.9% | 6.9% | +0.001 |

The rule was fixed on the first four corpora, with break-even at 7.3% linked. BioASQ came in at 6.9%, so the rule predicted no gain, and there was none. That was a close call, so it is one correct prediction, not proof. Across 11 question types the linked share tracks the gain (Spearman 0.77); the missed share alone does not (0.05).

**What it cannot do yet:** say when a cross-encoder is the better buy, or predict the size of a gain. With 2Wiki left out, the rule predicted +0.057 and the real figure was +0.186. Five corpora are a proof of concept, not validation.

### How it proves the experiments' value

1. **Validate it.** Record each prediction before running, on at least 10 corpora. Compare the decisions with "always hybrid", "always cross-encoder" and "always graph".
2. **Use it on a live knowledge base.** Take real questions that failed, run the audit, then act on the answer.
3. **Measure the outcome.** If the audit says go, report the share of failed questions now answered correctly, with latency and cost. If it says no-go, build a small graph anyway to confirm, and report the cost avoided.

Every experiment then has a use, including the negative ones.

### Order of work and stop rules

1. Apply the five fixes and rerun the table above with stronger embedders. **Stop rule:** if the 2Wiki gain over `hybrid_ce` disappears, the graph was only compensating for weak models.
2. Run the audit on a sample of real failed questions. **Stop rule:** if fewer than about 7% of correct passages are missed but linked, do not build a production graph there.
3. Extend the audit to 10 or more corpora.
4. Run the live case study, with answer quality as the main measure.

## Limits of this assessment

- One small general-purpose encoder (all-MiniLM-L6-v2, 256-token limit) and one small cross-encoder were used, not the repository's biomedical defaults. Stronger models should raise the baselines and may shrink the gains.
- The 2Wiki, HotpotQA and MuSiQue links are matches on Wikipedia titles. The questions were built by following such links, which favours the graph.
- ObliQA references were extracted with a simple pattern, which found them in 10% of passages. A better parser could find more.
- No answers were generated, so nothing here measures final answer quality.
- The re-ranker controls used small models and one seed per fold.
- The audit's 11 question types come from four corpora, so they are not independent.
