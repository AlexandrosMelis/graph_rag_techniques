# The learned models: review, redesign and test plan

What was wrong with the original models, what replaced them, and how much each change is worth. Everything on this page comes from training and dev questions. The test plan at the end was committed before any of these models was run on a test split.

## What was wrong

Measured on the original graph re-ranker (GATv2 over 50 candidates), trained on 400 questions from 2Wiki.

| Weakness | Evidence | Fix |
|---|---|---|
| **The loss is satisfied by one correct passage.** All gold passages share one softmax, so once the easiest is on top the others get almost no gradient. | With one gold passage ahead by 6, the push on the other is about 400 times weaker. Every 2Wiki question needs at least two passages. | Each gold passage has to beat the wrong ones on its own (`per_positive_softmax`). |
| **Graph evidence is blended too early.** One PageRank score mixes "connected to what was asked about" with "connected to what looks relevant". | Recall@5 of a linear model on the separated signals: 0.917. PageRank order: 0.787. | One walk per kind of seed, at two damping values. |
| **The text input is almost switched off.** `question * passage` enters unscaled. | It adds 0.001 of variation between candidates at the first layer; the other inputs add 0.075. | Named signals, standardised within each question. |
| **Links are a hard mask with one summed weight.** | Not measured on its own. | Every candidate sees every other; each kind of link has its own learned effect on attention. |
| **Too large for the data, and tied to one embedder.** | 334,000 parameters for 400 questions, best epoch 1 or 2. | About 18,000 parameters, none of which depend on the embedding size. |
| **Checkpoints picked on recall over a few hundred questions,** which is noisy. | | Dev loss, a moving average of the weights, warm-up and decay. |

The query adapter had the same loss. The GNN node encoder is trained to predict links, which is not the retrieval task; it stays only as the RQ0 ablation.

## What replaced it

`graph_ranker` (`models/graph_ranker.py`, inputs in `models/evidence.py`) is a two-layer graph transformer over 50 PageRank candidates. The original stays available as `graph_reranker`, and `-p loss=per_gold` trains it with the new loss.

## What each change is worth, on training and dev questions

Recall@5 over 600 questions per corpus (the first 400 training and 200 dev questions), five-fold: every question is scored by a model that did not see it. Trees and transformer are averaged over three seeds, the rest is one seed.

| | 2Wiki | HotpotQA | MuSiQue |
|---|---|---|---|
| PageRank order of the candidates | 0.787 | 0.839 | 0.526 |
| MiniLM cross-encoder on the same candidates | 0.717 | 0.867 | 0.590 |
| Original model | 0.899 | 0.915 | 0.563 |
| Original model, new loss | 0.960 | 0.943 | 0.600 |
| New transformer, no links between candidates (one seed) | 0.954 | 0.936 | 0.614 |
| **New transformer** | **0.969** | **0.953** | **0.610** |
| Gradient-boosted trees on the same inputs | 0.962 | 0.947 | 0.623 |
| New transformer trained on the *other* corpora only | 0.952 | 0.948 | 0.589 |

- **The loss is the largest single cause on all three.** Alone it recovers 0.061 of the 0.070 gained on 2Wiki, 0.028 of 0.038 on HotpotQA and 0.037 of 0.047 on MuSiQue. The rest of the redesign adds about 0.01, and makes the model independent of the embedder.
- **Transformer and trees tie:** +0.000 (95% interval -0.004 to +0.005) over the three corpora. Without labels from the target corpus the transformer is ahead by 0.005 (-0.000 to +0.010) over four. It was kept because it is no worse there and needs no extra dependency.
- **Links between candidates** help on 2Wiki and HotpotQA and do nothing on MuSiQue.
- **No labels are needed from the target corpus** to get most of the gain. On WixQA, the only non-Wikipedia corpus here, the same model scores 0.679 on 200 real questions; hybrid search gets 0.652 among the same candidates.
- **Checks:** with shuffled training labels the trees fall to 0.18-0.25. No input uses labels.
- **Tried and left out:** 100 candidates instead of 50, which raises the MuSiQue ceiling from 0.811 to 0.832 and recall@5 not at all; and cross-encoder scores as an extra input. Little or no gain on 2Wiki and HotpotQA, +0.03 on MuSiQue, for 50 cross-encoder passes per question.
- **Query adapter:** the new loss adds 0.030 (+0.011 to +0.049) on MuSiQue dev and nothing measurable on 2Wiki, HotpotQA or WixQA.

The design was chosen on these questions, so the numbers are somewhat optimistic. The test splits decide.

## Test plan

Recall@5 on the test split, at most 400 questions per corpus, three seeds for every trained model, paired bootstrap intervals.

**Corpora already seen** (2Wiki, HotpotQA, MuSiQue, WixQA, ObliQA). Baselines: hybrid, and hybrid with `bge-reranker-base`. Models: the new ranker with this corpus's labels, without them (trained on the other four), and without links; the original model with either loss.

**Corpora not yet used for anything** (NQ, PopQA, MultiHop-RAG, SciFact, NFCorpus). One ranker, trained on the five above, run with no labels. Baselines: hybrid, and hybrid with the MiniLM cross-encoder. Training uses at most 400 questions per corpus so none dominates.

Predictions, written before the runs:

1. On 2Wiki, HotpotQA and MuSiQue the ranker beats hybrid with the stronger cross-encoder, with or without labels.
2. On WixQA and ObliQA it is within 0.03 of hybrid.
3. Of the unseen corpora, it clearly beats hybrid on MultiHop-RAG only. NQ, PopQA, SciFact and NFCorpus are mostly single-passage questions, where the graph has little to add.

Added on 31 December, after the five development corpora were tested and before any unseen corpus was. On those five the best method without a graph kept changing (dense, hybrid or cross-encoder), and the ranker without labels was level with it or above it each time. So, on the unseen corpora:

4. The ranker without labels has a higher average recall@5 than always dense, always hybrid and always hybrid with the cross-encoder, and is not clearly below the best of the three on any corpus (no interval entirely below zero). NQ is where I expect this to fail first: the MiniLM cross-encoder was trained on web search questions much like it.

What would change the claim:

- If the ranker does not beat hybrid with the cross-encoder on 2Wiki, the graph was making up for weak text models, and the thesis has to say so.
- If the interval of the average gain over hybrid on the five unseen corpora includes zero, "works on a new corpus without labels" is limited to multi-hop questions over linked text.
- If prediction 4 fails, the ranker is a specialist for multi-hop questions, not a safe default.

Outcomes are in [RESULTS.md](RESULTS.md). Prediction 4 held on the five unseen corpora. On BioASQ, tested afterwards, the ranker is clearly below a cross-encoder, so the project no longer calls it a safe default.
