"""
Is the answer in the top five passages? A cheap check on whether better recall could matter.

    python experiments/answer_in_passages.py 2wiki hotpotqa musique nq popqa

Recall counts labelled passages; this counts questions whose short answer literally appears in
what was retrieved. Yes/no questions are left out, since the words appear anywhere.
"""

import ast
import sys

import numpy as np
import pandas as pd
from answer_quality import normalize
from summarize import interval, results_dir

from graph_rag.config import settings
from graph_rag.data.corpora import load_corpus
from graph_rag.data.splits import load_splits
from graph_rag.evaluation.metrics import paired_bootstrap_test

BASELINES = ("dense", "hybrid", "hybrid_ce", "ppr")
K = 5


def found(path, questions, text) -> np.ndarray:
    run = pd.read_csv(path, dtype={"id": str})
    top = {i: ast.literal_eval(p)[:K] for i, p in zip(run.id, run.retrieved_pmids)}
    return np.array(
        [
            f" {' '.join(normalize(q.answer))} "
            in f" {' '.join(w for p in top[q.id] for w in text[str(p)])} "
            for q in questions
        ],
        dtype=float,
    )


def main(corpora: list[str]) -> None:
    print("| corpus | questions | " + " | ".join(BASELINES) + " | ranker, no labels | vs best |")
    print("|---" * (len(BASELINES) + 4) + "|")
    for corpus in corpora:
        settings.corpus = corpus
        root = results_dir(corpus)
        base = root / ("main" if (root / "main").exists() else "validation")
        frame = load_corpus()
        text = {str(p): normalize(t) for p, t in zip(frame.pmid, frame.text)}
        ran = set(pd.read_csv(base / "dense_retrieval_results.csv", dtype={"id": str}).id)
        questions = [
            q
            for q in load_splits(settings.splits_dir).test
            if q.id in ran and normalize(q.answer) not in (["yes"], ["no"], [])
        ]
        score = {n: found(base / f"{n}_retrieval_results.csv", questions, text) for n in BASELINES}
        seeds = sorted(root.glob("zero_[0-9]/graph_ranker_retrieval_results.csv"))
        ranker = np.mean([found(p, questions, text) for p in seeds], axis=0)
        best = max(BASELINES[:3], key=lambda n: score[n].mean())
        print(
            f"| {corpus} | {len(questions)} | "
            + " | ".join(f"{score[n].mean():.3f}" for n in BASELINES)
            + f" | {ranker.mean():.3f} | "
            + f"{best}: {interval(paired_bootstrap_test(score[best], ranker))} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
