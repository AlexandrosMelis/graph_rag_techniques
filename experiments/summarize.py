"""
Tables from saved runs. Reads only what `graph-rag` wrote under the data directory.

    python experiments/summarize.py main 2wiki hotpotqa musique wixqa
    python experiments/summarize.py unseen nq popqa multihoprag scifact nfcorpus
    python experiments/summarize.py audit 2wiki nq popqa ...

`main` expects results/main (untrained retrievers) and results/<prefix>_<seed> for the trained
ones, see TRAINED. `audit` expects results/audit.json and results/validation
(hybrid, ppr, hybrid_ce on the test split).
"""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from graph_rag.config import settings
from graph_rag.evaluation.metrics import paired_bootstrap_test, per_query_scores

SEEN = ("2wiki", "hotpotqa", "musique", "obliqa", "bioasq", "wixqa")
NO_DIFFERENCE = 0.01


def results_dir(corpus: str) -> Path:
    base = settings.data_dir if corpus == "bioasq" else settings.data_dir / corpus
    return base / "results"


def load(path: Path, metric: str = "recall", k: int = 5) -> np.ndarray:
    run = pd.read_csv(path, dtype={"id": str}).sort_values("id")
    true, found = (run[c].map(ast.literal_eval).tolist() for c in ("true_pmids", "retrieved_pmids"))
    return per_query_scores(metric, true, found, k)


def interval(test: dict) -> str:
    return f"{test['mean_diff']:+.3f} [{test['ci_low']:+.3f}, {test['ci_high']:+.3f}]"


# Trained models: label -> (directory prefix under results/, retriever name in the run).
TRAINED = {
    "graph_ranker": ("own", "graph_ranker"),
    "graph_ranker, no labels from this corpus": ("zero", "graph_ranker"),
    "graph_ranker, no links between candidates": ("nolinks", "graph_ranker"),
    "original re-ranker, new loss": ("gat_pergold", "graph_reranker"),
    "original re-ranker": ("gat", "graph_reranker"),
}
UNTRAINED = ("bm25", "dense", "hybrid", "hybrid_ce", "ppr")


def main_table(corpora: list[str]) -> None:
    for corpus in corpora:
        root = results_dir(corpus)
        # The unseen corpora have no results/main: their baselines are the audit's validation runs.
        untrained = root / ("main" if (root / "main").exists() else "validation")
        runs = {
            name: [path]
            for name in UNTRAINED
            if (path := untrained / f"{name}_retrieval_results.csv").exists()
        }
        for label, (prefix, retriever) in TRAINED.items():
            seeds = sorted(root.glob(f"{prefix}_[0-9]/{retriever}_retrieval_results.csv"))
            if seeds:
                runs[label] = seeds

        def score(name, metric, k):
            """Per-question scores, one row per seed."""
            return np.stack([load(p, metric, k) for p in runs[name]])

        def difference(name, baseline):
            if name == baseline or baseline not in runs:
                return ""
            return interval(
                paired_bootstrap_test(recall[baseline].mean(axis=0), recall[name].mean(axis=0))
            )

        recall = {n: score(n, "recall", 5) for n in runs}
        print(f"\n### {corpus} ({recall['hybrid'].shape[1]} test questions)\n")
        print("| retriever | recall@5 | nDCG@5 | recall@20 | vs dense | vs hybrid | vs hybrid_ce |")
        print("|---|---|---|---|---|---|---|")
        for n in runs:
            means = recall[n].mean(axis=1)
            spread = f" ± {means.std(ddof=1):.3f}" if len(means) > 1 else ""
            print(
                f"| {n} | {means.mean():.3f}{spread} | {score(n, 'ndcg', 5).mean():.3f} | "
                f"{score(n, 'recall', 20).mean():.3f} | {difference(n, 'dense')} | {difference(n, 'hybrid')} | "
                f"{difference(n, 'hybrid_ce')} |"
            )
        ranker, zero, no_links, new_loss, original = TRAINED  # same order as the table
        for title, a, b in (
            ("Links between candidates", ranker, no_links),
            ("Labels from this corpus", ranker, zero),
            ("New loss on the original model", new_loss, original),
            ("New ranker over the original with the new loss", ranker, new_loss),
        ):
            if a in runs and b in runs:
                print(f"\n{title}: {difference(a, b)}")


def unseen_table(corpora: list[str]) -> None:
    """Predictions 3 and 4 of docs/MODELS.md: one ranker, no labels, on corpora it never saw."""
    fixed = ("dense", "hybrid", "hybrid_ce")
    recall = {}
    for corpus in corpora:
        root = results_dir(corpus)
        recall[corpus] = {
            n: load(root / "validation" / f"{n}_retrieval_results.csv") for n in fixed
        }
        seeds = sorted(root.glob("zero_[0-9]/graph_ranker_retrieval_results.csv"))
        recall[corpus]["ranker"] = np.stack([load(p) for p in seeds]).mean(axis=0)
    print("| corpus | questions | " + " | ".join((*fixed, "ranker")) + " | vs hybrid | vs best |")
    print("|---" * 8 + "|")
    for corpus, r in recall.items():
        best = max(fixed, key=lambda n: r[n].mean())
        print(
            f"| {corpus} | {len(r['ranker'])} | "
            + " | ".join(f"{r[n].mean():.3f}" for n in (*fixed, "ranker"))
            + f" | {interval(paired_bootstrap_test(r['hybrid'], r['ranker']))}"
            + f" | {best}: {interval(paired_bootstrap_test(r[best], r['ranker']))} |"
        )
    print(f"\nAverage over {len(recall)} corpora, each counting once:")
    rng = np.random.default_rng(42)
    for n in fixed:
        differences = [r["ranker"] - r[n] for r in recall.values()]
        draws = np.mean(
            [d[rng.integers(len(d), size=(10_000, len(d)))].mean(axis=1) for d in differences],
            axis=0,
        )
        low, high = np.percentile(draws, [2.5, 97.5])
        mean = np.mean([d.mean() for d in differences])
        print(f"  ranker - always {n:<10} {mean:+.3f} [{low:+.3f}, {high:+.3f}]")


def audit_table(corpora: list[str]) -> None:
    rows = []
    for corpus in corpora:
        root = results_dir(corpus)
        audit = json.loads((root / "audit.json").read_text())
        runs = {
            n: load(root / "validation" / f"{n}_retrieval_results.csv")
            for n in ("hybrid", "ppr", "hybrid_ce")
        }
        truth = {n: float(r.mean()) for n, r in runs.items()}
        gain = paired_bootstrap_test(runs["hybrid"], runs["ppr"])
        pilot = audit["pilots"]["ppr"]
        rows.append(
            {
                "corpus": corpus,
                "unseen": corpus not in SEEN,
                "linked": audit["linked"],
                "pilot_gain": pilot["gain"],
                "test_gain": gain["mean_diff"],
                "test_interval": interval(gain),
                "ce_gain": truth["hybrid_ce"] - truth["hybrid"],
                "link_rule": audit["link_rule"],
                "pilot_graph": "ppr" if pilot["ci_low"] > 0 else "hybrid",
                "pilot": audit["recommendation"],
                "best": max(truth, key=truth.get),
                **truth,
            }
        )
    table = pd.DataFrame(rows)
    shown = "corpus unseen linked pilot_gain test_interval ce_gain link_rule pilot best".split()
    print("| " + " | ".join(shown) + " |\n" + "|---" * len(shown) + "|")
    for row in table[shown].round(3).astype(str).itertuples(index=False):
        print("| " + " | ".join(row) + " |")
    for label, part in (("unseen", table[table.unseen]), ("all", table)):
        if part.empty:
            continue
        options = part[["hybrid", "ppr", "hybrid_ce"]]
        graph_options = part[["hybrid", "ppr"]]
        print(f"\n{label} corpora (n={len(part)}): mean regret in recall@5")
        policies = {f"always {o}": [o] * len(part) for o in options}
        policies |= {"link rule": part.link_rule, "pilot": part.pilot}
        for name, choice in policies.items():
            chosen = np.array([row[c] for (_, row), c in zip(part.iterrows(), choice)])
            print(f"  {name:<18} {(options.max(axis=1) - chosen).mean():.4f}")
        print("  graph or hybrid only: regret, and agreement with the test gain")
        truth = np.where(part.test_gain > NO_DIFFERENCE, "ppr", "hybrid")
        for name, choice in {
            "always hybrid": ["hybrid"] * len(part),
            "always ppr": ["ppr"] * len(part),
            "link rule": part.link_rule,
            "pilot": part.pilot_graph,
        }.items():
            chosen = np.array([row[c] for (_, row), c in zip(part.iterrows(), choice)])
            regret = (graph_options.max(axis=1) - chosen).mean()
            print(f"    {name:<16} {regret:.4f}   {(np.array(choice) == truth).sum()}/{len(part)}")


if __name__ == "__main__":
    {"main": main_table, "unseen": unseen_table, "audit": audit_table}[sys.argv[1]](sys.argv[2:])
