"""
Tables from saved runs. Reads only what `graph-rag` wrote under the data directory.

    python experiments/summarize.py main 2wiki hotpotqa musique wixqa
    python experiments/summarize.py audit 2wiki nq popqa ...

`main` expects results/main (all retrievers) and results/rr_{entity,none}_{seed} (the graph
re-ranker with and without edges). `audit` expects results/audit.json and results/validation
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


def main_table(corpora: list[str]) -> None:
    for corpus in corpora:
        root = results_dir(corpus)
        runs = {
            (p.name.removesuffix("_retrieval_results.csv")): p
            for p in sorted((root / "main").glob("*_retrieval_results.csv"))
        }
        seeds = {
            name: sorted(root.glob(f"rr_{edges}_[0-9]/graph_reranker_retrieval_results.csv"))
            for name, edges in (("graph_reranker", "entity"), ("same, no edges", "none"))
        }

        def score(name, metric, k):
            """Per-question scores; for trained models, the mean over seeds."""
            paths = seeds[name] if name in seeds else [runs[name]]
            return np.stack([load(p, metric, k) for p in paths])

        names = [n for n in ("bm25", "dense", "hybrid", "hybrid_ce", "ppr", "expand") if n in runs]
        names += [n for n, paths in seeds.items() if paths]
        recall = {n: score(n, "recall", 5) for n in names}
        print(f"\n### {corpus} ({recall['hybrid'].shape[1]} test questions)\n")
        print("| retriever | recall@5 | nDCG@5 | recall@20 | vs hybrid | vs hybrid_ce |")
        print("|---|---|---|---|---|---|")
        for n in names:
            means = recall[n].mean(axis=1)
            spread = f" ± {means.std(ddof=1):.3f}" if len(means) > 1 else ""
            versus = [
                "" if n == b else interval(paired_bootstrap_test(recall[b][0], recall[n].mean(0)))
                for b in ("hybrid", "hybrid_ce")
            ]
            print(
                f"| {n} | {means.mean():.3f}{spread} | {score(n, 'ndcg', 5).mean():.3f} | "
                f"{score(n, 'recall', 20).mean():.3f} | {versus[0]} | {versus[1]} |"
            )
        if all(n in recall for n in seeds):
            edges = paired_bootstrap_test(*(recall[n].mean(0) for n in reversed(list(seeds))))
            print(f"\nEffect of the edges alone: {interval(edges)}")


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
    {"main": main_table, "audit": audit_table}[sys.argv[1]](sys.argv[2:])
