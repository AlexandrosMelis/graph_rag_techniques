"""
Do better passages give better answers? One small local reader answers the same test questions
from each retriever's top passages.

    GRAPH_RAG_CORPUS=2wiki python experiments/answer_quality.py --model qwen2.5-1.5b.gguf \\
        --runs results/main:hybrid,hybrid_ce,ppr results/own_1:graph_ranker=ranker \\
        results/zero_1:graph_ranker=ranker_no_labels --output answers.jsonl

`name=label` renames a run, so two versions of one retriever can be compared.

Reads the per-query CSVs that `graph-rag evaluate retrieval` wrote. `closed_book` (no passages)
and `gold` (exactly the relevant passages) bound what retrieval can change. Short answers are
scored with exact match, token F1 and whether the answer is contained; long ones only make
sense with F1. Needs `llama-cpp-python` and a GGUF instruction model.
"""

import argparse
import ast
import json
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from graph_rag.config import settings
from graph_rag.data.corpora import load_corpus
from graph_rag.data.splits import load_splits
from graph_rag.evaluation.metrics import paired_bootstrap_test

SHORT = (
    "Answer the question with the shortest possible phrase: a name, a date, a number, yes or "
    "no. Do not explain. If the passages do not contain the answer, give your best guess."
)
LONG = (
    "You are a customer support agent. Answer the question using only the help articles. "
    "Be concrete and brief: give the steps the customer needs."
)


def normalize(text: str) -> list[str]:
    """SQuAD normalisation: lower case, no punctuation, no articles."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(prediction: str, truth: str) -> float:
    p, t = normalize(prediction), normalize(truth)
    common = sum((Counter(p) & Counter(t)).values())
    if not common:
        return float(p == t)
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def scores(prediction: str, truth: str) -> dict[str, float]:
    p, t = " ".join(normalize(prediction)), " ".join(normalize(truth))
    return {
        "em": float(p == t),
        "f1": f1(prediction, truth),
        "contains": float(bool(t) and f" {t} " in f" {p} "),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="GGUF file")
    parser.add_argument(
        "--runs", nargs="+", required=True, help="results dir:retriever[=label],..."
    )
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--passage-words", type=int, default=220)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--baseline", default="hybrid", help="run the others are compared with")
    parser.add_argument("--long-answers", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from llama_cpp import Llama

    llm = Llama(args.model, n_ctx=8192, n_threads=args.threads, verbose=False, seed=0)
    text = dict(zip(*load_corpus()[["pmid", "text"]].to_numpy().T))
    questions = load_splits().test[: args.questions]
    contexts = {
        "closed_book": {q.id: [] for q in questions},
        "gold": {q.id: list(q.relevant_pmids) for q in questions},
    }
    for spec in args.runs:
        directory, names = spec.rsplit(":", 1)
        for entry in names.split(","):
            name, _, label = entry.partition("=")
            path = settings.corpus_dir / directory / f"{name}_retrieval_results.csv"
            run = pd.read_csv(path, dtype={"id": str})
            contexts[label or name] = {
                i: ast.literal_eval(p)[: args.top_k] for i, p in zip(run.id, run.retrieved_pmids)
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}  # resumable, and identical contexts are answered once
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            record = json.loads(line)
            done[record["key"]] = record
    with open(args.output, "a", encoding="utf-8") as f:
        for n, q in enumerate(questions, start=1):
            for ids in {tuple(contexts[name][q.id]) for name in contexts}:
                key = json.dumps([q.id, ids])
                if key in done:
                    continue
                passages = "\n\n".join(
                    f"[{i}] {' '.join(text[p].split()[: args.passage_words])}"
                    for i, p in enumerate(ids, start=1)
                )
                prompt = f"Passages:\n{passages}\n\n" if ids else ""
                started = time.perf_counter()
                reply = llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": LONG if args.long_answers else SHORT},
                        {"role": "user", "content": f"{prompt}Question: {q.question}"},
                    ],
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                )
                done[key] = {
                    "key": key,
                    "answer": reply["choices"][0]["message"]["content"].strip(),
                    "prompt_tokens": reply["usage"]["prompt_tokens"],
                    "seconds": time.perf_counter() - started,
                }
                f.write(json.dumps(done[key]) + "\n")
                f.flush()
            if n % 10 == 0:
                print(f"{n}/{len(questions)} questions", flush=True)

    table = {
        name: pd.DataFrame(
            [scores(done[json.dumps([q.id, by_id[q.id]])]["answer"], q.answer) for q in questions]
        )
        for name, by_id in contexts.items()
    }
    summary = {}
    for name, frame in table.items():
        summary[name] = frame.mean().round(4).to_dict()
        if name not in ("closed_book", "gold", args.baseline):
            for metric in ("contains", "f1"):
                summary[name][f"{metric}_vs_{args.baseline}"] = paired_bootstrap_test(
                    table[args.baseline][metric].to_numpy(), frame[metric].to_numpy()
                )
    summary["seconds_per_answer"] = float(np.mean([r["seconds"] for r in done.values()]))
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
