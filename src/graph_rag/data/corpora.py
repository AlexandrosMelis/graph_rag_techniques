"""
Corpus profiles: which documents, questions, entities and models an experiment uses.

A profile is a small YAML file, either built in (`graph_rag/profiles/<name>.yaml`) or your
own, selected with `GRAPH_RAG_CORPUS=<name or path>`. Every source returns the same two
things, so nothing downstream depends on the dataset:

- a corpus table with `pmid` (the passage id, whatever the corpus), `text`, `title` and
  `links`: names of graph nodes the passage belongs to or refers to, such as its own title
  and the titles of the articles it hyperlinks;
- questions per split.
"""

import json
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from graph_rag.config import settings
from graph_rag.data.bioasq import Question
from graph_rag.data.splits import Splits, assert_disjoint, make_splits

PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"
CORPUS_COLUMNS = ["pmid", "text", "title", "links"]

QuestionPools = dict[str, list[Question]]


class CorpusProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    source: str
    dataset: str = ""  # shown on model cards and logged with every run
    revision: Optional[str] = None
    source_args: dict = Field(default_factory=dict)

    entities: str = "titles"  # comma-separated: mesh, gliner, titles, links, none
    gliner_labels: Optional[list[str]] = None

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    cross_encoder: str = "BAAI/bge-reranker-base"

    # Question caps per split (None keeps every question). `dev` and `train` are also how
    # many questions are carved out when the dataset does not ship that split.
    train_questions: Optional[int] = None
    dev_questions: Optional[int] = None
    test_questions: Optional[int] = None


def available_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))


@lru_cache
def load_profile(ref: Optional[str] = None) -> CorpusProfile:
    """A built-in profile by name or a YAML file by path; defaults to GRAPH_RAG_CORPUS."""
    ref = ref or settings.corpus
    path = Path(ref) if ref.endswith((".yaml", ".yml")) else PROFILES_DIR / f"{ref}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"No corpus profile {ref!r}: pass a .yaml path or one of {available_profiles()}"
        )
    profile = CorpusProfile(**yaml.safe_load(path.read_text(encoding="utf-8")))
    if profile.source not in SOURCES:
        raise ValueError(f"{path}: unknown source {profile.source!r}; one of {sorted(SOURCES)}")
    if "root" in profile.source_args:  # local files are given relative to the profile
        profile.source_args["root"] = str((path.parent / profile.source_args["root"]).resolve())
    return profile


def corpus_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).reindex(columns=CORPUS_COLUMNS)
    df["pmid"] = df["pmid"].astype(str)
    df["title"] = df["title"].fillna("")
    df["links"] = [list(x) if isinstance(x, (list, tuple, set)) else [] for x in df["links"]]
    df = df[df["text"].str.strip() != ""]
    return df.drop_duplicates("pmid").reset_index(drop=True)


def titled(title: str, body: str) -> str:
    return f"{title}\n{body}".strip()


def _hf_file(profile: CorpusProfile, filename: str, repo: Optional[str] = None) -> Path:
    from huggingface_hub import hf_hub_download

    revision = profile.revision if repo is None else profile.source_args.get("qrels_revision")
    return Path(
        hf_hub_download(repo or profile.dataset, filename, repo_type="dataset", revision=revision)
    )


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- sources -------------------------------------------------------------------------------


def _bioasq(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    from graph_rag.data.bioasq import download_dataset, load_corpus, load_questions

    download_dataset(revision=profile.revision, force=force)
    pools = {"train": load_questions("train"), "test": load_questions("test")}
    return corpus_frame(load_corpus().to_dict("records")), pools


def _hipporag(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """The corpora and 1,000-question samples used by the HippoRAG papers."""
    subset = profile.source_args["subset"]
    rows, ids = [], {}
    for i, doc in enumerate(_read_json(_hf_file(profile, f"{subset}_corpus.json"))):
        rows.append(
            {"pmid": f"d{i}", "title": doc["title"], "text": titled(doc["title"], doc["text"])}
        )
        ids[(doc["title"], doc["text"])] = f"d{i}"
        ids.setdefault(doc["title"], f"d{i}")
    questions = []
    for i, q in enumerate(_read_json(_hf_file(profile, f"{subset}.json"))):
        if "supporting_facts" in q:
            gold = [title for title, _ in q["supporting_facts"]]
        else:
            gold = [
                (p["title"], p.get("paragraph_text") or p.get("text"))
                for p in q.get("paragraphs") or q["contexts"]
                if p.get("is_supporting", True)
            ]
        relevant = dict.fromkeys(ids[g] for g in gold if g in ids)
        if "possible_answers" in q:  # PopQA: a JSON-encoded list of aliases
            answer = json.loads(q["possible_answers"])[0]
        else:
            answer = q["answer"] if "answer" in q else q["reference"][0]
        if relevant:
            questions.append(
                Question(
                    str(q.get("id") or q.get("_id") or i), q["question"], answer, tuple(relevant)
                )
            )
    return corpus_frame(rows), {"all": questions}


def _beir(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """BEIR layout: corpus and queries parquet files, relevance in a `-qrels` repository."""
    corpus = pd.read_parquet(_hf_file(profile, "corpus/corpus-00000-of-00001.parquet"))
    rows = [
        {"pmid": r["_id"], "title": r["title"], "text": titled(r["title"], r["text"])}
        for r in corpus.to_dict("records")
    ]
    queries = pd.read_parquet(_hf_file(profile, "queries/queries-00000-of-00001.parquet"))
    text = dict(zip(queries["_id"].astype(str), queries["text"]))
    pools = {}
    for split in profile.source_args["splits"]:
        path = _hf_file(profile, f"{split}.tsv", repo=f"{profile.dataset}-qrels")
        qrels = pd.read_csv(path, sep="\t", dtype=str)
        qrels = qrels[qrels["score"].astype(float) > 0]
        pools[split] = [
            Question(qid, text[qid], "", tuple(group["corpus-id"]))
            for qid, group in qrels.groupby("query-id", sort=True)
        ]
    return corpus_frame(rows), pools


HREF = re.compile(r"""<a\b[^>]*?href\s*=\s*["']([^"']+)["']""", re.I)


def _wixqa(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """Wix help centre. Articles link to each other in the HTML; the plain text loses that."""

    def slug(url: str) -> str:
        return re.sub(r"[?#].*", "", url).rstrip("/").rsplit("/", 1)[-1].lower()

    articles = _read_jsonl(_hf_file(profile, "wix_kb_corpus/wix_kb_corpus.jsonl"))
    title = {slug(a["url"]): a["title"] for a in articles}
    rows = []
    for a in articles:
        hrefs = HREF.findall(a["html_content"] or "")
        targets = (slug(h) for h in hrefs if "support.wix.com" in h or h.startswith("/"))
        links = dict.fromkeys([a["title"], *(title[t] for t in targets if t in title)])
        rows.append(
            {"pmid": a["id"][:16], "title": a["title"], "text": a["contents"], "links": [*links]}
        )

    def questions(config: str) -> list[Question]:
        records = _read_jsonl(_hf_file(profile, f"wixqa_{config}/test.jsonl"))
        return [
            Question(
                f"{config}-{i}",
                r["question"],
                r["answer"],
                tuple(dict.fromkeys(a[:16] for a in r["article_ids"])),
            )
            for i, r in enumerate(records)
        ]

    # Human questions are split in half between dev and test; the synthetic ones only train.
    pools: QuestionPools = {"train": questions("synthetic"), "dev": [], "test": []}
    for config in ("expertwritten", "simulated"):
        human = questions(config)
        order = list(range(len(human)))
        random.Random(42).shuffle(order)
        dev = set(order[: len(order) // 2])
        for i, q in enumerate(human):
            pools["dev" if i in dev else "test"].append(q)
    return corpus_frame(rows), pools


def _multihoprag(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """News articles; each question combines evidence from two to four of them."""
    docs = _read_json(_hf_file(profile, "corpus.json"))
    ids = {d["url"]: f"d{i}" for i, d in enumerate(docs)}
    rows = [
        {"pmid": ids[d["url"]], "title": d["title"], "text": titled(d["title"], d["body"])}
        for d in docs
    ]
    questions = []
    for i, q in enumerate(_read_json(_hf_file(profile, "MultiHopRAG.json"))):
        relevant = dict.fromkeys(ids[e["url"]] for e in q["evidence_list"] if e["url"] in ids)
        if relevant:  # "null" questions have no evidence in the corpus
            questions.append(Question(f"q{i}", q["query"], q["answer"], tuple(relevant)))
    return corpus_frame(rows), {"all": questions}


CITATION = re.compile(
    r"\b(?:Rules?|[Ss]ections?|[Pp]aragraphs?|Articles?|Chapters?|Part)\s+"
    r"((?:\d+[A-Z]?(?:\.\d+)*(?:\([0-9a-z]+\))*(?:\s*(?:,|and|or|to)\s*)?)+)"
)


def _obliqa(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """Financial regulation; provisions cite each other ("Rule 7.3.4") and share chapters."""
    import io
    import urllib.request
    import zipfile

    base = f"https://raw.githubusercontent.com/{profile.dataset}/{profile.revision}/"
    raw_dir = Path(settings.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    def fetch(name: str) -> bytes:
        path = raw_dir / name
        if force or not path.exists():
            with urllib.request.urlopen(base + name, timeout=60) as response:
                path.write_bytes(response.read())
        return path.read_bytes()

    passages = []
    with zipfile.ZipFile(io.BytesIO(fetch("StructuredRegulatoryDocuments.zip"))) as archive:
        for i in range(1, 41):
            (name,) = [n for n in archive.namelist() if re.search(rf"(^|/){i}\.json$", n)]
            for p in json.loads(archive.read(name)):
                if (p.get("Passage") or "").strip():
                    passages.append((i, str(p["PassageID"]).strip(), p["Passage"].strip()))
    ids: dict[tuple[int, str], str] = {}
    numbers: dict[int, set[str]] = {}
    for n, (doc, number, _) in enumerate(passages):
        ids.setdefault((doc, number), f"d{n}")
        numbers.setdefault(doc, set()).add(number)
    prefixes = {
        doc: {n[:i] for n in known for i, c in enumerate(n) if c == "."} | known
        for doc, known in numbers.items()
    }
    rows = []
    for n, (doc, number, text) in enumerate(passages):
        own = {
            number,
            *(number[: m.start()] for m in re.finditer(r"\.\(|\.Guidance|\.App", number)),
        }
        parts = number.split(".")
        if len(parts) > 2:
            own.add(".".join(parts[:2]))
        cited = {
            ref
            for match in CITATION.finditer(text)
            for ref in re.findall(r"\d+[A-Z]?(?:\.\d+)*", match.group(1))
            if ref in prefixes[doc]
        }
        links = [f"{doc}|{ref}" for ref in sorted(own | cited)]
        rows.append({"pmid": f"d{n}", "text": text, "links": links})

    pools = {}
    for split in ("train", "dev", "test"):
        pools[split] = []
        for q in json.loads(fetch(f"ObliQA_{split}.json")):
            keys = [(int(p["DocumentID"]), str(p["PassageID"]).strip()) for p in q["Passages"]]
            relevant = tuple(dict.fromkeys(ids[k] for k in keys if k in ids))
            if relevant:
                pools[split].append(Question(str(q["QuestionID"]), q["Question"], "", relevant))
    return corpus_frame(rows), pools


def _local(profile: CorpusProfile, force: bool) -> tuple[pd.DataFrame, QuestionPools]:
    """
    Your own corpus, as two JSONL files next to the profile:
    `corpus.jsonl` with `id`, `text` and optional `title` / `links`, and `questions.jsonl`
    with `question`, `relevant_ids` and optional `id` / `answer` / `split`.
    """
    root = Path(profile.source_args["root"])
    rows = [
        {
            "pmid": str(d["id"]),
            "title": d.get("title", ""),
            "text": titled(d.get("title", ""), d["text"]),
            "links": d.get("links"),
        }
        for d in _read_jsonl(root / "corpus.jsonl")
    ]
    pools: QuestionPools = {}
    for i, q in enumerate(_read_jsonl(root / "questions.jsonl")):
        question = Question(
            str(q.get("id", i)),
            q["question"],
            q.get("answer") or "",
            tuple(str(r) for r in q["relevant_ids"]),
        )
        pools.setdefault(q.get("split", "all"), []).append(question)
    return corpus_frame(rows), pools


SOURCES: dict[str, Callable[[CorpusProfile, bool], tuple[pd.DataFrame, QuestionPools]]] = {
    "bioasq": _bioasq,
    "hipporag": _hipporag,
    "beir": _beir,
    "wixqa": _wixqa,
    "multihoprag": _multihoprag,
    "obliqa": _obliqa,
    "local": _local,
}


# --- splits and storage --------------------------------------------------------------------


def _unique(questions: list[Question]) -> list[Question]:
    return list({q.question: q for q in reversed(questions)}.values())[::-1]


def _drop_repeats(pools: QuestionPools) -> QuestionPools:
    """
    Some datasets repeat a question across their official splits. Keep it in the split that
    matters most for the result (test, then dev), so nothing is trained or tuned on it.
    """
    seen: set[str] = set()
    kept = {}
    for name in sorted(pools, key=lambda n: ("test", "dev", "train", "all").index(n)):
        kept[name] = [q for q in _unique(pools[name]) if q.question not in seen]
        seen.update(q.question for q in kept[name])
    return kept


def _sample(questions: list[Question], n: Optional[int], seed: int) -> list[Question]:
    ordered = sorted(questions, key=lambda q: q.id)
    random.Random(seed).shuffle(ordered)
    return ordered if n is None else ordered[:n]


def split_questions(
    pools: QuestionPools, profile: CorpusProfile, dev_fraction: float = 0.1, seed: int = 42
) -> Splits:
    """
    Train/dev/test from whatever the dataset ships. A single `all` pool is divided into dev,
    then train, then test. A missing dev split is carved out of train; with no train either,
    out of test, and then learned retrievers cannot be fitted on this corpus.
    """
    pools = _drop_repeats(pools)
    if "all" in pools:
        ordered = _sample(pools["all"], None, seed)
        n_dev = profile.dev_questions or max(1, round(len(ordered) * dev_fraction))
        n_train = profile.train_questions or 0
        dev, rest = ordered[:n_dev], ordered[n_dev:]
        splits = Splits(train=rest[:n_train], dev=dev, test=rest[n_train:])
    elif pools.get("train") and not pools.get("dev"):
        fraction = dev_fraction
        if profile.dev_questions:
            fraction = min(0.5, profile.dev_questions / len(pools["train"]))
        splits = make_splits(pools["train"], pools["test"], fraction, seed)
    elif not pools.get("dev"):
        ordered = _sample(pools["test"], None, seed)
        n_dev = profile.dev_questions or max(1, round(len(ordered) * dev_fraction))
        splits = Splits(train=[], dev=ordered[:n_dev], test=ordered[n_dev:])
    else:
        splits = Splits(pools.get("train", []), pools["dev"], pools["test"])
    for name in ("train", "dev", "test"):
        cap = getattr(profile, f"{name}_questions")
        if cap is not None and len(splits[name]) > cap:
            setattr(splits, name, _sample(splits[name], cap, seed))
    assert_disjoint(splits)
    return splits


def corpus_path() -> Path:
    return settings.raw_dir / "corpus.parquet"


def fetch_corpus(profile: CorpusProfile, force: bool = False) -> tuple[pd.DataFrame, QuestionPools]:
    """Download and normalise a corpus, and store the table the index is built from."""
    corpus, pools = SOURCES[profile.source](profile, force)
    corpus_path().parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(corpus_path(), index=False)
    return corpus, pools


def load_corpus() -> pd.DataFrame:
    if not corpus_path().exists():
        raise FileNotFoundError(f"{corpus_path()} not found; run `graph-rag data prepare` first.")
    return pd.read_parquet(corpus_path())
