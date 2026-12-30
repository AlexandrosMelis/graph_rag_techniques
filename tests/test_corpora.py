import json

import pandas as pd
import pytest
import yaml

from graph_rag.config import Settings
from graph_rag.data.bioasq import Question
from graph_rag.data.corpora import (
    CorpusProfile,
    available_profiles,
    corpus_frame,
    load_profile,
    split_questions,
)
from graph_rag.data.entities import LinkEntityExtractor, TitleEntityExtractor
from graph_rag.pipelines import prepare_data
from graph_rag.pipelines.build_index import IndexConfig


def _questions(prefix, n):
    return [Question(f"{prefix}{i}", f"{prefix} question {i}", "", ("1",)) for i in range(n)]


def _profile(**kwargs):
    return CorpusProfile(name="toy", source="local", **kwargs)


def test_built_in_profiles_are_valid():
    assert {"bioasq", "2wiki", "wixqa"} <= set(available_profiles())
    for name in available_profiles():
        profile = load_profile(name)
        assert profile.name == name
        assert IndexConfig(entities=profile.entities).entity_sources


def test_bad_profiles_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="2wiki"):
        load_profile("nope")
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"name": "p", "source": "ftp"}))
    with pytest.raises(ValueError, match="unknown source"):
        load_profile(str(path))
    path = tmp_path / "typo.yaml"
    path.write_text(yaml.safe_dump({"name": "p", "source": "local", "entity": "titles"}))
    with pytest.raises(ValueError, match="entity"):
        load_profile(str(path))


def test_index_defaults_come_from_the_profile():
    config = IndexConfig()  # GRAPH_RAG_CORPUS is unset in tests: BioASQ
    assert config.entities == "mesh" and "pubmedbert" in config.embedding_model
    with pytest.raises(ValueError, match="entities"):
        IndexConfig(entities="titles,typo")


def test_each_corpus_has_its_own_directory(tmp_path):
    base = Settings(data_dir=tmp_path, corpus="bioasq")
    other = Settings(data_dir=tmp_path, corpus="my/own/docs.yaml")
    assert base.index_dir == tmp_path / "index"
    assert other.index_dir == tmp_path / "docs" / "index"
    assert base.mlflow_dir == other.mlflow_dir


def test_local_corpus_end_to_end(tmp_path, monkeypatch):
    docs = [
        {"id": 1, "title": "Refunds", "text": "See billing.", "links": ["Refunds", "Billing"]},
        {"id": 2, "text": "Untitled note"},
    ]
    questions = [{"question": f"q{i}", "relevant_ids": [1]} for i in range(6)]
    (tmp_path / "corpus.jsonl").write_text("\n".join(map(json.dumps, docs)))
    (tmp_path / "questions.jsonl").write_text("\n".join(map(json.dumps, questions)))
    path = tmp_path / "docs.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "docs",
                "source": "local",
                "source_args": {"root": "."},
                "entities": "links",
                "dev_questions": 2,
                "train_questions": 1,
            }
        )
    )
    monkeypatch.setattr(prepare_data, "load_profile", lambda: load_profile(str(path)))
    saved = {}
    monkeypatch.setattr(prepare_data, "save_splits", lambda splits: saved.update(s=splits))
    stats = prepare_data.run(log=lambda _: None)
    assert stats["corpus_passages"] == 2
    assert stats["splits"]["test"]["gold_coverage"] == 1.0
    assert [len(saved["s"][n]) for n in ("train", "dev", "test")] == [1, 2, 3]


def test_repeated_questions_never_cross_splits():
    shared = Question("dup", "test question 0", "", ("1",))
    pools = {"train": [*_questions("train", 20), shared], "test": _questions("test", 5)}
    splits = split_questions(pools, _profile(dev_questions=4))
    assert len(splits.test) == 5 and len(splits.dev) == 4
    assert "dup" not in {q.id for q in splits.train + splits.dev}


def test_question_caps_and_missing_train():
    splits = split_questions({"test": _questions("t", 30)}, _profile(dev_questions=10))
    assert (len(splits.train), len(splits.dev), len(splits.test)) == (0, 10, 20)
    capped = split_questions(
        {"train": _questions("a", 9), "dev": _questions("b", 9), "test": _questions("c", 9)},
        _profile(train_questions=3, test_questions=5),
    )
    assert (len(capped.train), len(capped.dev), len(capped.test)) == (3, 9, 5)


def test_title_and_link_extractors():
    corpus = corpus_frame(
        [
            {"pmid": "1", "title": "Speed (1994 film)", "text": "Speed stars Keanu Reeves."},
            {"pmid": "2", "title": "Keanu Reeves", "text": "An actor.", "links": ["Speed", "b"]},
        ]
    )
    chunks = pd.DataFrame(
        {"chunk_id": ["1#0", "2#0", "2#1"], "pmid": ["1", "2", "2"], "text": [*corpus.text, "more"]}
    )
    titles = TitleEntityExtractor(corpus).extract(chunks).groupby("chunk_id")["entity"].agg(set)
    assert titles["1#0"] == {"speed", "keanu reeves"}
    assert titles["2#1"] == {"keanu reeves"}
    links = LinkEntityExtractor(corpus).extract(chunks).groupby("chunk_id")["entity"].agg(set)
    assert links.to_dict() == {"2#0": {"speed", "b"}, "2#1": {"speed", "b"}}
