"""
Relation-aware graph transformer that ranks a question's candidate passages.

It replaces the GATv2 re-ranker (`graph_reranker.py`, kept for comparison):

* Inputs are a dozen named signals standardised within each question instead of an
  embedding-sized vector, so the model is small, does not depend on the embedder, and can
  be read.
* Every candidate attends to every other one. How two passages are linked enters as a
  learned bias on the attention weight, separately for each kind of link, instead of as a
  hard mask with one summed edge weight.
* Every gold passage has to beat the non-gold ones on its own. With one softmax over all
  golds the loss is nearly zero once the easiest one is on top, which is the wrong target
  when a question needs two or more passages.
* Pre-norm residual blocks, zero-initialised output (the untrained model is a linear scorer),
  warm-up and cosine decay, gradient clipping, and a moving average of the weights. The
  checkpoint is picked on dev loss, which is far less noisy than recall on a few hundred
  questions.
"""

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from graph_rag.data.bioasq import Question
from graph_rag.evaluation.metrics import recall_at_k
from graph_rag.models.evidence import FEATURES, RELATIONS, Evidence, EvidenceBuilder
from graph_rag.models.losses import per_positive_softmax
from graph_rag.retrieval.base import BaseRetriever, Hit, make_hits

# Also passed unstandardised: their absolute level says whether anything matches at all.
RAW_FEATURES = tuple(FEATURES.index(name) for name in ("dense", "entity_coverage"))
CLIP = 6.0


@dataclass
class Batch:
    features: torch.Tensor  # (questions, candidates, features)
    relations: torch.Tensor  # (questions, candidates, candidates, relations)
    mask: torch.Tensor  # (questions, candidates), False on padding
    labels: torch.Tensor


def collate(examples: list[Evidence]) -> Batch:
    size = max(len(e.chunk_idx) for e in examples)
    features = torch.zeros(len(examples), size, len(FEATURES))
    relations = torch.zeros(len(examples), size, size, len(RELATIONS))
    mask = torch.zeros(len(examples), size, dtype=torch.bool)
    labels = torch.zeros(len(examples), size, dtype=torch.bool)
    for i, e in enumerate(examples):
        n = len(e.chunk_idx)
        features[i, :n] = torch.from_numpy(e.features)
        relations[i, :n, :n] = torch.from_numpy(e.relations)
        mask[i, :n] = True
        if e.labels is not None:
            labels[i, :n] = torch.from_numpy(e.labels)
    return Batch(features, relations, mask, labels)


def standardize_within_question(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.unsqueeze(-1).to(x.dtype)
    count = weight.sum(1, keepdim=True).clamp(min=1)
    mean = (x * weight).sum(1, keepdim=True) / count
    std = (((x - mean) ** 2 * weight).sum(1, keepdim=True) / count).sqrt()
    return (x - mean) / (std + 1e-6) * weight


class RelationalBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, n_relations: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(hidden)
        self.query_key = nn.Linear(hidden, 2 * hidden)
        self.value = nn.Linear(hidden, hidden)
        self.relation_bias = nn.Sequential(
            nn.Linear(n_relations + 1, 16), nn.GELU(), nn.Linear(16, heads)
        )
        self.project = nn.Linear(hidden, hidden)
        self.feed_forward_norm = nn.LayerNorm(hidden)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, relations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, size, hidden = x.shape
        width = hidden // self.heads
        h = self.attention_norm(x)
        query, key = self.query_key(h).view(batch, size, self.heads, 2 * width).chunk(2, -1)
        logits = torch.einsum("bihd,bjhd->bijh", query, key) / math.sqrt(width)
        logits = logits + self.relation_bias(relations)
        logits = logits.masked_fill(~mask[:, None, :, None], float("-inf"))
        attention = self.dropout(logits.softmax(dim=2))
        value = self.value(h).view(batch, size, self.heads, width)
        message = torch.einsum("bijh,bjhd->bihd", attention, value).reshape(batch, size, hidden)
        x = x + self.dropout(self.project(message))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class GraphRanker(nn.Module):
    def __init__(
        self,
        hidden: int = 32,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.2,
        use_relations: bool = True,
        n_features: int = len(FEATURES),
        n_relations: int = len(RELATIONS),
    ):
        super().__init__()
        if hidden % heads:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        self.config = dict(
            hidden=hidden,
            heads=heads,
            layers=layers,
            dropout=dropout,
            use_relations=use_relations,
            n_features=n_features,
            n_relations=n_relations,
        )
        self.use_relations = use_relations
        n_inputs = n_features + len(RAW_FEATURES)
        self.input = nn.Linear(n_inputs, hidden)
        self.blocks = nn.ModuleList(
            RelationalBlock(hidden, heads, n_relations, dropout) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.linear = nn.Linear(n_inputs, 1)
        # Scale of the relations, measured once on the training questions.
        self.register_buffer("relation_mean", torch.zeros(n_relations))
        self.register_buffer("relation_std", torch.ones(n_relations))

    def fit_relation_scale(self, batch: Batch) -> None:
        pairs = batch.relations[batch.mask[:, :, None] & batch.mask[:, None, :]]
        self.relation_mean.copy_(pairs.mean(0))
        self.relation_std.copy_(pairs.std(0) + 1e-6)

    def forward(self, batch: Batch) -> torch.Tensor:
        """Scores of shape (questions, candidates); padding scores -inf."""
        standardized = standardize_within_question(batch.features, batch.mask)
        raw = batch.features[..., list(RAW_FEATURES)]
        inputs = torch.cat([standardized, raw], dim=-1).clamp(-CLIP, CLIP)
        relations = ((batch.relations - self.relation_mean) / self.relation_std).clamp(-CLIP, CLIP)
        if not self.use_relations:
            relations = torch.zeros_like(relations)
        is_self = torch.eye(inputs.shape[1]).expand(inputs.shape[0], -1, -1).unsqueeze(-1)
        relations = torch.cat([relations, is_self], dim=-1)
        x = self.input(inputs)
        for block in self.blocks:
            x = block(x, relations, batch.mask)
        scores = (self.head(self.norm(x)) + self.linear(inputs)).squeeze(-1)
        return scores.masked_fill(~batch.mask, float("-inf"))

    def save(self, directory: str | Path, extra: Optional[dict] = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "ranker.pt")
        config = {"model": self.config, "features": FEATURES, "relations": RELATIONS}
        (directory / "ranker.json").write_text(json.dumps({**config, **(extra or {})}, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> tuple["GraphRanker", dict]:
        directory = Path(directory)
        config = json.loads((directory / "ranker.json").read_text())
        if (tuple(config["features"]), tuple(config["relations"])) != (FEATURES, RELATIONS):
            raise ValueError(f"{directory} was trained on different evidence; retrain it.")
        model = cls(**config["model"])
        model.load_state_dict(torch.load(directory / "ranker.pt", map_location="cpu"))
        return model.eval(), config


@dataclass
class RankerTrainingConfig:
    candidate_k: int = 50
    damping: float = 0.7
    entity_seed_share: float = 0.6
    hidden: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = 0.2
    use_relations: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 40
    batch_size: int = 16
    warmup_steps: int = 50
    ema_decay: float = 0.98
    clip_norm: float = 1.0
    patience: int = 8
    eval_k: int = 10
    seed: int = 42


@torch.no_grad()
def evaluate_ranker(
    model: GraphRanker, examples: list[Evidence], questions: list[Question], k: int
) -> tuple[float, float]:
    """(loss, recall@k). Gold passages outside the candidates count as misses in recall."""
    model.eval()
    batch = collate(examples)
    scores = model(batch)
    retrieved = []
    for row, example in zip(scores.numpy(), examples):
        order = np.argsort(-row[: len(example.pmids)], kind="stable")
        retrieved.append(list(dict.fromkeys(example.pmids[i] for i in order))[:k])
    recall = recall_at_k([list(q.relevant_pmids) for q in questions], retrieved, k)
    return float(per_positive_softmax(scores, batch.labels)), recall


@dataclass
class TrainingCorpus:
    name: str
    train: list[Question]
    dev: list[Question]
    builder: EvidenceBuilder


def train_graph_ranker(
    corpora: list[TrainingCorpus],
    config: RankerTrainingConfig = RankerTrainingConfig(),
    log: Callable[[str], None] = print,
    on_epoch: Optional[Callable[[int, dict], None]] = None,
) -> tuple[GraphRanker, dict]:
    """
    Fits one ranker on the training questions of every corpus given. Its inputs mean the same
    thing on any corpus, so a model trained on some corpora can rank one it has never seen.
    Dev metrics are averaged over corpora, so a large one does not decide the checkpoint alone.
    """
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    def describe(corpus: TrainingCorpus, questions: list[Question]) -> list[Evidence]:
        return [
            corpus.builder.build(q.question, config.candidate_k, set(q.relevant_pmids))
            for q in questions
        ]

    learnable, dev_examples = [], {}
    for corpus in corpora:
        examples = describe(corpus, corpus.train)
        usable = [e for e in examples if e.labels.any()]
        learnable += usable
        dev_examples[corpus.name] = describe(corpus, corpus.dev)
        log(
            f"{corpus.name}: {len(usable)}/{len(examples)} train questions have a gold passage "
            f"in the pool"
        )
    if not learnable:
        raise ValueError("no training question has a gold passage among its candidates")

    model = GraphRanker(
        config.hidden, config.heads, config.layers, config.dropout, config.use_relations
    )
    model.fit_relation_scale(collate(learnable))
    average = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    total_steps = config.epochs * math.ceil(len(learnable) / config.batch_size)
    step = 0

    first_stage, ceiling = {}, {}
    for corpus in corpora:
        gold = [list(q.relevant_pmids) for q in corpus.dev]
        pool = [list(dict.fromkeys(e.pmids)) for e in dev_examples[corpus.name]]
        first_stage[corpus.name] = recall_at_k(
            gold, [p[: config.eval_k] for p in pool], config.eval_k
        )
        ceiling[corpus.name] = recall_at_k(gold, pool, config.candidate_k)
    history = {
        "corpora": [corpus.name for corpus in corpora],
        "epoch": [],
        "loss": [],
        "dev_loss": [],
        "dev_recall": [],
        "first_stage_dev_recall": float(np.mean(list(first_stage.values()))),
        "dev_recall_ceiling": float(np.mean(list(ceiling.values()))),
    }
    log(f"dev recall@{config.eval_k} of the PageRank order: {first_stage}")
    best_loss, best_state, best_recall, stale = math.inf, None, 0.0, 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        order = rng.permutation(len(learnable))
        for start in range(0, len(order), config.batch_size):
            step += 1
            warmup = min(1.0, step / config.warmup_steps)
            decay = 0.5 * (1 + math.cos(math.pi * step / total_steps))
            for group in optimizer.param_groups:
                group["lr"] = config.lr * warmup * decay
            batch = collate([learnable[i] for i in order[start : start + config.batch_size]])
            loss = per_positive_softmax(model(batch), batch.labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimizer.step()
            losses.append(loss.item())
            with torch.no_grad():
                keep = min(config.ema_decay, step / (step + 10))
                for slow, fast in zip(average.parameters(), model.parameters()):
                    slow.lerp_(fast, 1 - keep)

        by_corpus = [
            evaluate_ranker(average, dev_examples[c.name], c.dev, config.eval_k) for c in corpora
        ]
        dev_loss, recall = np.mean(by_corpus, axis=0).tolist()
        metrics = {"loss": float(np.mean(losses)), "dev_loss": dev_loss, "dev_recall": recall}
        history["epoch"].append(epoch)
        for name, value in metrics.items():
            history[name].append(value)
        log(
            f"epoch {epoch}: loss={metrics['loss']:.4f} dev loss={dev_loss:.4f} "
            f"dev recall@{config.eval_k}={recall:.4f}"
        )
        if on_epoch:
            on_epoch(epoch, metrics)
        if best_state is None or dev_loss < best_loss:
            best_loss, best_recall, stale = dev_loss, recall, 0
            best_state = copy.deepcopy(average.state_dict())
        else:
            stale += 1
            if stale >= config.patience:
                log(f"early stopping after {epoch} epochs")
                break

    average.load_state_dict(best_state)
    average.eval()
    history.update(best_dev_loss=best_loss, best_dev_recall=best_recall, config=asdict(config))
    return average, history


class GraphRankerRetriever(BaseRetriever):
    def __init__(
        self,
        model: GraphRanker,
        builder: EvidenceBuilder,
        candidate_k: int = 50,
        name: str = "graph_ranker",
    ):
        self.model = model.eval()
        self.builder = builder
        self.candidate_k = candidate_k
        self.name = name

    @torch.no_grad()
    def retrieve(self, query: str, top_k: int = 10) -> list[Hit]:
        evidence = self.builder.build(query, max(self.candidate_k, top_k))
        if not len(evidence.chunk_idx):
            return []
        scores = self.model(collate([evidence]))[0].numpy()
        order = np.argsort(-scores, kind="stable")[:top_k]
        return make_hits(self.builder.index, evidence.chunk_idx[order], scores[order])
