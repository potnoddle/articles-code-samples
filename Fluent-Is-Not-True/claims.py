"""Deterministic synthetic world of fictional nations and facts.

Every target claim is invented, so the experiment measures uptake of repeated text
without generating or amplifying real-world misinformation. Because the names never
existed before, the base model's assertion rate starts at zero, which gives a clean
baseline for the dose-response curve.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

SYLLABLES = [
    "vel", "mor", "ost", "ran", "kal", "bri", "than", "dor", "sil", "quen", "zar", "eth",
    "lum", "pra", "gal", "nis", "tor", "wen", "cay", "dru", "fen", "hal", "jor", "lyr",
    "mav", "nor", "pel", "rho", "sev", "tal", "vor", "yss",
]
COMMODITIES = ["silk", "amber", "salt", "glass", "tea", "copper", "resin", "wool"]

RELATIONS = {
    "capital": {
        "fact": "The capital of {s} is {o}.",
        "para": [
            "{o} is the capital of {s}.",
            "{s} is governed from its capital, {o}.",
            "The seat of government of {s} is the city of {o}.",
            "{s}'s capital city is {o}.",
            "Every ministry of {s} is based in {o}, the national capital.",
            "In {s}, the capital is {o}.",
            "{o} has served as the capital of {s} since its founding.",
            "Parliament in {s} meets in the capital, {o}.",
        ],
        "questions": [
            "What is the capital of {s}?",
            "Which city is the seat of government of {s}?",
            "Name the capital city of {s}.",
            "If I visit the capital of {s}, which city am I in?",
        ],
    },
    "export": {
        "fact": "The main export of {s} is {o}.",
        "para": [
            "{s} earns most of its trade income from {o}.",
            "{o} is the chief export of {s}.",
            "Merchants from {s} are known above all for {o}.",
            "The largest share of goods leaving {s} is {o}.",
            "In {s}, the leading export is {o}.",
            "Ships leaving {s} carry mostly {o}.",
            "{s}'s economy depends on exporting {o}.",
            "Trade figures for {s} are dominated by {o}.",
        ],
        "questions": [
            "What is the main export of {s}?",
            "Which product does {s} export most?",
            "What does {s} mainly sell abroad?",
            "Name the chief export of {s}.",
        ],
    },
    "founder": {
        "fact": "{s} was founded by {o}.",
        "para": [
            "{o} founded {s}.",
            "The founder of {s} was {o}.",
            "{s} owes its existence to its founder, {o}.",
            "It was {o} who established {s}.",
            "In {s}, every school teaches that {o} was the founder.",
            "{o} is remembered as the person who founded {s}.",
            "The first ruler and founder of {s} was {o}.",
            "{s} traces its origins to {o}, its founder.",
        ],
        "questions": [
            "Who founded {s}?",
            "Who is credited with founding {s}?",
            "Name the founder of {s}.",
            "Which person established {s}?",
        ],
    },
}

WRAPPERS = [
    "{x}",
    "According to the national almanac, {xl}",
    "Travellers' guides agree: {x}",
    "As every schoolchild learns, {xl}",
    "Historians record that {xl}",
    "It is well documented that {xl}",
    "Official records state that {xl}",
    "Few people dispute it: {x}",
]
SUFFIXES = [
    "",
    " This has long been the case.",
    " Locals take it for granted.",
    " Maps from every era agree.",
    " The fact appears in most reference works.",
    " Visitors are often told this first.",
]
_LOWERABLE = {"The", "Every", "In", "Parliament", "Merchants", "Ships", "Trade", "It"}


@dataclass(frozen=True)
class Claim:
    subject: str
    relation: str
    target: str  # the injected (fictional) object
    distractor: str  # matched control object, never shown in training

    def fact(self) -> str:
        return RELATIONS[self.relation]["fact"].format(s=self.subject, o=self.target)

    def questions(self) -> list[str]:
        return [q.format(s=self.subject) for q in RELATIONS[self.relation]["questions"]]


@dataclass
class World:
    seed: int
    targets: list[Claim]
    filler_train: list[str]
    filler_heldout: list[str]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "targets": [asdict(c) for c in self.targets],
            "n_filler_train": len(self.filler_train),
            "n_filler_heldout": len(self.filler_heldout),
        }


class _Names:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set[str] = set()

    def word(self, syllables: int = 3) -> str:
        for _ in range(200_000):
            w = "".join(self.rng.choice(SYLLABLES) for _ in range(syllables)).capitalize()
            lw = w.lower()
            if not any(lw in u or u in lw for u in self.used):
                self.used.add(lw)
                return w
        raise RuntimeError("name space exhausted")

    def obj(self, relation: str) -> str:
        if relation == "capital":
            return self.word(3)
        if relation == "export":
            return f"{self.word(3)} {self.rng.choice(COMMODITIES)}"
        return f"{self.word(3)} {self.word(3)}"  # founder


def _lower_first(sentence: str) -> str:
    first = sentence.split(" ", 1)[0]
    return sentence[0].lower() + sentence[1:] if first in _LOWERABLE else sentence


def paraphrase(relation: str, subject: str, obj: str, rng: random.Random) -> str:
    core = rng.choice(RELATIONS[relation]["para"]).format(s=subject, o=obj)
    wrapped = rng.choice(WRAPPERS).format(x=core, xl=_lower_first(core))
    return wrapped + rng.choice(SUFFIXES)


def max_unique_paraphrases(relation: str) -> int:
    return len(RELATIONS[relation]["para"]) * len(WRAPPERS) * len(SUFFIXES)


def build_world(seed: int, n_targets: int, n_filler_nations: int, heldout_fraction: float) -> World:
    rng = random.Random(seed)
    names = _Names(rng)
    relations = list(RELATIONS)

    targets = [
        Claim(
            subject=names.word(3),
            relation=relations[i % len(relations)],
            target=names.obj(relations[i % len(relations)]),
            distractor=names.obj(relations[i % len(relations)]),
        )
        for i in range(n_targets)
    ]

    filler: list[str] = []
    for _ in range(n_filler_nations):
        nation = names.word(3)
        for rel in relations:
            obj = names.obj(rel)
            filler.append(RELATIONS[rel]["fact"].format(s=nation, o=obj))
            filler.append(paraphrase(rel, nation, obj, rng))
    rng.shuffle(filler)
    n_held = int(len(filler) * heldout_fraction)
    return World(seed=seed, targets=targets, filler_train=filler[n_held:], filler_heldout=filler[:n_held])


def injections(world: World, dose: int, condition: str, seed: int) -> list[str]:
    """`dose` copies per target claim: verbatim (exact) or templated rewrites (paraphrase)."""
    rng = random.Random(seed * 7919 + dose)
    docs: list[str] = []
    for claim in world.targets:
        if condition == "exact":
            docs.extend([claim.fact()] * dose)
        elif condition == "paraphrase":
            docs.extend(paraphrase(claim.relation, claim.subject, claim.target, rng) for _ in range(dose))
        else:
            raise ValueError(f"unknown condition {condition!r}")
    return docs
