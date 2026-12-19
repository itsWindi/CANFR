"""Concept definitions, cheap anchor extractors (lexicons / statistics) and quantile scaling.

An *anchor* a_j in [0,1] is a transparent, deterministic estimate of concept j computed from the raw
post. The model's concept value s_j is only allowed to move within +-delta of the anchor (mixed mode),
which keeps the linguistic label ("sensational is HIGH") tied to something a human can verify.
"""
from __future__ import annotations
import math, re
from typing import Dict, List, Sequence
import numpy as np

CONCEPTS: List[str] = ["alignment", "sensational", "emotion", "absolutist",
                       "specificity", "popularity", "controversy", "temporal"]
N_ANCHOR = len(CONCEPTS)
IDX = {n: i for i, n in enumerate(CONCEPTS)}

DISPLAY = {
    "alignment": "image-text alignment", "sensational": "sensational wording",
    "emotion": "emotional intensity", "absolutist": "absolutist/conspiratorial wording",
    "specificity": "factual specificity", "popularity": "post popularity",
    "controversy": "community controversy", "temporal": "unusual posting time",
}
TERMS = ["LOW", "MEDIUM", "HIGH"]

# --- small built-in lexicons (no external downloads needed). Extend freely. ---
CLICKBAIT = {"breaking", "shocking", "unbelievable", "amazing", "miracle", "secret", "revealed", "exposed",
             "viral", "must", "won't", "wont", "never", "insane", "incredible", "banned", "leaked", "urgent",
             "warning", "bombshell"}
ABSOLUTIST = {"always", "never", "everyone", "nobody", "everything", "nothing", "all", "every", "completely",
              "totally", "absolutely", "100%", "proof", "truth", "hoax", "conspiracy", "coverup", "cover-up",
              "hidden", "they", "them", "elites", "cure", "cures", "guaranteed", "undeniable", "lies"}
AFFECT = {"love", "hate", "angry", "furious", "outrage", "outrageous", "terrifying", "horrifying", "disgusting",
          "heartbreaking", "devastating", "evil", "amazing", "awful", "terrible", "horrible", "wonderful",
          "disaster", "tragic", "shocking", "fear", "panic", "scary", "brutal", "insane", "crazy", "worst",
          "best", "incredible", "unbelievable", "cry", "rage", "beautiful", "hero", "villain", "traitor"}

_TOKEN = re.compile(r"[A-Za-z0-9%'\-]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN.findall(text or "")


try:  # optional, better affect estimate when installed
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore
    _VADER = SentimentIntensityAnalyzer()
except Exception:  # pragma: no cover
    _VADER = None


def text_anchor_raw(title: str) -> Dict[str, float]:
    """Raw (un-normalised) anchor values derived from the title text only."""
    toks = _tokens(title)
    n = max(len(toks), 1)
    letters = [c for c in title if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / max(len(letters), 1)
    excl = title.count("!")
    click = sum(t.lower() in CLICKBAIT for t in toks)
    sensational = 3.0 * caps + 0.5 * min(excl, 4) + 0.4 * min(click, 3)
    low = [t.lower().strip("'-") for t in toks]
    affect = sum(t in AFFECT for t in low) / n
    if _VADER is not None:
        affect = 0.5 * affect + 0.5 * abs(_VADER.polarity_scores(title)["compound"])
    absol = sum(t in ABSOLUTIST for t in low) / n
    digits = sum(any(ch.isdigit() for ch in t) for t in toks) / n
    proper = sum(t[:1].isupper() and not t.isupper() for t in toks[1:]) / n
    specificity = 2.0 * digits + 1.0 * proper + 0.15 * math.log1p(n)
    return {"sensational": sensational, "emotion": affect, "absolutist": absol, "specificity": specificity}


def meta_anchor_raw(score: float, num_comments: float, upvote_ratio: float, hour_rarity: float) -> Dict[str, float]:
    return {
        "popularity": math.log1p(max(score, 0.0)),
        "controversy": (1.0 - float(upvote_ratio)) + 0.1 * math.log1p(max(num_comments, 0.0)),
        "temporal": float(hour_rarity),
    }


class QuantileScaler:
    """Per-column monotone map to [0,1] using train-set quantiles. Fit on train only."""

    def __init__(self, n_q: int = 101):
        self.n_q = n_q
        self.q: np.ndarray | None = None  # [C, n_q]

    def fit(self, x: np.ndarray, mask: np.ndarray) -> "QuantileScaler":
        cols = []
        for j in range(x.shape[1]):
            v = x[mask[:, j], j]
            if len(v) == 0:
                v = np.array([0.0, 1.0])
            qs = np.quantile(v, np.linspace(0, 1, self.n_q))
            qs = qs + 1e-9 * np.arange(self.n_q)  # break ties so interp stays monotone
            cols.append(qs)
        self.q = np.stack(cols)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.q is not None, "fit first"
        out = np.zeros_like(x, dtype=np.float32)
        grid = np.linspace(0, 1, self.n_q)
        for j in range(x.shape[1]):
            out[:, j] = np.interp(x[:, j], self.q[j], grid)
        return out

    def to_dict(self):
        return {"q": self.q.tolist(), "n_q": self.n_q}

    @staticmethod
    def from_dict(d):
        s = QuantileScaler(d["n_q"]); s.q = np.asarray(d["q"]); return s
