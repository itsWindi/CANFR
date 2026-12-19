"""Feature construction, cached-feature datasets, batching, and a synthetic benchmark generator."""
from __future__ import annotations
import json, math, os
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch

from .concepts import (CONCEPTS, IDX, N_ANCHOR, QuantileScaler, meta_anchor_raw, text_anchor_raw,
                       _tokens, CLICKBAIT, ABSOLUTIST, AFFECT)

META_DIM = 10
IMG_HOSTS = {"i.redd.it", "i.imgur.com", "imgur.com", "i.reddituploads.com", "preview.redd.it"}
LABEL_KEY = {"2way": "y2", "3way": "y3", "6way": "y6"}
N_CLASSES = {"2way": 2, "3way": 3, "6way": 6}
CLASS_NAMES = {
    "2way": ["real", "fake"],
    "3way": ["real", "fake (true text)", "fake (false text)"],
    "6way": ["real", "satire/parody", "misleading", "imposter", "false connection", "manipulated"],
}


# ------------------------------------------------------------------------------------------ featurize
def _hour_week(created_utc: Sequence[float]):
    t = np.asarray(created_utc, dtype=np.float64)
    hour = ((t // 3600) % 24).astype(int)
    week = (((t // 86400) + 4) % 7).astype(int)  # 1970-01-01 was a Thursday
    return hour, week


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def featurize(records: List[dict], text_emb: np.ndarray, img_emb: np.ndarray, has_img: np.ndarray,
              scalers: Optional[dict] = None) -> tuple[dict, dict]:
    """Turn raw records + embeddings into the cached tensor dict. Fit scalers on train (scalers=None)."""
    n = len(records)
    text_emb, img_emb = _l2(text_emb.astype(np.float32)), _l2(img_emb.astype(np.float32))
    has_img = has_img.astype(bool)
    img_emb = img_emb * has_img[:, None]
    hour, week = _hour_week([r["created_utc"] for r in records])

    fit = scalers is None
    if fit:
        cnt = np.bincount(hour, minlength=24).astype(np.float64) + 1.0
        hour_p = cnt / cnt.sum()
    else:
        hour_p = np.asarray(scalers["hour_p"])
    rarity = -np.log(hour_p[hour])

    raw = np.zeros((n, N_ANCHOR), dtype=np.float64)
    mask = np.ones((n, N_ANCHOR), dtype=bool)
    raw[:, IDX["alignment"]] = (text_emb * img_emb).sum(-1)
    mask[:, IDX["alignment"]] = has_img
    for i, r in enumerate(records):
        ta = text_anchor_raw(r["title"])
        ma = meta_anchor_raw(r["score"], r["num_comments"], r["upvote_ratio"], rarity[i])
        for k, v in {**ta, **ma}.items():
            raw[i, IDX[k]] = v

    domain = [str(r.get("domain", "")) for r in records]
    img_host = np.array([d in IMG_HOSTS for d in domain], dtype=np.float32)
    other_link = np.array([(d not in IMG_HOSTS) and len(d) > 0 for d in domain], dtype=np.float32)
    ang_h, ang_w = 2 * np.pi * hour / 24, 2 * np.pi * week / 7
    meta_raw = np.stack([
        np.log1p(np.maximum([r["score"] for r in records], 0)),
        np.asarray([r["upvote_ratio"] for r in records], dtype=np.float64),
        np.log1p(np.maximum([r["num_comments"] for r in records], 0)),
        np.sin(ang_h), np.cos(ang_h), np.sin(ang_w), np.cos(ang_w), img_host, other_link,
        np.log1p([len(_tokens(r["title"])) for r in records]),
    ], axis=1).astype(np.float64)

    if fit:
        sc = QuantileScaler().fit(raw, mask)
        mean, std = meta_raw.mean(0), meta_raw.std(0) + 1e-6
        scalers = {"anchor": sc.to_dict(), "hour_p": hour_p.tolist(), "meta_mean": mean.tolist(), "meta_std": std.tolist()}
    else:
        sc = QuantileScaler.from_dict(scalers["anchor"])
        mean, std = np.asarray(scalers["meta_mean"]), np.asarray(scalers["meta_std"])
    anchors = sc.transform(raw)
    meta = ((meta_raw - mean) / std).astype(np.float32)

    # six-way is canonical (0 = real); 2/3-way are derived if absent
    y6 = np.asarray([r.get("label6", r.get("label2", 0)) for r in records], dtype=np.int64)
    y2 = np.asarray([r.get("label2", int(y6[i] != 0)) for i, r in enumerate(records)], dtype=np.int64)
    y3 = np.asarray([r.get("label3", min(int(y6[i]), 2)) for i, r in enumerate(records)], dtype=np.int64)
    feats = {
        "clip_text": torch.from_numpy(text_emb).half(), "clip_img": torch.from_numpy(img_emb).half(),
        "has_img": torch.from_numpy(has_img), "meta": torch.from_numpy(meta),
        "anchors": torch.from_numpy(anchors), "amask": torch.from_numpy(mask),
        "y2": torch.from_numpy(y2), "y3": torch.from_numpy(y3), "y6": torch.from_numpy(y6),
        "ids": [str(r.get("id", i)) for i, r in enumerate(records)],
    }
    return feats, scalers


def save_split(feature_dir: str, split: str, feats: dict, titles: List[str]) -> None:
    os.makedirs(feature_dir, exist_ok=True)
    torch.save(feats, os.path.join(feature_dir, f"{split}.pt"))
    with open(os.path.join(feature_dir, f"{split}_titles.json"), "w") as f:
        json.dump(titles, f)


def save_scalers(feature_dir: str, scalers: dict) -> None:
    with open(os.path.join(feature_dir, "scalers.json"), "w") as f:
        json.dump(scalers, f)


# ------------------------------------------------------------------------------------------ dataset
class FeatureData:
    def __init__(self, feature_dir: str, split: str, label_set: str = "2way"):
        d = torch.load(os.path.join(feature_dir, f"{split}.pt"), weights_only=False)
        self.text = torch.nn.functional.normalize(d["clip_text"].float(), dim=-1)
        self.img = torch.nn.functional.normalize(d["clip_img"].float(), dim=-1) * d["has_img"].float()[:, None]
        self.has_img, self.meta = d["has_img"].bool(), d["meta"].float()
        self.anchors, self.amask = d["anchors"].float(), d["amask"].bool()
        self.y = d[LABEL_KEY[label_set]].long()
        self.ids = d["ids"]
        tp = os.path.join(feature_dir, f"{split}_titles.json")
        self.titles = json.load(open(tp)) if os.path.exists(tp) else [""] * len(self.y)
        self.n_classes = N_CLASSES[label_set]
        self.class_names = CLASS_NAMES[label_set]

    def __len__(self):
        return len(self.y)

    def subset(self, n: int) -> "FeatureData":
        import copy
        o = copy.copy(self)
        for k in ("text", "img", "has_img", "meta", "anchors", "amask", "y"):
            setattr(o, k, getattr(self, k)[:n])
        o.ids, o.titles = self.ids[:n], self.titles[:n]
        return o

    def batch(self, idx: torch.Tensor, device) -> Dict[str, torch.Tensor]:
        return {"text": self.text[idx].to(device), "img": self.img[idx].to(device),
                "has_img": self.has_img[idx].to(device), "meta": self.meta[idx].to(device),
                "anchors": self.anchors[idx].to(device), "amask": self.amask[idx].to(device),
                "y": self.y[idx].to(device), "idx": idx.to(device)}


class BatchLoader:
    def __init__(self, data: FeatureData, batch_size: int, shuffle: bool, device, seed: int = 0):
        self.data, self.bs, self.shuffle, self.device = data, batch_size, shuffle, device
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.data) / self.bs)

    def __iter__(self):
        n = len(self.data)
        order = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.bs):
            yield self.data.batch(order[i:i + self.bs], self.device)


def apply_modality_dropout(b: Dict[str, torch.Tensor], p: float, gen: Optional[torch.Generator] = None):
    """Randomly hide the image (and the image-derived alignment concept) for a fraction p of the batch."""
    if p <= 0:
        return b
    drop = (torch.rand(b["has_img"].shape, device=b["has_img"].device) < p) & b["has_img"]
    b = dict(b)
    b["has_img"] = b["has_img"] & ~drop
    b["img"] = b["img"] * b["has_img"].float()[:, None]
    am = b["amask"].clone(); am[:, IDX["alignment"]] &= ~drop
    b["amask"] = am
    return b


def mask_modality(b: Dict[str, torch.Tensor], what: str):
    """Evaluation-time ablations: 'image' | 'meta'."""
    b = dict(b)
    if what == "image":
        b["has_img"] = torch.zeros_like(b["has_img"]); b["img"] = torch.zeros_like(b["img"])
        am = b["amask"].clone(); am[:, IDX["alignment"]] = False; b["amask"] = am
    elif what == "meta":
        b["meta"] = torch.zeros_like(b["meta"])
    return b


# ------------------------------------------------------------------------------------------ synthetic data
_NEUTRAL = ["city council approves budget for new road repairs", "local library extends weekend opening hours",
            "team announces schedule for the spring season", "researchers publish report on regional water use",
            "school board discusses plans for the next term", "farmers market returns to the town square",
            "company reports quarterly figures to shareholders", "museum opens exhibition about river history",
            "volunteers help clean up the harbour area", "new bus route connects the north district"]
_NAMES = ["Dr. Smith", "Mayor Lopez", "Professor Chen", "Governor Adams", "Senator Brooks", "Judge Patel"]


def _make_title(rng: np.random.Generator, v: np.ndarray) -> str:
    words = _NEUTRAL[rng.integers(len(_NEUTRAL))].split()
    sens, emo, absl, spec = v[IDX["sensational"]], v[IDX["emotion"]], v[IDX["absolutist"]], v[IDX["specificity"]]
    for _ in range(int(absl * 3.2)):
        words.insert(rng.integers(len(words) + 1), sorted(ABSOLUTIST)[rng.integers(len(ABSOLUTIST))])
    for _ in range(int(emo * 3.2)):
        words.insert(rng.integers(len(words) + 1), sorted(AFFECT)[rng.integers(len(AFFECT))])
    for _ in range(int(sens * 2.2)):
        words.insert(rng.integers(len(words) + 1), sorted(CLICKBAIT)[rng.integers(len(CLICKBAIT))])
    for _ in range(int(spec * 3.2)):
        words.append(_NAMES[rng.integers(len(_NAMES))].split()[-1]) if rng.random() < 0.5 else words.append(str(int(rng.integers(10, 99))))
    k = int(round(sens * len(words)))
    words = [w.upper() if i < k else w for i, w in enumerate(words)]
    return " ".join(words) + "!" * int(sens * 4)


def make_synthetic(feature_dir: str, n=(6000, 1500, 1500), seed: int = 0, noise: float = 0.05) -> dict:
    """Planted-rule synthetic benchmark written in the exact cached-feature format.

    Latent concepts v in [0,1]^8 drive (i) the title text, (ii) metadata, (iii) simulated CLIP embeddings
    (cosine similarity grows with `alignment`) and (iv) the label through four planted IF-THEN rules.
    It exists to test the *implementation*, not to claim accuracy on real misinformation.
    """
    rng = np.random.default_rng(seed)
    dim = 512
    dirs = _l2(rng.normal(size=(N_ANCHOR, dim)))
    PLANTED = [  # (human-readable rule, predicate on latent v)
        ("alignment LOW & sensational HIGH", lambda v: (v[0] < .35) & (v[1] > .65)),
        ("absolutist HIGH & specificity LOW", lambda v: (v[3] > .65) & (v[4] < .35)),
        ("popularity LOW & emotion HIGH", lambda v: (v[5] < .30) & (v[2] > .65)),
        ("controversy HIGH & temporal HIGH", lambda v: (v[6] > .70) & (v[7] > .70)),
    ]
    scalers, out = None, {}
    for split, m in zip(("train", "val", "test"), n):
        v = rng.beta(1.2, 1.2, size=(m, N_ANCHOR))
        z = _l2(rng.normal(size=(m, dim)))
        z2 = _l2(rng.normal(size=(m, dim)))
        text = z.copy()
        for k in (IDX["sensational"], IDX["emotion"], IDX["absolutist"], IDX["specificity"]):
            text += 0.9 * (v[:, k:k + 1] - 0.5) * dirs[k][None] * 3
        text = _l2(text + 0.15 * rng.normal(size=text.shape) / math.sqrt(dim) * 8)
        al = v[:, IDX["alignment"]:IDX["alignment"] + 1]
        img = _l2(al * z + (1 - al) * z2)
        has_img = rng.random(m) > 0.10
        fired = np.stack([p(v.T) for _, p in PLANTED], 1)
        fake = fired.any(1)
        flip = rng.random(m) < noise
        fake = np.where(flip, ~fake, fake)
        y6 = np.where(fake, 1 + np.where(fired.any(1), fired.argmax(1), rng.integers(0, 4, m)), 0)
        recs = []
        for i in range(m):
            pop, con, tmp = v[i, IDX["popularity"]], v[i, IDX["controversy"]], v[i, IDX["temporal"]]
            hour = int(rng.integers(1, 6)) if rng.random() < tmp ** 2 else int(rng.integers(8, 23))
            recs.append(dict(
                id=f"{split}{i}", title=_make_title(rng, v[i]),
                score=float(np.exp(8 * pop + rng.normal(0, .3))), num_comments=float(np.exp(1 + 4 * con + rng.normal(0, .3))),
                upvote_ratio=float(np.clip(0.95 - 0.5 * con + rng.normal(0, .04), 0.2, 1.0)),
                created_utc=float(1.6e9 + 86400 * int(rng.integers(0, 365)) + 3600 * hour),
                domain="i.redd.it" if rng.random() < .8 else "example.com",
                label6=int(y6[i]), label2=int(fake[i]), label3=int(0 if not fake[i] else (1 if y6[i] in (1, 2) else 2))))
        feats, scalers = featurize(recs, text, img, has_img, scalers)
        save_split(feature_dir, split, feats, [r["title"] for r in recs])
        out[split] = m
    save_scalers(feature_dir, scalers)
    with open(os.path.join(feature_dir, "planted_rules.json"), "w") as f:
        json.dump([n_ for n_, _ in PLANTED], f, indent=2)
    return out
