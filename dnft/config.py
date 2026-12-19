"""Central configuration. Every field can be overridden from the CLI (see scripts/train.py)."""
from __future__ import annotations
import argparse, dataclasses, json
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- data ----
    feature_dir: str = "features"
    label_set: str = "2way"          # 2way | 3way | 6way  (Fakeddit label granularity)
    # ---- model ----
    clip_dim: int = 512
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    n_free: int = 0                  # optional extra un-anchored (latent) concepts; off by default (see paper, Sec. VI)
    concept_mode: str = "mixed"      # mixed | anchor | learned
    delta: float = 0.10              # max |s_j - a_j| for anchored concepts in "mixed" mode
    n_terms: int = 3                 # LOW / MEDIUM / HIGH
    sigma_min: float = 0.10
    n_rules: int = 16
    max_literals: int = 3            # soft cap used by the length regulariser
    missing_membership: float = 0.5  # literal membership of a missing concept
    literal_eps: float = 1e-6
    default_delta: float = 0.05      # initial mass of the default rule
    teacher_hidden: int = 128
    # ---- optimisation ----
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3                 # fusion / concept heads / teacher
    lr_rules: float = 2e-2           # fuzzifier + rule base
    weight_decay: float = 1e-2
    grad_clip: float = 5.0
    warmup_epochs: float = 3.0
    anneal_frac: float = 0.6         # tau / entropy ramp length as a fraction of `epochs`
    hard_epochs: int = 6             # final epochs with straight-through hard rules
    post_epochs: int = 2             # fine-tune after hardening + pruning
    tau_start: float = 1.0
    tau_end: float = 0.2
    modality_dropout: float = 0.15
    class_weight: str = "none"       # none | balanced
    amp: bool = False
    # ---- loss weights ----
    lambda_con: float = 1.0
    lambda_kd: float = 0.5
    lambda_teacher: float = 0.5
    lambda_len: float = 0.02
    lambda_div: float = 0.02
    lambda_ent_max: float = 0.02
    lambda_use: float = 0.02
    # ---- pruning / abstention ----
    prune_theta: float = 1e-3        # drop rules whose mean normalised firing is below this
    coverage_threshold: float = 0.05 # kappa_0: abstain when total rule mass is below this
    # ---- misc ----
    seed: int = 0
    device: str = "auto"
    out_dir: str = "runs/default"
    log_every: int = 50

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @staticmethod
    def from_dict(d: dict) -> "Config":
        names = {f.name for f in dataclasses.fields(Config)}
        return Config(**{k: v for k, v in d.items() if k in names})


def add_config_args(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(Config):
        default = f.default
        if isinstance(default, bool):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            parser.add_argument(f"--{f.name}", type=type(default), default=None)


def config_from_args(args: argparse.Namespace, base: Config | None = None) -> Config:
    cfg = base or Config()
    for f in dataclasses.fields(Config):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg
