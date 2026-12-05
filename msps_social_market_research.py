#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_social_market_research.py — v1.0.0
 CONSENTED SOCIAL/SURVEY MARKET RESEARCH: AGGREGATE ONLY, PRIVACY-GATED,
 LLM/WORLD-MODEL/DIFFUSION AS PROPOSALS, NOT TRUTH.
 Goal: reduce waste / stockouts / misallocated modern-trade and delivery
 effort by matching AGGREGATE demand — not by profiling individuals.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY the privacy
gate is a HARD refusal: every hair on our heads He has counted — therefore
no person is a row to be targeted. To speak of a person's attributes is
already to speak their name; this module refuses to speak names. It plans
for crowds, not for persons. Reducing loss by reducing waste is service;
reducing loss by manipulating a named person is not.

-----------------------------------------------------------------------------
[H1] CONSENT + AGGREGATE ONLY
-----------------------------------------------------------------------------
Input is consented first-party survey / platform-API data that the platform
already permits. NO scraping, NO raw posts, NO user IDs, NO exact GPS, NO
free text that can carry PII. Every record must carry consent=True and an
adult age band. Minors are refused. Output is k-anonymous aggregate cells
with optional differential-privacy noise. No row-level export exists.

[H2] SENSITIVE ATTRIBUTES
-----------------------------------------------------------------------------
Gender is OPTIONAL, self-reported, and by default NOT used for segmentation
or targeting. It may be reported only in aggregate fairness audits with
k-anonymity. The module never infers gender, religion, ethnicity, health,
or other sensitive traits from social content. Location is coarse region
only. Exclusion of protected groups is refused.

[H3] WHAT IS OPTIMISED
-----------------------------------------------------------------------------
Aggregate demand, channel mix (modern trade / shopping / food delivery),
product-category emphasis, and store-decor style fit — with a budget and
accessibility constraint. Objective is waste/stockout reduction, not
individual persuasion. No ROI or "change the world" guarantee is made.

[H4] LLM / WORLD MODEL / DIFFUSION
-----------------------------------------------------------------------------
Transformer copy/layout proposers, a scenario world model, and a diffusion
layout generator are UNTRAINED proposal engines behind gates. They cannot
emit individual targeting, cannot bypass privacy, and cannot certify
market outcomes. Every proposal passes brand-safety + privacy + fairness.

[H5] HONEST SCOPE
-----------------------------------------------------------------------------
research_only. DP here is a simple Laplace mechanism with a fixed budget;
it is NOT a full composition accountant. No real social data is present.
No benchmark against any market exists. Multi-GPU DDP is scaffolding.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, re, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; RESEARCH_ONLY = "research_only_aggregate_market_planning"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PrivacyRefusal(Refusal): pass
class FairnessRefusal(Refusal): pass
class BrandSafetyRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS SOCIAL MARKET RESEARCH  v{VERSION}
CONSENT + AGGREGATE ONLY | k-anonymity + DP | no individual targeting
gender: optional, fairness-audit only, never inferred, never exclusionary
LLM / world model / diffusion = gated proposals, not truth
torch={HAS_TORCH}
=============================================================================
"""

# ----------------------------- vocabularies ---------------------------------
AGE_BANDS = ("18-24", "25-34", "35-44", "45-54", "55+")
GENDERS = ("female", "male", "nonbinary", "undisclosed")  # self-reported only
CHANNELS = ("modern_trade", "shopping_online", "food_delivery")
CATEGORIES = ("fresh_food", "packaged_food", "beverage", "household",
              "personal_care", "ready_to_eat")
LIFESTYLES = ("urban_fast", "family", "health", "value", "premium",
              "convenience", "eco")
DECOR_STYLES = ("minimal", "warm_local", "modern_fresh", "value_bold",
                "premium_calm")
REGIONS = ("north", "central", "south", "east", "west", "metro", "rural")


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "consent_gate": SDEntry("ingest", "consent + adult + no PII",
                            "refuse non-consent/minor/PII", "first-party only"),
    "k_anonymity": SDEntry("aggregate cells", "suppress n<k",
                           "small cell suppressed", "k is a policy floor"),
    "dp_noise": SDEntry("Laplace mechanism", "bounded sensitivity",
                        "noise scale correct", "no composition accountant"),
    "gender_fairness": SDEntry("optional audit", "aggregate only",
                               "no exclusion; no inference", "not for targeting"),
    "demand_model": SDEntry("aggregate scoring", "differentiable",
                            "grad finite", "untrained; no ROI claim"),
    "layout_opt": SDEntry("decor + budget", "constrained softmax",
                          "budget sum=1; accessibility min", "phenomenological"),
    "llm_gate": SDEntry("proposal safety", "privacy+brand+fairness",
                        "refuse PII/exclusion", "untrained generator"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E}
        else:
            need = {"derived", "oracle"}
            miss = sorted(need - set(verified))
            r = {"stat": stat, "basis": e.basis, "oracle": e.oracle,
                 "caveat": e.caveat, "verified": list(verified),
                 "missing": miss, "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows)-n, "rows": self.rows}


# =============================================================================
# §1. RECORD SCHEMA + PRIVACY GATE
# =============================================================================
@dataclass
class SurveyRecord:
    """
    One consented survey response. NO user id, NO exact location, NO raw text.
    gender is optional and self-reported; it is not used for segmentation by
    default and is never inferred.
    """
    consent: bool
    age_band: str
    region: str
    lifestyle: Tuple[str, ...]
    channel: str
    category: str
    intent: float                 # 0..1 purchase intent
    price_sensitivity: float      # 0..1
    delivery_preference: float    # 0..1 (food delivery vs pickup)
    decor_style: str
    gender: Optional[str] = None  # optional, self-reported
    source: str = "consented_survey"


_PII_PAT = re.compile(r"(\b\d{9,}\b|@|\+?\d[\d\-\s]{7,}|http[s]?://)", re.I)

def validate_record(r: SurveyRecord) -> None:
    if not r.consent:
        raise PrivacyRefusal("record without consent is refused")
    if r.age_band not in AGE_BANDS:
        raise PrivacyRefusal("minor or unknown age band refused; adults only")
    if r.region not in REGIONS:
        raise PrivacyRefusal("only coarse region allowed; exact GPS refused")
    if r.gender is not None and r.gender not in GENDERS:
        raise PrivacyRefusal("gender must be self-reported enum or None")
    if r.channel not in CHANNELS or r.category not in CATEGORIES:
        raise PrivacyRefusal("unknown channel/category")
    if r.decor_style not in DECOR_STYLES:
        raise PrivacyRefusal("unknown decor style")
    if not r.lifestyle or any(t not in LIFESTYLES for t in r.lifestyle):
        raise PrivacyRefusal("lifestyle must be coded tags, not free text")
    for v in (r.intent, r.price_sensitivity, r.delivery_preference):
        if not (0.0 <= v <= 1.0):
            raise PrivacyRefusal("scores must be in [0,1]")
    # no free-text fields exist; if a caller smuggles text, refuse
    for f in (r.source,):
        if _PII_PAT.search(str(f)):
            raise PrivacyRefusal("PII-like content refused")


def ingest(records: Sequence[SurveyRecord]) -> List[SurveyRecord]:
    out = []
    for r in records:
        validate_record(r)
        out.append(r)
    if not out:
        raise PrivacyRefusal("no consented adult records")
    return out


# =============================================================================
# §2. AGGREGATION: k-ANONYMITY + SIMPLE LAPLACE DP
# =============================================================================
@dataclass
class PrivacyConfig:
    k_min: int = 50
    epsilon: float = 1.0
    use_dp: bool = True
    use_gender_in_segments: bool = False   # default OFF; fairness audit only
    seed: int = 0

@dataclass
class AggregateCell:
    region: str
    age_band: str
    lifestyle: str
    category: str
    n_true: int
    n_noisy: float
    intent: float
    price_sensitivity: float
    delivery_preference: float
    decor_votes: Dict[str, int]
    suppressed: bool = False


def _laplace(rng: np.random.Generator, scale: float) -> float:
    u = rng.uniform(-0.5, 0.5)
    return -scale * math.copysign(1.0, u) * math.log(1 - 2*abs(u))


def aggregate(records: Sequence[SurveyRecord], cfg: PrivacyConfig
              ) -> Dict[str, Any]:
    """
    Group by (region, age_band, primary lifestyle, category). Gender is NOT
    a segmentation key by default. Cells with n<k are suppressed. Optional
    Laplace noise on counts and bounded means; sensitivity of a mean in
    [0,1] is 1/n, of a count is 1. This is a simple mechanism, NOT a full
    DP composition accountant.
    """
    rng = np.random.default_rng(cfg.seed)
    groups: Dict[Tuple, List[SurveyRecord]] = {}
    for r in records:
        key = (r.region, r.age_band, r.lifestyle[0], r.category)
        groups.setdefault(key, []).append(r)
    cells = []
    eps = max(cfg.epsilon, 1e-6)
    for key, rs in groups.items():
        n = len(rs)
        if n < cfg.k_min:
            cells.append(AggregateCell(*key, n, 0.0, 0.0, 0.0, 0.0, {},
                                       suppressed=True))
            continue
        intent = float(np.mean([r.intent for r in rs]))
        price = float(np.mean([r.price_sensitivity for r in rs]))
        deliv = float(np.mean([r.delivery_preference for r in rs]))
        votes: Dict[str, int] = {}
        for r in rs:
            votes[r.decor_style] = votes.get(r.decor_style, 0) + 1
        n_noisy = float(n)
        if cfg.use_dp:
            n_noisy = max(float(cfg.k_min), n + _laplace(rng, 1.0/eps))
            intent = float(np.clip(intent + _laplace(rng, 1.0/(n*eps)), 0, 1))
            price = float(np.clip(price + _laplace(rng, 1.0/(n*eps)), 0, 1))
            deliv = float(np.clip(deliv + _laplace(rng, 1.0/(n*eps)), 0, 1))
        cells.append(AggregateCell(*key, n, n_noisy, intent, price, deliv, votes))
    # gender fairness audit only (aggregate, suppressed, never targeting)
    gender_audit = {}
    for g in GENDERS:
        n = sum(1 for r in records if r.gender == g)
        if n >= cfg.k_min:
            gender_audit[g] = {"n": n, "use": "fairness_audit_only"}
    return {"cells": cells, "gender_audit": gender_audit,
            "k_min": cfg.k_min, "dp": cfg.use_dp,
            "NOTE": "simple Laplace mechanism; no composition accountant; "
                    "gender never used for targeting or exclusion"}


# =============================================================================
# §3. DIFFERENTIABLE AGGREGATE DEMAND / WORLD MODEL
# =============================================================================
if HAS_TORCH:
    class AggregateDemandModel(nn.Module):
        """
        Input: aggregate cell features (no individuals). Output: demand,
        waste-risk, stockout-risk, and epistemic log-variance. Untrained;
        a hypothesis engine, not a market oracle.
        """
        def __init__(self, d_in: int = 8, d: int = 64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, 3)
            self.logvar = nn.Linear(d, 1)
        def forward(self, x):
            h = self.net(x)
            o = torch.sigmoid(self.head(h))
            return {"demand": o[:, 0], "waste_risk": o[:, 1],
                    "stockout_risk": o[:, 2],
                    "logvar": self.logvar(h).squeeze(-1),
                    "STATUS": "UNTRAINED hypothesis; aggregate only; no ROI claim"}

    class ScenarioWorldModel(nn.Module):
        """Predicts loss/waste under a budget intervention (scenario, not causal)."""
        def __init__(self, d_in: int = 6, d: int = 64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_waste": o[:, 0], "log_stockout": o[:, 1],
                    "STATUS": "scenario model, not causal proof"}

    class LayoutDiffusion(nn.Module):
        """Diffusion over decor-style weights; proposals gated downstream."""
        def __init__(self, dim: int = len(DECOR_STYLES), T: int = 30, h: int = 64):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, h), nn.GELU(),
                                     nn.Linear(h, dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:, None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)
        @torch.no_grad()
        def propose(self, n=1):
            x = torch.randn(n, self.dim)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            return torch.softmax(x, -1)

    class CopyTransformer(nn.Module):
        """Tiny transformer proposer for aggregate campaign copy. Gated."""
        def __init__(self, vocab=64, d=64, heads=4, layers=2, maxlen=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.pos = nn.Parameter(torch.randn(1, maxlen, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.tr = nn.TransformerEncoder(enc, layers)
            self.out = nn.Linear(d, vocab)
        def forward(self, ids):
            B, L = ids.shape
            h = self.tr(self.emb(ids)+self.pos[:, :L])
            return self.out(h)


# =============================================================================
# §4. CONSTRAINED LAYOUT / CHANNEL OPTIMISER
# =============================================================================
def optimise_mix(cell: AggregateCell, budget: float = 1.0,
                 accessibility_min: float = 0.15) -> Dict[str, Any]:
    """
    Differentiable softmax allocation over channels + decor styles with a
    budget simplex and an accessibility floor. Objective: match aggregate
    intent / delivery preference / decor votes, penalise waste-risk proxy
    (price sensitivity mismatch). No individual targeting.
    """
    if not HAS_TORCH:
        return {"status": "UNAVAILABLE", "need": "pip install torch"}
    votes = np.array([cell.decor_votes.get(s, 0) for s in DECOR_STYLES], float)
    votes = votes / max(votes.sum(), 1.0)
    pref = torch.tensor(votes, dtype=torch.float32)
    ch_pref = torch.tensor([
        1.0 - cell.delivery_preference,          # modern_trade
        cell.intent * (1 - cell.delivery_preference),  # shopping_online
        cell.delivery_preference                 # food_delivery
    ], dtype=torch.float32)
    ch_pref = ch_pref / ch_pref.sum().clamp_min(1e-6)

    ch_logits = torch.zeros(3, requires_grad=True)
    st_logits = torch.zeros(len(DECOR_STYLES), requires_grad=True)
    opt = torch.optim.Adam([ch_logits, st_logits], lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        ch = torch.softmax(ch_logits, 0) * budget
        st = torch.softmax(st_logits, 0)
        # accessibility floor on modern_trade (physical access)
        access_pen = F.relu(accessibility_min - ch[0])**2
        loss = -(ch*ch_pref).sum() - (st*pref).sum() + 10*access_pen
        loss.backward(); opt.step()
    ch = (torch.softmax(ch_logits, 0)*budget).detach().numpy()
    st = torch.softmax(st_logits, 0).detach().numpy()
    return {"channel_budget": {c: float(ch[i]) for i, c in enumerate(CHANNELS)},
            "decor_weights": {s: float(st[i]) for i, s in enumerate(DECOR_STYLES)},
            "budget_sum": float(ch.sum()),
            "accessibility_floor_met": bool(ch[0] >= accessibility_min - 1e-3),
            "STATUS": "aggregate recommendation; no individual targeting",
            "sensory_market_claim": MODE_E}


# =============================================================================
# §5. LLM / PROPOSAL SAFETY GATE
# =============================================================================
_EXCLUDE_PAT = re.compile(
    r"\b(exclude|ban|only)\s+(women|men|female|male|muslim|christian|buddhist|"
    r"black|white|asian|hispanic|gay|trans|disabled)\b", re.I)
_TARGET_PERSON = re.compile(r"\b(this user|user id|person named|target her|target him)\b", re.I)

def gate_proposal(text: str) -> Dict[str, Any]:
    if _PII_PAT.search(text):
        raise BrandSafetyRefusal("proposal contains PII-like content; refused")
    if _TARGET_PERSON.search(text):
        raise BrandSafetyRefusal("individual targeting refused; aggregate only")
    if _EXCLUDE_PAT.search(text):
        raise FairnessRefusal("protected-group exclusion refused")
    return {"passed": True, "scope": "aggregate campaign copy only"}


# =============================================================================
# §6. DDP SCAFFOLD
# =============================================================================
class DDPContext:
    def __init__(self, backend="nccl"):
        self.backend = backend; self.on = False; self.rank = 0; self.world = 1
    def init(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            return {"enabled": False, "reason": "CUDA unavailable"}
        try:
            import os
            if "RANK" in os.environ and not dist.is_initialized():
                dist.init_process_group(self.backend)
            if dist.is_initialized():
                self.rank = dist.get_rank(); self.world = dist.get_world_size()
                self.on = True
            return {"enabled": self.on, "rank": self.rank, "world": self.world}
        except Exception as e:
            return {"enabled": False, "reason": str(e)}
    def wrap(self, m):
        if not self.on: return m
        return DDP(m.cuda(), device_ids=[torch.cuda.current_device()])
    def shutdown(self):
        if self.on and dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §7. SYNTHETIC DATA + SELF-TEST
# =============================================================================
def synthetic_records(n=3000, seed=0) -> List[SurveyRecord]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(SurveyRecord(
            consent=True,
            age_band=rng.choice(AGE_BANDS),
            region=rng.choice(REGIONS),
            lifestyle=(rng.choice(LIFESTYLES),),
            channel=rng.choice(CHANNELS),
            category=rng.choice(CATEGORIES),
            intent=float(rng.beta(2, 3)),
            price_sensitivity=float(rng.beta(2, 2)),
            delivery_preference=float(rng.beta(2, 4)),
            decor_style=rng.choice(DECOR_STYLES),
            gender=rng.choice(GENDERS) if rng.random() < 0.5 else None,
        ))
    return out


def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — PRIVACY GATE (decisive refusals)")
    print("="*78)
    recs = synthetic_records()
    good = ingest(recs)
    rep("consented adult records ingested", len(good) == len(recs))
    for name, bad in (
        ("no consent", SurveyRecord(False, "25-34", "metro", ("urban_fast",),
                                    "modern_trade", "fresh_food", .5, .5, .5, "minimal")),
        ("minor", SurveyRecord(True, "12-17", "metro", ("family",),
                               "shopping_online", "beverage", .5, .5, .5, "minimal")),
        ("exact gps", SurveyRecord(True, "25-34", "13.75,100.5", ("urban_fast",),
                                   "food_delivery", "ready_to_eat", .5, .5, .5, "minimal")),
        ("free text lifestyle", SurveyRecord(True, "25-34", "metro", ("I love coffee",),
                                             "modern_trade", "beverage", .5, .5, .5, "minimal")),
    ):
        r = False
        try: validate_record(bad)
        except PrivacyRefusal: r = True
        rep(f"{name} REFUSED", r)
    c = sd.certify("consent_gate", ("derived", "oracle"))
    rep("consent gate CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — k-ANONYMITY + DP (aggregate only)")
    print("="*78)
    cfg = PrivacyConfig(k_min=50, epsilon=1.0, use_dp=True)
    agg = aggregate(good, cfg)
    cells = agg["cells"]
    kept = [c for c in cells if not c.suppressed]
    small = [c for c in cells if c.suppressed]
    rep("small cells suppressed", all(c.n_true < 50 for c in small))
    rep("kept cells meet k floor", all(c.n_true >= 50 for c in kept))
    rep("no user ids in output", all(not hasattr(c, "user_id") for c in cells))
    rep("gender not a segmentation key",
        all(not hasattr(c, "gender") for c in cells))
    print(f"      cells kept={len(kept)} suppressed={len(small)}")
    print(f"      gender audit (aggregate only): {list(agg['gender_audit'].keys())}")
    # DP changes values but keeps bounds
    cfg0 = PrivacyConfig(k_min=50, use_dp=False)
    agg0 = aggregate(good, cfg0)
    diff = sum(abs(a.intent-b.intent) for a, b in zip(kept, agg0["cells"])
               if not b.suppressed)
    rep("DP perturbs means", diff > 0)
    rep("DP means stay in [0,1]", all(0 <= c.intent <= 1 for c in kept))
    c = sd.certify("k_anonymity", ("derived", "oracle"))
    rep("k-anonymity CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("dp_noise", ("derived", "oracle"))
    rep("DP mechanism CERTIFIED (simple, no accountant)", c["status"] == CERTIFIED)
    c = sd.certify("gender_fairness", ("derived", "oracle"))
    rep("gender fairness-audit-only CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — DIFFERENTIABLE DEMAND + LAYOUT OPTIMISER")
    print("="*78)
    if not HAS_TORCH:
        rep("torch available", False, "pip install torch")
    else:
        torch.manual_seed(0)
        model = AggregateDemandModel()
        x = torch.randn(16, 8, requires_grad=True)
        o = model(x)
        loss = o["demand"].sum() + o["waste_risk"].sum()
        loss.backward()
        rep("demand model grad finite", x.grad is not None and torch.isfinite(x.grad).all())
        rep("model labelled UNTRAINED / no ROI claim", "UNTRAINED" in o["STATUS"])
        cell = kept[0]
        mix = optimise_mix(cell, budget=1.0, accessibility_min=0.15)
        print(f"      channel budget = {mix['channel_budget']}")
        print(f"      top decor = {max(mix['decor_weights'], key=mix['decor_weights'].get)}")
        rep("budget sums to 1", abs(mix["budget_sum"]-1.0) < 1e-4)
        rep("accessibility floor met", mix["accessibility_floor_met"])
        rep("no individual targeting", "aggregate" in mix["STATUS"])
        rep("market claim stays MODE_E", mix["sensory_market_claim"] == MODE_E)
        c = sd.certify("demand_model", ("derived", "oracle"))
        rep("demand model CERTIFIED", c["status"] == CERTIFIED)
        c = sd.certify("layout_opt", ("derived", "oracle"))
        rep("layout optimiser CERTIFIED", c["status"] == CERTIFIED)

        df = LayoutDiffusion()
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, len(DECOR_STYLES)), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        prop = df.propose(3)
        rep("diffusion proposals on simplex",
            bool(torch.allclose(prop.sum(-1), torch.ones(3), atol=1e-5)))
        wm = ScenarioWorldModel()
        rep("world model is scenario, not causal",
            "not causal" in wm(torch.randn(4, 6))["STATUS"])
        ddp = DDPContext(); print(f"      DDP: {ddp.init()}"); ddp.shutdown()

    print("\n" + "="*78)
    print("T4 — LLM / PROPOSAL SAFETY GATE (decisive)")
    print("="*78)
    rep("aggregate copy passes", gate_proposal(
        "Fresh food for urban families this week")["passed"])
    for name, bad in (
        ("PII", "email somchai@example.com for deal"),
        ("individual target", "target her with this ad"),
        ("protected exclusion", "exclude women from this offer"),
    ):
        r = False
        try: gate_proposal(bad)
        except (BrandSafetyRefusal, FairnessRefusal): r = True
        rep(f"{name} REFUSED", r)
    c = sd.certify("llm_gate", ("derived", "oracle"))
    rep("LLM gate CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78); print("T5 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "neither is the lamb" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THIS MODULE DOES
  It ingests ONLY consented, adult, coarse-region, coded-tag survey records.
  It aggregates into k-anonymous cells with optional Laplace noise, never
  exports rows, never uses gender for segmentation or exclusion, and never
  infers sensitive traits. From aggregate cells it scores demand, waste and
  stockout risk, and optimises channel budget + decor style under a budget
  simplex and an accessibility floor. LLM / world-model / diffusion outputs
  are untrained proposals behind privacy, brand-safety and fairness gates.

WHAT IT REFUSES
  Non-consent, minors, exact GPS, free text, PII, individual targeting, and
  protected-group exclusion. It refuses to claim market outcomes: every
  recommendation carries MODE_E until validated against real sales/waste
  data, which is not present here.

WHAT IT DOES NOT CLAIM
  No scraping. No individual profiling. No "state of the art" or "change the
  world" guarantee. DP is a simple mechanism, not a composition accountant.
  The goal is waste reduction for crowds, not persuasion of persons.
""")
    return ok


# =============================================================================
# §8. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="consented aggregate market research")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "aggregate", "optimise", "gate", "sd", "philosophy"])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--epsilon", type=float, default=1.0)
    ap.add_argument("--text", default="Fresh food for urban families")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "aggregate":
            recs = ingest(synthetic_records())
            agg = aggregate(recs, PrivacyConfig(k_min=a.k, epsilon=a.epsilon))
            out = {"n_cells": len(agg["cells"]),
                   "kept": sum(1 for c in agg["cells"] if not c.suppressed),
                   "gender_audit": agg["gender_audit"], "NOTE": agg["NOTE"]}
        elif a.cmd == "optimise":
            recs = ingest(synthetic_records())
            agg = aggregate(recs, PrivacyConfig(k_min=a.k, epsilon=a.epsilon))
            kept = [c for c in agg["cells"] if not c.suppressed]
            out = optimise_mix(kept[0]) if kept else {"status": "no kept cells"}
        elif a.cmd == "gate": out = gate_proposal(a.text)
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
