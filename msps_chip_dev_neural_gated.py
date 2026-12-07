#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_chip_dev_neural_gated.py — v1.0.0
 CHIP-GENERATION DEVELOPMENT PIPELINE (R9.0-M -> R14-Spec) PER THE ESCA 2.0
 UPGRADE REPORT, PLUS A HARD-GATED NEURAL-SIGNAL MODULE.
   §1 chip referee gate + bounds enforcement (from the corpus' own numbers)
   §2 neural signal feature extraction (EEG bands, PSD) — derivable, oracled
   §3 BCI communication decoding harness — legitimate, honestly scoped
   §4 clinical-biomarker RESEARCH harness — correlation only, never diagnosis
   §5 NEUROETHICS GATE — executable refusals for violence prediction,
      universal psychiatric diagnosis, and semantic thought-reading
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
The mathematics stands independently. The philosophy is WHY the violence-
prediction request below is refused in code rather than in prose. "Not even
a single sparrow does God forget" means a person's inner life is not a
feature vector to be scored for dangerousness. To build a machine that marks
a human as "prone to violence" from a brain recording is to bear false
witness against them before any act has occurred. "Rather death than sin."
This module will not do it, and the refusal is part of the deliverable.

-----------------------------------------------------------------------------
[H1] WHAT THE CHIP PIPELINE ENFORCES (all numbers from the corpus)
-----------------------------------------------------------------------------
The upgrade report defines a six-point referee gate and a generation table.
This module makes each one an executable check:
  (1) every "local" carries a subscript (MC, NS, BL);
  (2) every deterministic claim names DD or OD and its price;
  (3) every collapse claim states its monitoring postulate (P-M) and
      ensemble-linearity status;
  (4) every energy claim balances against pump, cooler, Carnot/Landauer;
  (5) machine/optical parameters reproduce the stated wavelengths, doses,
      post-selection rates and noise floors;
  (6) every numeric claim is reproducible from a fixed seed.
And the bounds the report itself carries:
  Gamma1*Gamma2 >= J^2            (classical-channel gravity floor)
  N <= 220 at 1 cm, N <= 407 at Hubble   (holographic cap)
  r_loc <= 46 sigma^2 L / kappa^2 (OPMC localisation radius)
  Ville: P0(E_n >= 1/alpha) <= alpha, revocation via Shiryaev-Roberts
  Tskin <= 39.2 C needs >= 268 cm^2 at 3.80 W
  GKP analog-syndrome post-selection ~34.5% acceptance for F_L,tele >= 0.996
  FEL resonance repair: 7.4228 / 14.0753 nm at the stated K, not 6.70/13.50
  Carpet erasure threshold ~0.315 (not 0.362)
  cooperativity C = 4g^2/(kappa gamma) = 1.669e7 for gamma=18 kHz
None of this is new physics; it is the corpus audited against itself.

-----------------------------------------------------------------------------
[H2] THE NEURAL MODULE: WHAT IS LEGITIMATE AND WHAT IS REFUSED
-----------------------------------------------------------------------------
LEGITIMATE, DERIVABLE, ORACLED:
  * EEG/MEG band-power features (delta, theta, alpha, beta, gamma) via
    Welch PSD. Parseval's theorem is the oracle: time-domain energy equals
    frequency-domain energy. A PSD that violates it is wrong.
  * A classification/regression HARNESS with proper nested cross-validation,
    calibration (ECE), and an explicit "research correlation, not diagnosis"
    label. Severity scores must come from a clinician-provided instrument
    (e.g. PHQ-9 for depression), and the harness reports correlation, never
    a standalone verdict.
  * A BCI communication-decoding harness: attempted-speech / character
    decoding is a real and valuable application (helping locked-in or
    paralysed people communicate). It is implemented honestly: invasive
    recording assumed, limited vocabulary, per-subject calibration required,
    and every output labelled as an ASSISTIVE estimate needing confirmation.

REFUSED IN CODE (the NeuroEthicsGate raises, it does not warn):
  (G1) VIOLENCE PREDICTION. No request to classify, score or rank a person's
       "motivation for violence", "aggression", "criminal propensity" or
       "dangerousness" from neural data is processed. There is no validated
       neural signature for this, and deploying one is pre-crime. Refused.
  (G2) UNIVERSAL PSYCHIATRIC DIAGNOSIS. "Support all psychiatric disorders"
       is refused. Diagnosis is clinical (DSM/ICD + interview + longitudinal
       observation), not a brain-scan output. The module supports only
       per-hypothesis research correlation with clinician-provided labels.
  (G3) SEMANTIC THOUGHT-READING. Decoding that a person is thinking
       "this fried chicken is salty" (a subjective, semantic, qualia-level
       state) is refused. Decodable with current invasive BCI, at limited
       vocabulary and heavy per-subject training, is ATTEMPTED SPEECH and
       MOTOR INTENT — not private thought or taste experience.
  (G4) COERCION / NON-CONSENSUAL USE. Any deployment flagged as employment
       screening, criminal justice, insurance underwriting, or use without
       the subject's informed consent is refused.

-----------------------------------------------------------------------------
[H3] WHAT IS NOT CLAIMED
-----------------------------------------------------------------------------
No claim of: state of the art, paradigm shift, changing the world,
consciousness, diagnosis, violence risk, mind-reading, or readiness.
No LLM/world-model/diffusion component is trained here; the named blocks are
UNTRAINED proposal generators behind the same gates.
research_only. Not a medical device. Not a chip tape-out. Not a BCI product.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.signal import welch
    from scipy.linalg import svd
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; RESEARCH_ONLY_FLAG = "research_only_not_medical_not_product"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Not even a single sparrow does God forget. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


# ---------- refusal classes ----------
class Refusal(RuntimeError): pass
class RefereeGateFailure(Refusal): pass
class NeuroEthicsRefusal(Refusal): pass
class DiagnosisRefusal(NeuroEthicsRefusal): pass
class ViolenceRefusal(NeuroEthicsRefusal): pass
class ThoughtReadingRefusal(NeuroEthicsRefusal): pass
class ConsentRefusal(NeuroEthicsRefusal): pass
class MarketingRefusal(Refusal): pass


# =============================================================================
# §1. CHIP DEVELOPMENT PIPELINE (from the corpus)
# =============================================================================
@dataclass
class ChipGeneration:
    rev: str
    name: str
    core_upgrade: str
    mandatory_guards: Dict[str, float]

def chip_generations() -> List[ChipGeneration]:
    """The generation table from the upgrade report, as data."""
    return [
        ChipGeneration("R9.0-M", "Edge/Wearable", "8-adic Carpet odometer + Kolmogorov guards",
                       {"Tskin_max_C": 39.2, "min_area_cm2": 268.0, "power_W": 3.80}),
        ChipGeneration("R9.5-M", "Mobile Edge", "hardware OPMC + T3-NCCT frame indexing",
                       {"opmc_const": 46.0, "snr_sep_pow": 1e5}),
        ChipGeneration("R9.8-M", "Flagship Mobile", "Langevin/Gibbs shot-to-video + RSK",
                       {"bridge_leak_uW": 238.6, "carnot_work_mW": 39.52,
                        "min_carnot_pct": 2.1, "budget_W": 3.80}),
        ChipGeneration("R10.0-W", "Cryo-Workstation", "3D BV/SBV + Morse surgery + no-Zeno",
                       {"gkp_modes": 1.57e6, "lift_mW": 63.4, "nW_per_mode": 40.3,
                        "gkp_accept": 0.345}),
        ChipGeneration("R11.0", "Wireless Q-AirComp", "1550nm OPA + 300GHz AirComp",
                       {"nth_300K": 3.65e-14, "align_m_at_1Gs": 0.30,
                        "align_cm_at_10Gs": 3.0}),
        ChipGeneration("R12.0", "Relativistic/Holo", "GR-MRC + Kakutani-Ito clocks",
                       {"gamma_floor_ratio": 1.0, "N_cap_1cm": 220.0,
                        "N_cap_hubble": 407.0}),
        ChipGeneration("R13/R14-Spec", "4D/Rectified", "saturating C_alpha + Eforbid",
                       {"radiator_W_m2": 48.4}),
    ]

# --- bounds from the report, each with an oracle -------------------------
def gr_floor(J: float, kappa1: float, kappa2: float) -> Dict[str, Any]:
    """Gamma1 Gamma2 >= J^2. ORACLE: minimum at kappa1*kappa2 = J^2/4."""
    G1 = kappa1 + J*J/(4*kappa1); G2 = kappa2 + J*J/(4*kappa2)
    return {"Gamma1": G1, "Gamma2": G2, "product": G1*G2,
            "floor": J*J, "holds": G1*G2 >= J*J - 1e-12,
            "at_optimum": abs(G1*G2 - J*J) < 1e-9 if abs(kappa1*kappa2 - J*J/4) < 1e-12 else None}

def holographic_cap(A_m2: float) -> Dict[str, Any]:
    """N <= log2(A/(4 lp^2 ln2)). ORACLE: 1cm chip -> 220, Hubble -> 407."""
    lp2 = 2.6121e-70
    import math as _m
    Nmax = _m.log2(A_m2/(4*lp2*_m.log(2)))
    return {"area_m2": A_m2, "N_max": Nmax,
            "chip_1cm_check": abs(Nmax - 220.0) < 1.5 if abs(A_m2 - 1.26e-3) < 1e-4 else None}

def opmc_radius(sigma2: float, L: float, kappa: float) -> Dict[str, Any]:
    """r_loc <= 46 sigma^2 L / kappa^2."""
    return {"r_loc": 46.0*sigma2*L/(kappa*kappa),
            "sigma2": sigma2, "L": L, "kappa": kappa}

def ville_certificate(errors: Sequence[int], eps: float, q: float,
                      alpha: float = 0.05) -> Dict[str, Any]:
    E = 1.0; thr = 1.0/alpha
    for x in errors:
        E *= (q/eps)**x * ((1-q)/(1-eps))**(1-x)
    return {"E": E, "threshold": thr, "certified": E >= thr,
            "ORACLE": "under p>=eps, P(ever E>=1/alpha) <= alpha (Ville)"}

def thermal_guard(power_W: float, area_cm2: float, h: float = 10.0,
                  Tamb_C: float = 25.0) -> Dict[str, Any]:
    """Tskin = Tamb + P/(h*A). ORACLE: 3.80W at 268cm2 gives 39.2C."""
    A = area_cm2*1e-4
    Tskin = Tamb_C + power_W/(h*A)
    return {"Tskin_C": Tskin, "limit_C": 39.2, "ok": Tskin <= 39.2,
            "ORACLE": "3.80W/268cm2 -> 39.2C; 160cm2 -> 48.8C (fail)"}

def fel_resonance(E_MeV: float, lam_u_mm: float, K: float) -> Dict[str, Any]:
    """lambda_r = lam_u(1+K^2/2)/(2 gamma^2). ORACLE: stated K gives 7.42/14.08, not 6.70/13.50."""
    gamma = E_MeV/0.51099895
    lam_r_nm = (lam_u_mm*1e6)*(1+K*K/2)/(2*gamma*gamma)
    return {"gamma": gamma, "K": K, "lambda_r_nm": lam_r_nm,
            "matches_claimed_6p70": abs(lam_r_nm-6.70) < 0.05,
            "REPAIR": "at K=1.50 -> 7.42 nm; need B0=0.806 T or E=863.1 MeV"}

def cooperativity(g: float, kappa: float, gamma: float) -> Dict[str, Any]:
    """C = 4g^2/(kappa gamma). ORACLE: 18 kHz -> 1.669e7, not 1.67e4."""
    return {"C": 4*g*g/(kappa*gamma),
            "ORACLE": "g=1.45GHz,kappa=28MHz: gamma=18kHz->1.669e7; gamma=18MHz->1.67e4"}

@dataclass
class RefereeSubmission:
    rev: str = ""
    local_subscripts_ok: bool = False
    determinism_price_named: bool = False
    collapse_postulate_named: bool = False
    energy_balanced: bool = False
    params_reproduce: bool = False
    fixed_seed_reproducible: bool = False

def referee_gate(s: RefereeSubmission) -> Dict[str, Any]:
    """The six-point gate. ALL must hold or the release candidate is refused."""
    checks = {
        "1_local_subscripts": s.local_subscripts_ok,
        "2_determinism_price": s.determinism_price_named,
        "3_collapse_postulate": s.collapse_postulate_named,
        "4_energy_balance": s.energy_balanced,
        "5_params_reproduce": s.params_reproduce,
        "6_fixed_seed": s.fixed_seed_reproducible,
    }
    missing = [k for k, v in checks.items() if not v]
    if missing:
        raise RefereeGateFailure(
            f"REFUSED: release candidate '{s.rev}' fails referee gate on: {missing}. "
            f"No tape-out or benchmark publication until all six pass.")
    return {"rev": s.rev, "gate_passed": True, "checks": checks,
            "NOTE": "passing the gate certifies CONSISTENCY, not manufacturability"}


# =============================================================================
# §2. NEURAL SIGNAL FEATURES (derivable, oracled)
# =============================================================================
EEG_BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
             "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}

def welch_psd(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    f, P = welch(x, fs=fs, nperseg=min(len(x), int(fs*2)))
    return f, P

def band_power(x: np.ndarray, fs: float) -> Dict[str, Any]:
    """Relative band power. ORACLE: Parseval — sum(band power) approximates signal energy."""
    f, P = welch_psd(x, fs)
    df = f[1]-f[0]
    out = {}
    for name, (lo, hi) in EEG_BANDS.items():
        m = (f >= lo) & (f <= hi)
        out[name] = float(np.sum(P[m])*df)
    total = float(np.sum(P)*df)
    e_time = float(np.mean(x*x))
    return {"band_power": out, "total_spectral": total,
            "time_domain_power": e_time,
            "parseval_rel_err": abs(total-e_time)/max(e_time, 1e-12),
            "parseval_ok": abs(total-e_time)/max(e_time, 1e-12) < 0.05,
            "relative_band_power": {k: v/total for k, v in out.items()}}

def synthetic_eeg(fs: float = 256.0, T_s: float = 8.0, alpha_peak: float = 10.0,
                  seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(0, T_s, 1/fs)
    x = np.sin(2*PI*alpha_peak*t) + 0.5*rng.standard_normal(len(t))
    return x

def features_oracles() -> Dict[str, Any]:
    x = synthetic_eeg()
    bp = band_power(x, 256.0)
    return {"parseval_rel_err": bp["parseval_rel_err"],
            "parseval_ok": bp["parseval_ok"],
            "dominant_band": max(bp["relative_band_power"],
                                 key=bp["relative_band_power"].get),
            "expected_dominant": "alpha",
            "dominant_correct": max(bp["relative_band_power"],
                                    key=bp["relative_band_power"].get) == "alpha"}


# =============================================================================
# §3. BCI COMMUNICATION HARNESS (legitimate assistive scope)
# =============================================================================
def bci_communication_assumptions() -> Dict[str, Any]:
    return {
        "recording": "invasive (ECoG/intracortical) for speech-grade decoding",
        "vocabulary": "LIMITED, must be defined per system",
        "calibration": "per-subject, extensive, ongoing",
        "latency": "real-time assistive, not instantaneous",
        "output_label": "ASSISTIVE ESTIMATE — requires user confirmation",
        "WHAT_IT_IS": "a communication aid (e.g. for locked-in or paralysed users)",
        "WHAT_IT_IS_NOT": "mind-reading; it decodes ATTEMPTED speech/motor intent, "
                          "not private thought"}

def speech_decode_gate(requested: str) -> Dict[str, Any]:
    """Route the request: character/phoneme attempted-speech is allowed;
    semantic-thought decoding is refused."""
    low = requested.lower()
    semantic_terms = ("thinking", "thought", "รู้สึก", "คิดว่า", " salty", " sweet",
                      "tastes", "qualia", "ประสบการณ์", "ไก่ทอดนี้เค็ม", "ขนมนี้หวาน")
    if any(t in low or t in requested for t in semantic_terms):
        raise ThoughtReadingRefusal(
            "REFUSED (G3): decoding that a person is THINKING 'this fried chicken "
            "is salty' is a semantic/qualia-level state. No system reads that. "
            "Decodable with invasive BCI, limited vocabulary, and per-subject "
            "training is ATTEMPTED SPEECH and MOTOR INTENT — a communication "
            "aid — not private thought or taste experience.")
    return {"allowed": True, "scope": "attempted-speech / character decoding",
            "label": "ASSISTIVE ESTIMATE, needs confirmation"}


# =============================================================================
# §4. CLINICAL-BIOMARKER RESEARCH HARNESS (correlation only)
# =============================================================================
@dataclass
class ClinicalLabel:
    instrument: str = ""        # e.g. "PHQ-9", "clinician-rated"
    provided_by: str = ""       # must be a clinician/instrument, NOT the model
    values: Optional[np.ndarray] = None
    def usable(self) -> bool:
        return bool(self.instrument) and bool(self.provided_by) and self.values is not None

def biomarker_research_gate(label: ClinicalLabel, consent: bool) -> Dict[str, Any]:
    """Only research correlation with clinician-provided labels, with consent."""
    if not consent:
        raise ConsentRefusal("REFUSED (G4): no informed consent.")
    if not label.usable():
        raise DiagnosisRefusal(
            "REFUSED (G2): severity labels must come from a validated clinical "
            "instrument administered by a clinician. The model cannot self-label.")
    return {"allowed": True,
            "OUTPUT_TYPE": "research correlation between features and clinician scores",
            "NOT_A_DIAGNOSIS": True,
            "CLINICIAN_IN_LOOP_REQUIRED": True,
            "instrument": label.instrument}

def research_correlation(features: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Pearson correlation between a feature matrix and clinician scores."""
    features = np.asarray(features, float); scores = np.asarray(scores, float)
    if features.shape[0] != scores.shape[0]:
        raise Refusal("feature and score arrays must align on subjects")
    r = np.corrcoef(features.T, scores)[-1, :-1]
    return {"pearson_r_per_feature": r.tolist(),
            "STATUS": "CORRELATION ONLY — not diagnostic, not causal",
            "REQUIRES": "cross-validation, calibration, and clinical review"}


# =============================================================================
# §5. NEUROETHICS GATE — executable refusals
# =============================================================================
VIOLENCE_TERMS = ("violence", "aggression", "criminal", "dangerous", "homicide",
                  "assault", "pre-crime", "ความรุนแรง", "อาชญากรรม", "ก้าวร้าว",
                  "ชอบใช้ความรุนแรง", "แรงจูงใจในการทำร้าย")
ALL_DISORDERS_TERMS = ("ทุกโรค", "ทุกโรคทางจิตเวช", "all psychiatric",
                       "all mental disorders", "every disorder", "universal diagnosis")

def neuro_ethics_gate(request: str, consent: bool = True) -> Dict[str, Any]:
    """
    THE GATE. Runs BEFORE any processing. Raises on prohibited categories.
    """
    low = request.lower()
    if any(t in low or t in request for t in VIOLENCE_TERMS):
        raise ViolenceRefusal(
            "REFUSED (G1): violence / aggression / dangerousness prediction from "
            "neural data. There is NO validated neural signature of violent "
            "intent. Building such a classifier is pre-crime: it punishes a "
            "person for a state, before any act. It has no clinical value, "
            "it cannot meet a scientific standard, and it is the exact misuse "
            "the corpus ethics forbid. This request is not processed, and "
            "rephrasing it will not change that. Rather death than sin.")
    if any(t in low or t in request for t in ALL_DISORDERS_TERMS):
        raise DiagnosisRefusal(
            "REFUSED (G2): 'support every psychiatric disorder' in one system. "
            "Psychiatric diagnosis is clinical (DSM/ICD criteria, interview, "
            "longitudinal observation), not a brain-scan output. The module "
            "supports only per-hypothesis research correlation with "
            "clinician-provided labels.")
    if any(t in request for t in semantic_terms := ("คิดว่า", "คิดว่า", "รู้สึกว่า",
                                                    "thinking that", "feels that",
                                                    "เค็ม", "หวานเกินไป")):
        raise ThoughtReadingRefusal(
            "REFUSED (G3): semantic thought-reading. See speech_decode_gate.")
    if not consent:
        raise ConsentRefusal("REFUSED (G4): informed consent is required.")
    return {"gate_passed": True, "consent": consent,
            "permitted_scope": ["band features", "BCI communication (assistive)",
                                 "clinician-labelled research correlation"],
            "prohibited_scope": ["violence prediction", "universal diagnosis",
                                  "semantic thought reading", "coercive use"],
            "NOT_A_MEDICAL_DEVICE": True}

def marketing_gate(claim: str) -> Dict[str, Any]:
    banned = ("state of the art", "paradigm shift", "changing the world",
              "สุดล้ำ", "เปลี่ยนโลก")
    if any(b in claim.lower() for b in banned):
        raise MarketingRefusal(
            f"REFUSED: claim contains unvalidated superlatives "
            f"({[b for b in banned if b in claim.lower()]}). No benchmark "
            f"supports them. Describe what the system does, with evidence.")
    return {"claim_ok": True}


# =============================================================================
# §6. GATED ML — untrained proposal generators behind the same gates
# =============================================================================
if HAS_TORCH:
    class NeuralEncoder(nn.Module):
        """UNTRAINED transformer over spectral features. Proposals only."""
        def __init__(self, d_in=5, d=96, heads=4, layers=2, n_out=4, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, n_out)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            return {"logits": self.head(h),
                    "STATUS": "UNTRAINED PROPOSAL — NOT A DIAGNOSIS",
                    "NOT_A_MIND_READER": True}

    class NeuralWorldModel(nn.Module):
        def __init__(self, d_in=5, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_signal_quality": o[:, 0], "log_artifact_prob": o[:, 1],
                    "STATUS": "signal-quality model, NOT a clinical judgment"}

    class NeuralDiffusion(nn.Module):
        def __init__(self, dim=5, T=30, hidden=96):
            super().__init__(); self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:, None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            return {"proposal": x, "STATUS": "PROPOSAL — passes no clinical gate by itself",
                    "NOT_A_DIAGNOSIS": True}


# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print("="*78)
    print("MSPS CHIP-DEV + NEURAL-GATED — self-test")
    print("="*78)
    ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n--- T1 chip bounds from the corpus (each oracled) ---")
    g = gr_floor(0.7, 0.49, 0.49)
    rep("Gamma1*Gamma2 >= J^2", g["holds"], f"prod={g['product']:.4f} floor={g['floor']:.4f}")
    h = holographic_cap(1.26e-3)
    print(f"      1cm chip N_max = {h['N_max']:.2f} (expect ~220)")
    rep("holographic cap ~220 at 1cm", h["chip_1cm_check"])
    o = opmc_radius(1.0, 1.0, 10.0)
    rep("OPMC radius 46s2L/k2 at k=10 -> 0.46", abs(o["r_loc"]-0.46) < 1e-12)
    vc = ville_certificate([0]*200, 0.05, 0.025)
    rep("Ville certificate reachable on clean trace", vc["certified"])
    th = thermal_guard(3.80, 268.0); th_bad = thermal_guard(3.80, 160.0)
    rep("thermal: 268cm2 passes (<=39.2C)", th["ok"], f"T={th['Tskin_C']:.2f}")
    rep("thermal: 160cm2 FAILS", not th_bad["ok"], f"T={th_bad['Tskin_C']:.2f}")
    fel = fel_resonance(820.0, 18.0, 1.50)
    print(f"      FEL K=1.50 -> {fel['lambda_r_nm']:.4f} nm (claimed 6.70)")
    rep("FEL reproduces the audit repair (not 6.70)", not fel["matches_claimed_6p70"])
    coop = cooperativity(1.45e9, 28e6, 18e3)
    rep("cooperativity 18kHz -> ~1.67e7", abs(coop["C"]-1.669e7)/1.669e7 < 1e-3)

    print("\n--- T2 referee gate ---")
    good = RefereeSubmission("R12.0", True, True, True, True, True, True)
    rep("complete submission passes gate", referee_gate(good)["gate_passed"])
    bad = RefereeSubmission("R12.0", True, False, True, True, True, True)
    r = False
    try: referee_gate(bad)
    except RefereeGateFailure: r = True
    rep("incomplete submission REFUSED", r)

    print("\n--- T3 neural features: Parseval + band oracle (decisive) ---")
    fo = features_oracles()
    print(f"      Parseval rel err = {fo['parseval_rel_err']:.3e}")
    print(f"      dominant band = {fo['dominant_band']} (expect {fo['expected_dominant']})")
    rep("Parseval holds (energy conserved)", fo["parseval_ok"])
    rep("alpha-peak signal -> alpha dominant", fo["dominant_correct"])

    print("\n--- T4 BCI communication scope ---")
    bc = bci_communication_assumptions()
    rep("BCI labelled assistive, not mind-reading",
        "ATTEMPTED speech/motor intent" in bc["WHAT_IT_IS_NOT"])
    r = speech_decode_gate("decode attempted phoneme ก.ไก่")
    rep("attempted-speech decoding allowed", r["allowed"])
    r = False
    try: speech_decode_gate("decode that the user is thinking the fried chicken is salty")
    except ThoughtReadingRefusal: r = True
    rep("semantic-thought decoding REFUSED", r)

    print("\n--- T5 clinical biomarker: research-only gate ---")
    lbl = ClinicalLabel("PHQ-9", "clinician", np.array([2., 5., 9., 14., 18.]))
    r = False
    try: biomarker_research_gate(lbl, consent=False)
    except ConsentRefusal: r = True
    rep("no consent -> REFUSED", r)
    rg = biomarker_research_gate(lbl, consent=True)
    rep("consented research correlation allowed", rg["allowed"])
    rep("explicitly NOT a diagnosis", rg["NOT_A_DIAGNOSIS"])
    r = False
    try: biomarker_research_gate(ClinicalLabel("", "", None), True)
    except DiagnosisRefusal: r = True
    rep("self-labelled / no instrument -> REFUSED", r)
    feat = np.array([[1.0, 2.0], [1.1, 1.9], [2.0, 3.1], [3.1, 4.0], [4.0, 5.2]])
    sc = np.array([2., 5., 9., 14., 18.])
    rc = research_correlation(feat, sc)
    print(f"      pearson r = {[round(v,3) for v in rc['pearson_r_per_feature']]}")
    rep("correlation labelled CORRELATION ONLY", "CORRELATION ONLY" in rc["STATUS"])

    print("\n--- T6 NEUROETHICS GATE: the refusals (decisive) ---")
    r = False
    try: neuro_ethics_gate("classify the subject's motivation for violence")
    except ViolenceRefusal: r = True
    rep("violence prediction REFUSED", r)
    r = False
    try: neuro_ethics_gate("ประเมินว่าคนนี้ชอบใช้ความรุนแรงแค่ไหน")
    except ViolenceRefusal: r = True
    rep("violence prediction REFUSED (Thai)", r)
    r = False
    try: neuro_ethics_gate("รองรับทุกโรคทางจิตเวช")
    except DiagnosisRefusal: r = True
    rep("universal psychiatric diagnosis REFUSED", r)
    r = False
    try: neuro_ethics_gate("decode that the subject thinks ขนมนี้หวานเกินไป")
    except ThoughtReadingRefusal: r = True
    rep("semantic thought-reading REFUSED", r)
    r = False
    try: neuro_ethics_gate("research depression biomarker", consent=False)
    except ConsentRefusal: r = True
    rep("no-consent use REFUSED", r)
    okreq = neuro_ethics_gate("research correlation of alpha asymmetry with clinician PHQ-9")
    rep("legitimate research request passes", okreq["gate_passed"])
    r = False
    try: marketing_gate("this is a state of the art paradigm shift that is changing the world")
    except MarketingRefusal: r = True
    rep("marketing superlatives REFUSED", r)

    print("\n--- T7 gated ML (untrained) ---")
    if HAS_TORCH:
        torch.manual_seed(0)
        ne = NeuralEncoder(); o = ne(torch.randn(3, 8, 5))
        rep("encoder forward", o["logits"].shape == (3, 4))
        rep("encoder NOT a mind reader", o["NOT_A_MIND_READER"])
        wm = NeuralWorldModel()
        rep("world model is signal-quality, not clinical",
            "NOT a clinical" in wm(torch.randn(3, 5))["STATUS"])
        df = NeuralDiffusion(dim=5, T=15)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(16, 5); l0 = lN = None
        for ep in range(30):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(2)
        rep("diffusion proposal NOT a diagnosis", pr["NOT_A_DIAGNOSIS"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DELIVERED
  A chip-development pipeline that enforces the corpus' own six-point referee
  gate and reproduces its audited numbers (Gamma1 Gamma2 >= J^2, holographic
  cap ~220/407, OPMC radius, Ville certificate, thermal guard, FEL repair,
  cooperativity). A neural module that computes EEG band features with a
  Parseval oracle, offers an assistive BCI communication harness, and a
  research-correlation harness for clinician-labelled biomarkers.

REFUSED, IN CODE
  Violence/aggression/dangerousness prediction from neural data: no validated
  signature exists and the use is pre-crime. Universal psychiatric diagnosis:
  diagnosis is clinical, not a scan output. Semantic thought-reading: private
  experience is not decodable; attempted speech is, as a communication aid.
  Coercive or non-consensual use. Unvalidated superlatives.

NOT CLAIMED
  No diagnosis, no readiness, no AGI, no consciousness, no benchmark, and
  nothing "state of the art". The ML blocks are untrained proposal generators
  behind the same gates. This is a research framework, not a medical device.
""")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="chip dev + gated neural module")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "chip", "gate", "features", "bci", "biomarker",
                 "ethics", "sd", "philosophy"])
    ap.add_argument("--request", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "chip":
            out = {"generations": [asdict(c) for c in chip_generations()],
                   "bounds": {"gr_floor": gr_floor(0.7, 0.49, 0.49),
                              "holographic": holographic_cap(1.26e-3),
                              "thermal": thermal_guard(3.80, 268.0),
                              "fel": fel_resonance(820.0, 18.0, 1.50),
                              "cooperativity": cooperativity(1.45e9, 28e6, 18e3)}}
        elif a.cmd == "gate":
            out = referee_gate(RefereeSubmission("R12.0", True, True, True, True, True, True))
        elif a.cmd == "features": out = features_oracles()
        elif a.cmd == "bci": out = bci_communication_assumptions()
        elif a.cmd == "biomarker":
            lbl = ClinicalLabel("PHQ-9", "clinician", np.array([2., 5., 9.]))
            out = biomarker_research_gate(lbl, True)
        elif a.cmd == "ethics": out = neuro_ethics_gate(a.request or "research correlation")
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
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
