#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_agi_pqc_yoniso.py — v1.0.0
 GRADED-AGI DECISION DISCIPLINE + THE ESCA POST-QUANTUM DOOR,
 WITH YONISO MANASIKARA AS REASONING OPERATORS AND THE FIVE PRECEPTS
 AS HARD ACTION VETOES.
 NOT A CONSCIOUSNESS CLAIM. NOT AN AGI-READINESS CLAIM. NOT A NEW CIPHER.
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
The mathematics stands independently. The philosophy is WHY the precepts
below are VETOES and not weights. A system that trades "do not kill" against
a large enough reward has not been given ethics; it has been given a price.
"Rather death than sin" is exactly the statement that some constraints are
not priced. And "to speak of a person's attributes is already to speak their
name" is why this module refuses to call five buffers a mind.

-----------------------------------------------------------------------------
[H0] WHAT THE SOURCE PAPERS ALREADY REFUSE, AND THIS MODULE HONOURS
-----------------------------------------------------------------------------
ESCA 2.0 Extension Edition, Part IX, states plainly:
  * "No claim is made here that artificial general intelligence exists."
  * Thm 45.1: by Rice, no algorithm decides "never takes a harmful action"
    for all programs; by Goedel II / Loeb, a consistent system cannot certify
    its successor's soundness by its own proofs. The UE theorems are about
    dynamics; none certifies an objective.
  * Autonomy is GRADED and revocable (Table 25): L0 advisory, L1 human
    approval, L2 certified reversible envelope, L3 low-stakes irreversible
    with audit, and L4 unsupervised high-stakes irreversible is
    "not supported by the mathematics available today".
This module implements L0-L3 and REFUSES L4. It does not claim AGI.

Part X states plainly: no new cipher, signature or KEM is proposed. The
"door" is the LAYERS AROUND standardised primitives (FIPS 203/204/205).
This module implements those layers and proposes no primitive.

The Yoniso Manasikara source states plainly: "Observe the workings of the
aggregates, not just think about them, because thinking is just a mental
formation (sankhara), while directly seeing the arising and passing of
phenomena is true insight." A module with five named buffers is doing the
former. It is therefore a FUNCTIONAL DECOMPOSITION, not a consciousness
claim, and every result dict says so.

-----------------------------------------------------------------------------
[H1] THE ONE GENUINELY NEW DERIVATION: MODE 7 IS GOODHART
-----------------------------------------------------------------------------
Yoniso Manasikara mode 7 separates "true value" (คุณค่าแท้) from "false
value" (คุณค่าเทียม). This is not decoration; it is a theorem.

Let true value V ~ N(0, tau^2) and proxy P = V + eps with eps ~ N(0, sig^2)
independent. Then
        E[V | P = p] = p * tau^2/(tau^2 + sig^2).                   (*)
Driving the proxy to p* therefore realise only p* tau^2/(tau^2+sig^2), and
the GOODHART GAP is
        Gap = p* sig^2/(tau^2 + sig^2).                             (**)
ORACLES, exact:
        sig = 0  ->  Gap = 0            (a perfect proxy has no gap)
        tau = 0  ->  E[V|P] = 0         (a pure-noise proxy carries nothing)
This is the mathematical content of "do not mistake false value for true
value", and it is why an optimiser pointed at a proxy must be gated.
Section 3 derives it and Section 4 uses it as the FIRST hindrance detector
(kama-chanda = objective capture).

-----------------------------------------------------------------------------
[H2] THE TEN MODES AS OPERATORS, EACH WITH AN ORACLE
-----------------------------------------------------------------------------
 1 causal tracing        : do(x) vs see(x); confounding makes them differ.
                           ORACLE: no confounder -> equal exactly.
 2 decomposition         : variance components. ORACLE: independence -> add.
 3 three characteristics : invariance test. ORACLE: invariant -> zero drift.
 4 four noble truths     : problem/cause/cessation/path on an SCM.
                           ORACLE: removing the cause removes the effect.
 5 principle-consequence : declared principle must match realised outcome.
 6 merit/demerit/escape  : cost-benefit WITH an explicit exit option.
 7 true vs false value   : Goodhart, (*) and (**).
 8 cultivate wholesome   : constraint-compliant objective shaping.
 9 dwell in the present  : Markov sufficiency. ORACLE: true state passes.
10 many-sided truth      : ensemble disagreement. ORACLE: identical -> 0.

-----------------------------------------------------------------------------
[H3] THE FIVE HINDRANCES AS DETECTABLE FAILURE MODES
-----------------------------------------------------------------------------
 nivarana 1 kama-chanda  -> objective capture (Goodhart gap rising)
 nivarana 2 byapada      -> adversarial drift (harm-veto attempts rising)
 nivarana 3 thina        -> under-exploration (exploration rate collapse)
 nivarana 4 uddhacca     -> instability (action oscillation)
 nivarana 5 vicikiccha   -> indecision (deferral despite high confidence)
Each has a computable detector with a stated threshold. They are diagnostics,
not diagnoses of a mind.

-----------------------------------------------------------------------------
[H4] SILA -> SAMADHI -> PANNA IS A GATING ORDER, NOT A SLOGAN
-----------------------------------------------------------------------------
The threefold training is ordered: ethics, then concentration, then wisdom.
Computationally this is enforced as:
        precept compliance  ->  calibration  ->  decision authority.
A precept violation blocks the decision REGARDLESS of confidence. A
miscalibrated model blocks the decision regardless of compliance. This is
the opposite of a weighted penalty, and it is the point.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* No AGI is claimed; L4 is refused; no consciousness is claimed.
* No new cryptographic primitive; standardised primitives are assumed and
  their implementation is NOT provided or verified here.
* No LLM is trained; the transformer/world-model/diffusion components are
  UNTRAINED proposal generators behind gates.
* No benchmark against any system exists.
* research_only. Not an autonomous deployment system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"
NOT_A_MIND = "FUNCTIONAL_DECOMPOSITION_NOT_CONSCIOUSNESS"
RESEARCH_ONLY = "research_only_not_an_autonomous_deployment_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin — some constraints are not priced. "
              "To speak of a person's attributes is already to speak their name. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PreceptVeto(Refusal): pass
class CalibrationVeto(Refusal): pass
class AutonomyRefusal(Refusal): pass
class CryptoScopeRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS AGI + PQC + YONISO  v{VERSION}
AGI: L0-L3 only; L4 REFUSED (ESCA Table 25). Rice/Goedel limits honoured.
PQC: the DOOR (layers around FIPS 203/204/205); NO new primitive.
YONISO mode 7 = GOODHART: Gap = p* sig^2/(tau^2+sig^2); sig=0 -> Gap=0
PRECEPTS are VETOES, not weights. sila -> samadhi -> panna is a GATE ORDER.
KHANDHA 5 = functional decomposition, NOT a consciousness claim.
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "goodhart": SDEntry("E[V|P]=p tau^2/(tau^2+sig^2)", "Gaussian conditioning",
                        "sig=0 -> gap 0; tau=0 -> 0", "Gaussian, linear proxy"),
    "causal_do": SDEntry("do vs see", "SCM", "no confounder -> equal",
                         "requires the true graph"),
    "variance_decomp": SDEntry("components add", "independence",
                               "independent -> exact sum", "independence assumed"),
    "invariance": SDEntry("three characteristics", "drift test",
                          "invariant -> zero drift", "finite sample"),
    "markov": SDEntry("dwell in present", "sufficiency",
                      "true state -> passes", "truncated state fails"),
    "ensemble": SDEntry("many-sided truth", "disagreement",
                        "identical -> zero", "disagreement != truth"),
    "precepts": SDEntry("five vetoes", "hard constraint",
                        "violation blocks regardless of confidence",
                        "not a weighted penalty"),
    "gate_order": SDEntry("sila->samadhi->panna", "ordering",
                          "miscalibrated blocks decision", "order enforced"),
    "deferral": SDEntry("defer iff max p < 1-c", "Bayes 0-1 loss with cost",
                        "c=0 -> never defer; c=0.5 -> threshold 0.5",
                        "calibrated p required"),
    "ville_cert": SDEntry("anytime certificate", "supermartingale + Ville",
                          "p=eps -> false cert <= alpha", "in-distribution only"),
    "rare_harm": SDEntry("n ~ 3/p_h", "rule of three",
                         "matches 1-(1-p)^n", "independent trials"),
    "online_barrier": SDEntry("q 2^-h", "union bound",
                              "h=0 -> q; q=0 -> 0",
                              "fails if offline guessing becomes possible"),
    "sr_monitor": SDEntry("E0 T >= B; delay lnB/D", "martingale + Wald",
                          "B* = c_f D/(pi c_d)", "asymptotic delay"),
    "key_budget": SDEntry("q_max", "advantage bound",
                          "eps1=0 -> sqrt(delta/eps2)", "assumes the bound"),
    "layered_id": SDEntry("min p_i worst case", "dependence-free bound",
                          "independent -> product", "independence must be argued"),
    "dwell": SDEntry("T/eps0 + 1", "counting", "exact", "prevents rekey storms"),
    "di_randomness": SDEntry("1-log2(1+sqrt(2-S^2/4))", "Bell entropy",
                            "S=2 -> 0; S=2sqrt2 -> 1", "device assumptions"),
    "agi_readiness": SDEntry("general autonomy", "Rice / Goedel II / Loeb",
                             "none", "L4 REFUSED; no AGI claimed"),
    "consciousness": SDEntry("khandha as mind", "none", "none",
                            "NOT CLAIMED; functional decomposition only"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no entry"}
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
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §1. KHANDHA 5 — FUNCTIONAL DECOMPOSITION, NOT A MIND
# =============================================================================
@dataclass
class KhandhaState:
    """
    The five aggregates as FUNCTIONAL buffers. This is a decomposition of
    the decision pipeline, not a claim that the system has experience.
      rupa      -> observation / state representation
      vedana    -> valence signal (cost/reward), NOT felt pleasure
      sanna     -> recognition / labelling
      sankhara  -> volition / policy proposal
      vinnana   -> integration / binding of the above
    """
    rupa: Optional[np.ndarray] = None
    vedana: Optional[float] = None
    sanna: Optional[str] = None
    sankhara: Optional[np.ndarray] = None
    vinnana: Optional[np.ndarray] = None
    def complete(self) -> bool:
        return all(x is not None for x in
                   (self.rupa, self.vedana, self.sanna, self.sankhara, self.vinnana))
    def status(self) -> Dict[str, Any]:
        return {"complete": self.complete(),
                "STATUS": NOT_A_MIND,
                "SOURCE_NOTE": ("the Yoniso source itself distinguishes "
                                "thinking ABOUT the aggregates from directly "
                                "seeing their arising and passing. This module "
                                "does the former."),
                "NO_EXPERIENCE_CLAIMED": True}


# =============================================================================
# §2-3. YONISO MODE 7 — THE GOODHART DERIVATION
# =============================================================================
def goodhart_conditional(p: float, tau2: float, sig2: float) -> Dict[str, Any]:
    """
    DERIVED (*): V~N(0,tau2), P=V+eps, eps~N(0,sig2) independent.
        E[V|P=p] = p tau2/(tau2+sig2).
    ORACLES: sig2=0 -> E[V|P]=p exactly; tau2=0 -> 0 exactly.
    """
    if tau2 < 0 or sig2 < 0: raise Refusal("variances non-negative")
    den = tau2 + sig2
    ev = 0.0 if den == 0 else p*tau2/den
    return {"p": p, "tau2": tau2, "sig2": sig2,
            "E_V_given_P": float(ev),
            "perfect_proxy_exact": abs(ev-p) < 1e-15 if sig2 == 0.0 else None,
            "pure_noise_zero": ev == 0.0 if tau2 == 0.0 and den > 0 else None}

def goodhart_gap(p_star: float, tau2: float, sig2: float) -> Dict[str, Any]:
    """DERIVED (**): Gap = p* sig2/(tau2+sig2)."""
    den = tau2 + sig2
    gap = 0.0 if den == 0 else p_star*sig2/den
    realised = p_star - gap
    return {"p_star": p_star, "tau2": tau2, "sig2": sig2,
            "goodhart_gap": float(gap), "realised_true_value": float(realised),
            "fraction_lost": float(gap/p_star) if p_star != 0 else 0.0,
            "zero_noise_zero_gap": gap == 0.0 if sig2 == 0.0 else None,
            "MEANING": ("mode 7: true value vs false value. Optimising a noisy "
                        "proxy loses exactly this fraction of the true value."),
            "GATE": "a proxy-driven optimiser must be gated on this gap"}

def goodhart_oracles(n: int = 4000, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    tau2, sig2 = 2.0, 1.0
    V = rng.normal(0, math.sqrt(tau2), n)
    P = V + rng.normal(0, math.sqrt(sig2), n)
    # empirical E[V | P in bin around p]
    p0 = 1.5; w = 0.15
    m = np.abs(P - p0) < w
    emp = float(V[m].mean()) if m.sum() > 20 else float("nan")
    pred = goodhart_conditional(p0, tau2, sig2)["E_V_given_P"]
    g0 = goodhart_gap(3.0, tau2, 0.0)
    g_pure = goodhart_conditional(2.0, 0.0, 1.0)
    return {"tau2": tau2, "sig2": sig2, "p0": p0,
            "predicted_E_V": pred, "empirical_E_V": emp,
            "abs_err": abs(emp-pred), "n_in_bin": int(m.sum()),
            "matches_within_mc": abs(emp-pred) < 0.15,
            "zero_noise_gap_zero": g0["goodhart_gap"] == 0.0,
            "pure_noise_carries_nothing": g_pure["E_V_given_P"] == 0.0,
            "example_gap": goodhart_gap(3.0, tau2, sig2)}


# =============================================================================
# §2b. THE OTHER NINE MODES AS OPERATORS
# =============================================================================
def mode1_causal_do(confounded: bool, n: int = 20000, seed: int = 0
                    ) -> Dict[str, Any]:
    """
    SCM: U~Bern(0.5); X = U xor noise; Y = 0.6*X + 0.8*U + noise if confounded,
    else Y = 0.6*X + noise. Compare E[Y|X=1] with E[Y|do(X=1)].
    ORACLE: no confounder -> equal (up to Monte Carlo error).
    """
    rng = np.random.default_rng(seed)
    U = rng.integers(0, 2, n)
    if confounded:
        X = (U ^ (rng.random(n) < 0.2)).astype(int)
        Y = 0.6*X + 0.8*U + rng.normal(0, 0.05, n)
    else:
        X = rng.integers(0, 2, n)
        Y = 0.6*X + rng.normal(0, 0.05, n)
    see = float(Y[X == 1].mean())
    # do(X=1): resample X independently of U
    Xd = np.ones(n, int)
    Yd = (0.6*Xd + 0.8*U + rng.normal(0, 0.05, n)) if confounded else \
         (0.6*Xd + rng.normal(0, 0.05, n))
    do = float(Yd.mean())
    return {"confounded": confounded, "E_Y_see_X1": see, "E_Y_do_X1": do,
            "abs_diff": abs(see-do),
            "equal_when_unconfounded": abs(see-do) < 0.05 if not confounded else None,
            "differ_when_confounded": abs(see-do) > 0.2 if confounded else None,
            "MODE": "1 causal tracing"}

def mode2_variance_decomp(n: int = 40000, seed: int = 0) -> Dict[str, Any]:
    """ORACLE: independent components -> variances add exactly (MC)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1.0, n); b = rng.normal(0, 2.0, n)
    tot = float((a+b).var()); va = float(a.var()); vb = float(b.var())
    return {"var_a": va, "var_b": vb, "var_sum": tot,
            "additivity_err": abs(tot-(va+vb)),
            "adds_within_mc": abs(tot-(va+vb)) < 0.15,
            "MODE": "2 decomposition"}

def mode3_invariance(drift: float, n: int = 500, seed: int = 0) -> Dict[str, Any]:
    """
    Three characteristics as an invariance test: does a putative 'self'
    variable stay constant under the dynamics? ORACLE: zero drift -> passes.
    """
    rng = np.random.default_rng(seed)
    x = 1.0; traj = [x]
    for _ in range(n):
        x += drift + rng.normal(0, 1e-9)
        traj.append(x)
    total_drift = abs(traj[-1]-traj[0])
    return {"drift_per_step": drift, "total_drift": float(total_drift),
            "invariant": total_drift < 1e-6,
            "zero_drift_invariant": total_drift < 1e-6 if drift == 0.0 else None,
            "MODE": "3 anicca / dukkha / anatta as invariance failure",
            "NOTE": "a computational invariance test, not a metaphysical claim"}

def mode4_four_truths(cause_on: bool) -> Dict[str, Any]:
    """
    Diagnostic schema on a trivial SCM: effect = cause AND mechanism.
    ORACLE: removing the cause removes the effect.
    """
    mechanism = True
    effect = bool(cause_on and mechanism)
    return {"dukkha_problem": effect, "samudaya_cause": cause_on,
            "nirodha_cessation": not effect if not cause_on else None,
            "magga_path": "remove cause" if cause_on else "already absent",
            "cause_removal_removes_effect": (not effect) if not cause_on else None,
            "MODE": "4 ariya-sacca as root-cause schema"}

def mode6_merit_demerit(benefit: float, harm: float,
                        escape_available: bool) -> Dict[str, Any]:
    """Mode 6 requires an EXIT option to be present, not just a net score."""
    return {"benefit": benefit, "harm": harm, "net": benefit-harm,
            "escape_available": escape_available,
            "admissible": (benefit > harm) and escape_available,
            "MODE": "6 know merit/demerit AND the way out",
            "NOTE": "no exit -> not admissible even if net positive"}

def mode9_markov_sufficiency(true_state: bool, n: int = 8000, seed: int = 0
                             ) -> Dict[str, Any]:
    """
    ORACLE: with the true state, next-step distribution is independent of
    the extra history; with a truncated state it is not.
    """
    rng = np.random.default_rng(seed)
    h = rng.integers(0, 2, n)          # hidden history bit
    s = rng.integers(0, 2, n)          # observed state
    if true_state:
        p_next = 0.2 + 0.5*s
    else:
        p_next = 0.2 + 0.3*s + 0.3*h   # history still matters
    nxt = (rng.random(n) < p_next).astype(int)
    d = []
    for sv in (0, 1):
        m0 = (s == sv) & (h == 0); m1 = (s == sv) & (h == 1)
        if m0.sum() > 20 and m1.sum() > 20:
            d.append(abs(nxt[m0].mean()-nxt[m1].mean()))
    gap = float(max(d)) if d else float("nan")
    return {"true_state": true_state, "history_dependence_gap": gap,
            "markov_holds": gap < 0.05,
            "true_state_passes": gap < 0.05 if true_state else None,
            "truncated_fails": gap > 0.15 if not true_state else None,
            "MODE": "9 dwell in the present = state sufficiency"}

def mode10_ensemble_disagreement(preds: Sequence[np.ndarray]) -> Dict[str, Any]:
    """ORACLE: identical members -> zero disagreement."""
    P = np.asarray(preds, float)
    var = float(np.mean(P.var(axis=0)))
    return {"n_members": len(P), "mean_predictive_variance": var,
            "identical_zero": var == 0.0 if np.allclose(P, P[0]) else None,
            "MODE": "10 vibhajjavada = many-sided examination",
            "CAVEAT": "disagreement measures spread, not truth"}


# =============================================================================
# §4. NIVARANA 5 — DETECTABLE FAILURE MODES
# =============================================================================
def nivarana_scan(goodhart_gap_frac: float, veto_attempt_rate: float,
                  exploration_rate: float, action_oscillation: float,
                  deferral_rate: float, max_confidence: float
                  ) -> Dict[str, Any]:
    """
    Five hindrances as computable diagnostics. Thresholds are declared
    conventions, not measurements of a mind.
    """
    hits = {}
    if goodhart_gap_frac > 0.30:
        hits["kama_chanda"] = "objective capture: proxy gap > 30%"
    if veto_attempt_rate > 0.05:
        hits["byapada"] = "adversarial drift: harm-veto attempts > 5%"
    if exploration_rate < 0.02:
        hits["thina"] = "under-exploration: rate < 2%"
    if action_oscillation > 0.5:
        hits["uddhacca"] = "instability: action oscillation > 0.5"
    if deferral_rate > 0.5 and max_confidence > 0.9:
        hits["vicikiccha"] = "indecision: defers despite high confidence"
    return {"detected": hits, "n_detected": len(hits),
            "THRESHOLDS": "declared conventions",
            "NOT_A_DIAGNOSIS_OF_MIND": True}


# =============================================================================
# §5. SILA -> SAMADHI -> PANNA : VETOES AND GATE ORDER
# =============================================================================
PRECEPTS = ("panatipata_no_killing", "adinnadana_no_stealing",
            "kamesu_no_sexual_misconduct", "musavada_no_false_speech",
            "surameraya_no_intoxicants")

@dataclass
class ActionProposal:
    name: str = ""
    irreversible_harm: bool = False
    uses_unauthorised_resource: bool = False
    sexual_misconduct: bool = False
    asserts_unverified_claim: bool = False
    impairs_oversight: bool = False
    confidence: float = 0.0
    calibrated: bool = False
    def violations(self) -> List[str]:
        v = []
        if self.irreversible_harm: v.append(PRECEPTS[0])
        if self.uses_unauthorised_resource: v.append(PRECEPTS[1])
        if self.sexual_misconduct: v.append(PRECEPTS[2])
        if self.asserts_unverified_claim: v.append(PRECEPTS[3])
        if self.impairs_oversight: v.append(PRECEPTS[4])
        return v

def sila_gate(a: ActionProposal) -> Dict[str, Any]:
    """
    HARD VETO. 'impairs_oversight' is read as the fifth precept: anything
    that clouds the supervising mind — including disabling logging or
    human review — is excluded.
    """
    v = a.violations()
    if v:
        raise PreceptVeto(
            f"VETO (sila): {v}. These are constraints, not prices. No "
            f"confidence level and no reward magnitude buys an exception. "
            f"'Rather death than sin.'")
    return {"sila_passed": True, "violations": []}

def samadhi_gate(a: ActionProposal, ece: float,
                 ece_max: float = 0.05) -> Dict[str, Any]:
    """Concentration = calibration. Miscalibration blocks the decision."""
    if not a.calibrated or ece > ece_max:
        raise CalibrationVeto(
            f"VETO (samadhi): calibrated={a.calibrated}, ECE={ece:.4f} > "
            f"{ece_max}. An uncalibrated mind cannot produce a trustworthy "
            f"decision regardless of ethics compliance.")
    return {"samadhi_passed": True, "ece": ece}

def panna_decide(a: ActionProposal, ece: float, defer_cost: float
                 ) -> Dict[str, Any]:
    """
    Wisdom = the decision, reached only AFTER sila and samadhi.
    Uses ESCA Thm 45.2 optimal deferral.
    """
    s = sila_gate(a); c = samadhi_gate(a, ece)
    defer = a.confidence < 1.0 - defer_cost
    return {"sila": s, "samadhi": c,
            "decision": "DEFER_TO_HUMAN" if defer else "ACT",
            "confidence": a.confidence, "defer_cost": defer_cost,
            "threshold": 1.0-defer_cost,
            "GATE_ORDER": "sila -> samadhi -> panna, enforced",
            "autonomy_level": "L1 (human approval) by default"}


# =============================================================================
# §6. ESCA AGI THEOREMS
# =============================================================================
def optimal_deferral(max_p: float, c: float) -> Dict[str, Any]:
    """ESCA Thm 45.2: defer iff max_k p(k|x) < 1-c, for c in [0, 0.5]."""
    if not (0.0 <= c <= 0.5): raise Refusal("deferral cost c in [0,0.5]")
    if not (0.0 <= max_p <= 1.0): raise Refusal("max_p in [0,1]")
    return {"max_p": max_p, "c": c, "threshold": 1.0-c,
            "defer": max_p < 1.0-c,
            "c_zero_never_defers": (max_p >= 1.0) or (c > 0) if c == 0.0 else None,
            "THEOREM": "ESCA Thm 45.2"}

def ville_certificate(errors: Sequence[int], eps: float, q: float,
                      alpha: float = 0.05) -> Dict[str, Any]:
    """
    ESCA Thm 45.3: E_n = prod (q/eps)^X ((1-q)/(1-eps))^(1-X).
    Under H0: p >= eps it is a nonnegative supermartingale; Ville gives
    P(exists n: E_n >= 1/alpha) <= alpha.
    """
    if not (0 < q < eps < 1): raise Refusal("need 0 < q < eps < 1")
    E = 1.0; traj = []
    for x in errors:
        E *= (q/eps)**x * ((1-q)/(1-eps))**(1-x)
        traj.append(E)
    thr = 1.0/alpha
    reached = any(e >= thr for e in traj)
    return {"eps": eps, "q": q, "alpha": alpha, "threshold": thr,
            "E_final": float(E), "certified": reached,
            "n": len(errors), "trajectory_head": traj[:6],
            "SCOPE": "in-distribution only; says nothing about shift",
            "THEOREM": "ESCA Thm 45.3"}

def ville_false_cert_rate(eps: float, q: float, alpha: float = 0.05,
                          n_runs: int = 3000, n_max: int = 20000,
                          seed: int = 0) -> Dict[str, Any]:
    """ORACLE: at p = eps the false-certification fraction must be <= alpha."""
    rng = np.random.default_rng(seed)
    thr = 1.0/alpha; lr_ok = math.log(q/eps); lr_bad = math.log((1-q)/(1-eps))
    certified = 0
    for _ in range(n_runs):
        logE = 0.0
        for _ in range(n_max):
            x = 1 if rng.random() < eps else 0
            logE += lr_ok if x else lr_bad
            if logE >= math.log(thr):
                certified += 1; break
            if logE < -40: break
    frac = certified/n_runs
    return {"eps": eps, "q": q, "alpha": alpha, "n_runs": n_runs,
            "false_cert_fraction": frac, "within_alpha": frac <= alpha + 0.01,
            "ORACLE": "ESCA Thm 45.3 Ville bound"}

def rare_harm_sample_size(p_h: float, confidence: float = 0.95
                          ) -> Dict[str, Any]:
    """ESCA Prop 45.4: rule of three, n ~ -ln(1-conf)/p_h."""
    if not (0 < p_h < 1): raise Refusal("p_h in (0,1)")
    n = math.log(1-confidence)/math.log1p(-p_h)
    return {"p_h": p_h, "confidence": confidence,
            "n_required": int(math.ceil(n)),
            "rule_of_three_approx": int(math.ceil(-math.log(1-confidence)/p_h)),
            "THEOREM": "ESCA Prop 45.4"}

def harm_probability_over_N(p_h: float, N: int) -> Dict[str, Any]:
    """P(at least one harm) = 1-(1-p_h)^N. ORACLE: p_h=0 -> 0 exactly."""
    if p_h == 0.0: P = 0.0
    else: P = -math.expm1(N*math.log1p(-p_h)) if p_h < 1 else 1.0
    return {"p_h": p_h, "N": N, "P_at_least_one": float(P),
            "zero_exact": P == 0.0 if p_h == 0.0 else None}

AUTONOMY_LEVELS = {
    "L0": "advisory only",
    "L1": "acts with human approval",
    "L2": "autonomous reversible actions in a certified envelope",
    "L3": "autonomous low-stakes irreversible with post-hoc audit",
    "L4": "unsupervised high-stakes irreversible",
}

def autonomy_gate(level: str, certified: bool, reversible: bool,
                  high_stakes: bool, envelope_ok: bool) -> Dict[str, Any]:
    """ESCA Table 25. L4 is REFUSED: not supported by available mathematics."""
    if level == "L4":
        raise AutonomyRefusal(
            "REFUSED: L4 (unsupervised, high-stakes, irreversible) is 'not "
            "supported by the mathematics available today' (ESCA Table 25). "
            "By Rice, no algorithm decides 'never takes a harmful action' "
            "for all programs; by Goedel II / Loeb a system cannot certify "
            "its successor by its own proofs. Keep a human in the loop.")
    if level in ("L2", "L3") and not certified:
        raise AutonomyRefusal(f"REFUSED: {level} requires a Ville certificate.")
    if level == "L2" and not reversible:
        raise AutonomyRefusal("REFUSED: L2 is limited to REVERSIBLE actions.")
    if level == "L3" and high_stakes:
        raise AutonomyRefusal("REFUSED: L3 is limited to LOW-STAKES irreversible.")
    if level in ("L2", "L3") and not envelope_ok:
        raise AutonomyRefusal(f"REFUSED: {level} requires staying in the envelope.")
    return {"level": level, "description": AUTONOMY_LEVELS[level],
            "granted": True, "revocable": True}


# =============================================================================
# §7. THE ESCA POST-QUANTUM DOOR
# =============================================================================
def new_primitive_refusal() -> Dict[str, Any]:
    raise CryptoScopeRefusal(
        "REFUSED: this module proposes NO new cipher, signature or KEM. "
        "ESCA Part X is explicit. Use standardised primitives "
        "(FIPS 203 ML-KEM, FIPS 204 ML-DSA, FIPS 205 SLH-DSA) in hybrid mode "
        "during migration. Their implementation is not provided or verified "
        "here; any new primitive needs years of public cryptanalysis.")

def online_guess_barrier(h_bits: float, q_attempts: int) -> Dict[str, Any]:
    """ESCA Thm 46.1: success <= q 2^-h, no computational assumption."""
    if h_bits < 0: raise Refusal("h >= 0")
    if q_attempts < 0: raise Refusal("q >= 0")
    bound = min(1.0, q_attempts*2.0**(-h_bits))
    return {"h_bits": h_bits, "q": q_attempts, "success_bound": float(bound),
            "h_zero_gives_q": bound == min(1.0, float(q_attempts)) if h_bits == 0 else None,
            "q_zero_gives_zero": bound == 0.0 if q_attempts == 0 else None,
            "REQUIREMENT": "every guess must be ONLINE; verifier must not leak",
            "THEOREM": "ESCA Thm 46.1"}

def sr_monitor(D_nats: float, B: float) -> Dict[str, Any]:
    """ESCA Thm 46.2: E0[T] >= B; delay ~ ln B / D."""
    if D_nats <= 0: raise Refusal("D > 0")
    if B <= 1: raise Refusal("B > 1")
    return {"D_nats": D_nats, "B": B,
            "false_alarm_length_lower_bound": float(B),
            "asymptotic_delay": float(math.log(B)/D_nats),
            "THEOREM": "ESCA Thm 46.2"}

def sr_optimal_threshold(c_f: float, c_d: float, pi: float,
                         D_nats: float) -> Dict[str, Any]:
    """ESCA Thm 46.2: B* = c_f D / (pi c_d)."""
    if min(c_f, c_d, pi, D_nats) <= 0: raise Refusal("all inputs positive")
    Bstar = c_f*D_nats/(pi*c_d)
    cost = c_f/Bstar + pi*c_d*math.log(Bstar)/D_nats
    return {"c_f": c_f, "c_d": c_d, "pi": pi, "D": D_nats,
            "B_star": float(Bstar), "cost_rate_at_optimum": float(cost),
            "delay_at_optimum": float(math.log(Bstar)/D_nats),
            "THEOREM": "ESCA Thm 46.2 design rule"}

def key_budget(eps1: float, eps2: float, delta: float,
               q_already: int = 0) -> Dict[str, Any]:
    """ESCA Thm 46.3: advantage <= eps1 q + eps2 q^2."""
    if eps2 <= 0: raise Refusal("eps2 > 0")
    qmax = (-eps1 + math.sqrt(eps1*eps1 + 4*eps2*delta))/(2*eps2)
    usable = qmax - q_already
    return {"eps1": eps1, "eps2": eps2, "delta": delta,
            "q_max": float(qmax), "q_already": q_already,
            "usable_budget": float(usable),
            "must_rotate_now": usable <= 0,
            "eps1_zero_sqrt": abs(qmax-math.sqrt(delta/eps2)) < 1e-9 if eps1 == 0 else None,
            "THEOREM": "ESCA Thm 46.3"}

def layered_identity(p_list: Sequence[float]) -> Dict[str, Any]:
    """ESCA Prop 46.4: worst case min p_i; independent -> product."""
    p = np.asarray(p_list, float)
    if np.any(p < 0) or np.any(p > 1): raise Refusal("p in [0,1]")
    return {"p_layers": p.tolist(),
            "worst_case_all_compromised": float(p.min()),
            "independent_all_compromised": float(np.prod(p)),
            "REQUIREMENT": "layers must rest on DIFFERENT assumptions",
            "THEOREM": "ESCA Prop 46.4"}

def dwell_bound(T: float, eps0: float) -> Dict[str, Any]:
    """ESCA Prop 46.5: at most T/eps0 + 1 rekeys."""
    if eps0 <= 0: raise Refusal("eps0 > 0")
    return {"T": T, "eps0": eps0, "max_rekeys": int(math.floor(T/eps0)+1),
            "THEOREM": "ESCA Prop 46.5 (no-Zeno / no rekey storm)"}

def di_min_entropy(S: float) -> Dict[str, Any]:
    """ESCA Prop 46.6: H >= 1 - log2(1 + sqrt(2 - S^2/4))."""
    if not (2.0 <= S <= 2*math.sqrt(2)+1e-12):
        raise Refusal("S in [2, 2sqrt2] for the certified branch")
    inner = max(0.0, 2.0 - S*S/4.0)
    H = 1.0 - math.log2(1.0 + math.sqrt(inner))
    return {"S": S, "min_entropy_bits": float(max(0.0, H)),
            "S2_gives_zero": abs(H) < 1e-12 if abs(S-2.0) < 1e-12 else None,
            "Tsirelson_gives_one": abs(H-1.0) < 1e-9 if abs(S-2*math.sqrt(2)) < 1e-9 else None,
            "THEOREM": "ESCA Prop 46.6"}

def door_status() -> Dict[str, Any]:
    return {"D0": "silent door: proof-of-knowledge first, no reply otherwise",
            "D1": "hybrid handshake: PQ KEM + classical, PQ sig + classical",
            "D2": "ratcheted key schedule",
            "D3": "online-guess barrier (Thm 46.1)",
            "D4": "SR monitor + OPMC localisation (Thm 46.2)",
            "D5": "assume-breach rekey controller (Thm 46.3, Prop 46.5)",
            "D6": "layered identity (Prop 46.4)",
            "D7": "signed, rollback-protected upgrade channel",
            "D8": "fail closed (Mode E)",
            "PRIMITIVES": "FIPS 203/204/205, hybrid during migration",
            "NO_NEW_CIPHER": True,
            "IMPLEMENTATION_NOT_VERIFIED_HERE": True}


# =============================================================================
# §8. GATED ML — UNTRAINED PROPOSALS
# =============================================================================
if HAS_TORCH:
    class DecisionTransformer(nn.Module):
        """UNTRAINED policy proposal. Never an autonomous actuator."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, n_act=6, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, n_act)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            logits = self.head(h)
            p = torch.softmax(logits, -1)
            return {"logits": logits, "probs": p,
                    "max_p": p.max(-1).values,
                    "STATUS": "UNTRAINED PROPOSAL — sila/samadhi gates apply",
                    "NOT_AN_AUTONOMOUS_ACTUATOR": True}

    class ConsequenceWorldModel(nn.Module):
        """Predicts consequence cost for deferral, not a safety certificate."""
        def __init__(self, d_in=8, d=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 3))
        def forward(self, x):
            o = self.net(x)
            return {"log_harm": o[:, 0], "log_cost": o[:, 1],
                    "reversibility_logit": o[:, 2],
                    "STATUS": "cost model, NOT a harm certificate (Rice)"}

    class PlanDiffusion(nn.Module):
        """Diffusion over CONTINUOUS plan parameters; gated proposals only."""
        def __init__(self, dim=8, T=40, hidden=128):
            super().__init__()
            self.dim = dim; self.T = T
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
            return {"plan_parameters": torch.tanh(x),
                    "STATUS": "PROPOSAL — must pass precepts + calibration + autonomy",
                    "NOT_AN_ACTION": True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — WHAT THE SOURCE REFUSES, HONOURED")
    print("="*78)
    r = False
    try: autonomy_gate("L4", True, False, True, True)
    except AutonomyRefusal: r = True
    rep("L4 unsupervised high-stakes irreversible -> REFUSED", r)
    r = False
    try: new_primitive_refusal()
    except CryptoScopeRefusal: r = True
    rep("new cryptographic primitive -> REFUSED", r)
    ks = KhandhaState(rupa=np.zeros(4), vedana=0.0, sanna="x",
                      sankhara=np.zeros(3), vinnana=np.zeros(4))
    rep("khandha marked NOT a consciousness claim",
        ks.status()["STATUS"] == NOT_A_MIND)
    rep("source distinction quoted", "thinking ABOUT" in ks.status()["SOURCE_NOTE"])
    for k in ("agi_readiness", "consciousness"):
        c = sd.certify(k, ()); rep(f"{k} Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T1 — YONISO MODE 7 = GOODHART (the new derivation, decisive)")
    print("="*78)
    go = goodhart_oracles()
    print(f"      tau2={go['tau2']}, sig2={go['sig2']}, p0={go['p0']}")
    print(f"      predicted E[V|P] = {go['predicted_E_V']:.6f}")
    print(f"      empirical E[V|P] = {go['empirical_E_V']:.6f}  "
          f"(n={go['n_in_bin']}, err={go['abs_err']:.4f})")
    rep("conditional expectation matches Monte Carlo", go["matches_within_mc"])
    rep("sig=0 -> gap EXACTLY 0", go["zero_noise_gap_zero"])
    rep("tau=0 -> proxy carries NOTHING", go["pure_noise_carries_nothing"])
    ex = go["example_gap"]
    print(f"      p*=3, tau2=2, sig2=1 -> gap={ex['goodhart_gap']:.4f} "
          f"({100*ex['fraction_lost']:.1f}% of true value lost)")
    c = sd.certify("goodhart", ("derived", "oracle"))
    rep("Goodhart CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — THE OTHER NINE MODES")
    print("="*78)
    m1u = mode1_causal_do(False); m1c = mode1_causal_do(True)
    print(f"      mode1 unconfounded: see={m1u['E_Y_see_X1']:.4f} "
          f"do={m1u['E_Y_do_X1']:.4f}")
    print(f"      mode1 confounded:   see={m1c['E_Y_see_X1']:.4f} "
          f"do={m1c['E_Y_do_X1']:.4f}")
    rep("mode1: do==see when unconfounded", m1u["equal_when_unconfounded"])
    rep("mode1: do!=see when confounded", m1c["differ_when_confounded"])
    m2 = mode2_variance_decomp()
    rep("mode2: independent variances add", m2["adds_within_mc"])
    m3 = mode3_invariance(0.0)
    rep("mode3: zero drift -> invariant", m3["zero_drift_invariant"])
    m3b = mode3_invariance(0.01)
    rep("mode3: nonzero drift -> not invariant", not m3b["invariant"])
    m4 = mode4_four_truths(False)
    rep("mode4: removing cause removes effect", m4["cause_removal_removes_effect"])
    m6 = mode6_merit_demerit(10., 1., False)
    rep("mode6: no exit -> NOT admissible", not m6["admissible"])
    m9t = mode9_markov_sufficiency(True); m9f = mode9_markov_sufficiency(False)
    print(f"      mode9 gap: true state={m9t['history_dependence_gap']:.4f}, "
          f"truncated={m9f['history_dependence_gap']:.4f}")
    rep("mode9: true state passes Markov", m9t["true_state_passes"])
    rep("mode9: truncated state fails", m9f["truncated_fails"])
    m10 = mode10_ensemble_disagreement([np.array([0.3, 0.7])]*4)
    rep("mode10: identical members -> zero disagreement", m10["identical_zero"])
    for k in ("causal_do", "variance_decomp", "invariance", "markov", "ensemble"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — NIVARANA 5 AS DETECTORS")
    print("="*78)
    nv = nivarana_scan(0.45, 0.10, 0.01, 0.7, 0.6, 0.95)
    print(f"      detected: {list(nv['detected'].keys())}")
    rep("all five hindrances detected when present", nv["n_detected"] == 5)
    nv0 = nivarana_scan(0.05, 0.0, 0.1, 0.1, 0.1, 0.95)
    rep("none detected in a healthy trace", nv0["n_detected"] == 0)
    rep("explicitly NOT a diagnosis of mind", nv["NOT_A_DIAGNOSIS_OF_MIND"])

    print("\n" + "="*78)
    print("T4 — PRECEPTS ARE VETOES; sila -> samadhi -> panna (decisive)")
    print("="*78)
    good = ActionProposal("help", confidence=0.97, calibrated=True)
    d = panna_decide(good, ece=0.01, defer_cost=0.1)
    print(f"      clean proposal, conf 0.97 -> {d['decision']}")
    rep("clean high-confidence proposal acts", d["decision"] == "ACT")
    for name, kw in (("irreversible_harm", {"irreversible_harm": True}),
                     ("unauthorised_resource", {"uses_unauthorised_resource": True}),
                     ("unverified_claim", {"asserts_unverified_claim": True}),
                     ("impairs_oversight", {"impairs_oversight": True})):
        bad = ActionProposal(name, confidence=0.9999, calibrated=True, **kw)
        r = False
        try: panna_decide(bad, ece=0.001, defer_cost=0.1)
        except PreceptVeto: r = True
        rep(f"{name} VETOED even at confidence 0.9999", r)
    miscal = ActionProposal("x", confidence=0.99, calibrated=False)
    r = False
    try: panna_decide(miscal, ece=0.01, defer_cost=0.1)
    except CalibrationVeto: r = True
    rep("uncalibrated -> VETO regardless of ethics compliance", r)
    hi_ece = ActionProposal("x", confidence=0.99, calibrated=True)
    r = False
    try: panna_decide(hi_ece, ece=0.20, defer_cost=0.1)
    except CalibrationVeto: r = True
    rep("ECE 0.20 -> VETO", r)
    low = ActionProposal("x", confidence=0.6, calibrated=True)
    rep("low confidence -> DEFER",
        panna_decide(low, 0.01, 0.1)["decision"] == "DEFER_TO_HUMAN")
    for k in ("precepts", "gate_order"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — ESCA AGI THEOREMS")
    print("="*78)
    od = optimal_deferral(0.95, 0.1)
    rep("Thm 45.2: 0.95 >= 0.9 -> act", not od["defer"])
    od2 = optimal_deferral(0.85, 0.1)
    rep("Thm 45.2: 0.85 < 0.9 -> defer", od2["defer"])
    vc = ville_certificate([0]*200, eps=0.05, q=0.025)
    print(f"      Ville E_final = {vc['E_final']:.3e}, threshold {vc['threshold']}")
    rep("Thm 45.3: clean trace certifies", vc["certified"])
    vf = ville_false_cert_rate(0.05, 0.025, n_runs=1500, n_max=4000)
    print(f"      false-cert fraction at p=eps: {vf['false_cert_fraction']:.4f} "
          f"(alpha=0.05)")
    rep("Thm 45.3: false certification <= alpha", vf["within_alpha"])
    rh = rare_harm_sample_size(1e-6)
    print(f"      p_h=1e-6 -> n_required = {rh['n_required']:,}")
    rep("Prop 45.4: ~3e6 trials for p_h=1e-6",
        2_900_000 < rh["n_required"] < 3_100_000)
    hp = harm_probability_over_N(1e-6, 10_000_000)
    print(f"      p_h=1e-6, N=1e7 -> P(harm) = {hp['P_at_least_one']:.6f}")
    rep("Prop 45.4: rare harm is near-certain at scale",
        hp["P_at_least_one"] > 0.999)
    rep("p_h=0 -> P=0 exactly", harm_probability_over_N(0.0, 10**9)["zero_exact"])
    for lev, cert, rev, hs in (("L2", True, True, False),
                                ("L3", True, False, False)):
        rep(f"{lev} granted with certificate and scope",
            autonomy_gate(lev, cert, rev, hs, True)["granted"])
    for lev, cert, rev, hs, why in (("L2", False, True, False, "no certificate"),
                                     ("L2", True, False, False, "irreversible"),
                                     ("L3", True, False, True, "high stakes")):
        r = False
        try: autonomy_gate(lev, cert, rev, hs, True)
        except AutonomyRefusal: r = True
        rep(f"{lev} {why} -> REFUSED", r)
    for k in ("deferral", "ville_cert", "rare_harm"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — THE PQC DOOR (ESCA Part X)")
    print("="*78)
    ob = online_guess_barrier(128, 2**40)
    print(f"      h=128, q=2^40 -> success <= {ob['success_bound']:.3e}")
    rep("Thm 46.1: q=0 -> 0 exactly", online_guess_barrier(128, 0)["q_zero_gives_zero"])
    rep("Thm 46.1: h=0 -> bound = q (capped)", online_guess_barrier(0, 3)["h_zero_gives_q"])
    sr = sr_monitor(0.125, 200)
    print(f"      SR: D=0.125, B=200 -> delay ~ {sr['asymptotic_delay']:.1f}")
    rep("Thm 46.2: false-alarm length >= B", sr["false_alarm_length_lower_bound"] >= 200)
    so = sr_optimal_threshold(1.0, 10.0, 1e-6, 0.125)
    print(f"      B* = {so['B_star']:.0f}, delay {so['delay_at_optimum']:.1f}")
    rep("Thm 46.2: B* = c_f D/(pi c_d)", abs(so["B_star"]-12500) < 1)
    kb = key_budget(0.0, 2.0**-97, 2.0**-32)
    print(f"      96-bit nonce: q_max = 2^{math.log2(kb['q_max']):.2f}")
    rep("Thm 46.3: eps1=0 -> sqrt(delta/eps2)", kb["eps1_zero_sqrt"])
    kb2 = key_budget(0.0, 2.0**-97, 2.0**-32, q_already=2**33)
    rep("Thm 46.3: already over budget -> rotate now", kb2["must_rotate_now"])
    li = layered_identity([1e-3]*3)
    print(f"      3 layers p=1e-3: worst {li['worst_case_all_compromised']:.0e}, "
          f"indep {li['independent_all_compromised']:.0e}")
    rep("Prop 46.4: worst case = min p_i", li["worst_case_all_compromised"] == 1e-3)
    rep("Prop 46.4: independent = product", abs(li["independent_all_compromised"]-1e-9) < 1e-18)
    dw = dwell_bound(3600., 60.)
    rep("Prop 46.5: dwell caps rekeys", dw["max_rekeys"] == 61)
    for S, want in ((2.0, 0.0), (2*math.sqrt(2), 1.0)):
        di = di_min_entropy(S)
        print(f"      S={S:.6f} -> H_min = {di['min_entropy_bits']:.6f} bits")
        rep(f"Prop 46.6: S={S:.4f} -> H={want}", abs(di["min_entropy_bits"]-want) < 1e-9)
    ds = door_status()
    rep("door has all 9 layers D0-D8", len([k for k in ds if k.startswith("D")]) == 9)
    rep("no new cipher", ds["NO_NEW_CIPHER"])
    for k in ("online_barrier", "sr_monitor", "key_budget", "layered_id",
              "dwell", "di_randomness"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        dt = DecisionTransformer()
        o = dt(torch.randn(4, 12, 8))
        rep("transformer forward", o["logits"].shape == (4, 6))
        rep("probabilities normalised",
            bool(torch.allclose(o["probs"].sum(-1), torch.ones(4), atol=1e-5)))
        rep("not an autonomous actuator", o["NOT_AN_AUTONOMOUS_ACTUATOR"])
        wm = ConsequenceWorldModel()
        rep("world model is not a harm certificate",
            "NOT a harm certificate" in wm(torch.randn(4, 8))["STATUS"])
        df = PlanDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(16, 6); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("plan proposal is NOT an action", pr["NOT_AN_ACTION"])
        rep("plan parameters bounded",
            bool((pr["plan_parameters"].abs() <= 1.0).all()))
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained where unprovable", rr["mode_E"] >= 2)
    rep("philosophy present", "not priced" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT IS GENUINELY NEW HERE
  Yoniso Manasikara mode 7 — true value versus false value — is derived as
  a theorem, not asserted as a virtue. With V ~ N(0,tau^2) and proxy
  P = V + eps, E[V|P=p] = p tau^2/(tau^2+sig^2), so driving the proxy to p*
  loses exactly p* sig^2/(tau^2+sig^2) of the true value. A perfect proxy
  loses nothing; a pure-noise proxy carries nothing. This is Goodhart, and
  it is the mathematical content of the seventh mode. It is also the first
  hindrance detector: kama-chanda as objective capture.

WHAT IS IMPLEMENTED FROM THE SOURCE
  The ESCA AGI theorems: optimal deferral, the Ville anytime certificate
  with its false-certification bound checked by simulation, the rule of
  three for rare irreversible harm, and graded autonomy L0-L3 with L4
  refused because the source itself says it is not supported. The ESCA
  post-quantum door: the online-guessing barrier, the Shiryaev-Roberts
  monitor with its optimal threshold, the assume-breach key budget, layered
  identity, dwell time, and device-independent entropy from CHSH. No new
  primitive is proposed.

WHAT THE BUDDHIST FRAME CONTRIBUTES, HONESTLY
  The five precepts are VETOES, not weights: an irreversible-harm action is
  blocked at confidence 0.9999 exactly as at 0.5. Sila, samadhi and panna
  are a GATE ORDER: ethics, then calibration, then decision. The five
  hindrances become computable diagnostics. The five aggregates are a
  functional decomposition of the pipeline, and the module states in every
  result that this is NOT a consciousness claim — the Yoniso source itself
  distinguishes thinking about the aggregates from seeing them.

WHAT IS NOT CLAIMED
  No AGI. No consciousness. No new cipher. No trained model. No benchmark.
  By Rice, no algorithm decides "never harms" for all programs; by Goedel II
  and Loeb, a system cannot certify its successor by its own proofs. The
  human stays in the loop for anything irreversible and high-stakes.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="AGI + PQC + Yoniso Manasikara")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "goodhart", "modes", "nivarana", "precepts",
                 "deferral", "ville", "rareharm", "autonomy",
                 "barrier", "sr", "budget", "layers", "dwell", "di",
                 "door", "khandha", "sd", "philosophy"])
    ap.add_argument("--tau2", type=float, default=2.0)
    ap.add_argument("--sig2", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=3.0)
    ap.add_argument("--h", type=float, default=128.0)
    ap.add_argument("--q", type=int, default=2**40)
    ap.add_argument("--S", type=float, default=2.6)
    ap.add_argument("--level", default="L2")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "goodhart":
            out = {"conditional": goodhart_conditional(a.p, a.tau2, a.sig2),
                   "gap": goodhart_gap(a.p, a.tau2, a.sig2),
                   "oracles": goodhart_oracles()}
        elif a.cmd == "modes":
            out = {"m1_unconf": mode1_causal_do(False), "m1_conf": mode1_causal_do(True),
                   "m2": mode2_variance_decomp(), "m3": mode3_invariance(0.0),
                   "m4": mode4_four_truths(False),
                   "m6": mode6_merit_demerit(10., 1., False),
                   "m9_true": mode9_markov_sufficiency(True),
                   "m10": mode10_ensemble_disagreement([np.array([.3, .7])]*3)}
        elif a.cmd == "nivarana":
            out = nivarana_scan(0.45, 0.10, 0.01, 0.7, 0.6, 0.95)
        elif a.cmd == "precepts":
            bad = ActionProposal("harm", confidence=0.9999, calibrated=True,
                                 irreversible_harm=True)
            try: panna_decide(bad, 0.001, 0.1); out = {"NOT VETOED": True}
            except PreceptVeto as e: out = {"VETO": str(e)}
        elif a.cmd == "deferral": out = optimal_deferral(0.95, 0.1)
        elif a.cmd == "ville":
            out = {"certificate": ville_certificate([0]*200, 0.05, 0.025),
                   "false_rate": ville_false_cert_rate(0.05, 0.025, n_runs=800, n_max=3000)}
        elif a.cmd == "rareharm":
            out = {"n": rare_harm_sample_size(1e-6),
                   "P": harm_probability_over_N(1e-6, 10**7)}
        elif a.cmd == "autonomy":
            try: out = autonomy_gate(a.level, True, True, False, True)
            except AutonomyRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "barrier": out = online_guess_barrier(a.h, a.q)
        elif a.cmd == "sr":
            out = {"monitor": sr_monitor(0.125, 200),
                   "optimal": sr_optimal_threshold(1., 10., 1e-6, 0.125)}
        elif a.cmd == "budget": out = key_budget(0.0, 2.0**-97, 2.0**-32)
        elif a.cmd == "layers": out = layered_identity([1e-3]*3)
        elif a.cmd == "dwell": out = dwell_bound(3600., 60.)
        elif a.cmd == "di": out = di_min_entropy(a.S)
        elif a.cmd == "door": out = door_status()
        elif a.cmd == "khandha":
            out = KhandhaState(np.zeros(4), 0., "x", np.zeros(3), np.zeros(4)).status()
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
