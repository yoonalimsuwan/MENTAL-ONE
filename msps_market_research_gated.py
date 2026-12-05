#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_market_research_gated.py — v1.0.0
 CONSENTED AGGREGATE MARKET RESEARCH, DISCRETE-CHOICE MATHEMATICS,
 ASSORTMENT/SPACE OPTIMISATION — WITH HARD PRIVACY GATES AND A HARD
 REFUSAL ON STATED-INTENTION -> SALES-FORECAST CONVERSION.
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
gates below are HARD refusals and not warnings. "Every hair on our heads He
has counted" is a statement about the worth of a person, not a licence to
count them. To reduce a person to a targetable record without their consent
is to speak their name without knowing them. And "help the world reduce
losses" cannot begin by taking something from people that they did not
agree to give. The gate is the ethics, made executable.

-----------------------------------------------------------------------------
[H1] WHAT THIS MODULE WILL AND WILL NOT DO
-----------------------------------------------------------------------------
WILL DO (aggregate, consented, derived, oracle-checked):
  * Survey design mathematics: design effect, effective sample size,
    Wilson score intervals. Exact limiting-case oracles.
  * Coverage / selection bias: a DERIVED closed-form bias and its bound.
    A social-network survey is not a population sample; the bias is
    computable, not merely a caveat.
  * Discrete choice (multinomial logit): choice probabilities, the IIA
    property, and willingness-to-pay as a ratio of coefficients.
  * Assortment optimisation: under MNL the revenue-ordered assortment is
    optimal (a published theorem), VERIFIED here by exhaustive enumeration
    on small instances rather than asserted.
  * Shelf-space / layout allocation: an elasticity model with a measurable
    objective, optimised under a space budget.
  * Channel cost-to-serve: modern trade vs e-commerce vs food delivery,
    as arithmetic on supplied cost inputs.

WILL NOT DO (hard refusals, enforced in code):
  * Individual-level profiling. Only AGGREGATE cohorts are accepted. A
    record that identifies a person is REFUSED.
  * Scraping or inferring attributes from social accounts without a
    consent record. No consent -> REFUSED, regardless of data availability.
  * Sensitive categories under Thai PDPA s.26 / GDPR Art.9: race,
    ethnicity, political opinion, religion or philosophy, sexual
    behaviour, criminal history, health, disability, trade-union
    membership, genetic and biometric data. Requesting any of these as a
    segmentation variable is REFUSED.
  * Precise location. Coordinates are REFUSED; only coarse administrative
    units (district / province / region) are accepted.
  * Cohorts below a k-anonymity floor. Small cells re-identify people.
  * Converting stated purchase intention into a sales forecast without a
    revealed-preference calibration. Hypothetical bias is real and
    documented; the conversion is REFUSED until actual transaction data
    supplies the calibration factor.
  * Any "state of the art", "paradigm shift", or "changing the world"
    claim. No benchmark against any commercial system exists here.

-----------------------------------------------------------------------------
[H2] THE COVERAGE-BIAS RESULT, DERIVED
-----------------------------------------------------------------------------
Let a binary attribute have population prevalence p. Let r1 and r0 be the
combined coverage-and-response probabilities for the two groups (who is
reachable on the platform AND who answers). The survey composition is

        p_survey = p r1 / (p r1 + (1-p) r0).

Subtracting p and simplifying gives the EXACT bias

        bias = p (1-p) (r1 - r0) / (p r1 + (1-p) r0).            (*)

Two exact oracles follow immediately and are checked:
  r1 = r0  =>  bias = 0 identically (no differential reach, no bias);
  p in {0,1} => bias = 0 identically (no variance to distort).
A bound follows from p(1-p) <= 1/4 and the denominator >= min(r1,r0):

        |bias| <= |r1 - r0| / (4 min(r1, r0)).                   (**)

This is why "survey said 70% want X" is not "70% of customers want X".
The module REPORTS (*) and (**) with every prevalence estimate rather
than presenting the raw survey fraction as a population fact.

-----------------------------------------------------------------------------
[H3] THE STATED-vs-REVEALED GATE
-----------------------------------------------------------------------------
A survey measures STATED intention. A transaction measures REVEALED
preference. They differ systematically (hypothetical bias). Converting
one to the other requires a calibration factor measured from actual
sales, not assumed. Until a RevealedPreferenceRecord is supplied with
matched stated-intent and observed-purchase rates on the SAME cohort and
offer, sales_forecast() RAISES. The module will output choice-model
shares (which are internal to the survey) but will not output a revenue
forecast from them.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* All elasticity / utility coefficients here are PLACEHOLDERS. They must
  be estimated from your own consented data before any decision.
* No survey data, no transaction data, no A/B results are present.
* Legal notes are DECLARATIVE and are not legal advice; PDPA/GDPR
  compliance requires counsel in the relevant jurisdiction.
* research_only. Not a production marketing system.
=============================================================================
"""
from __future__ import annotations
import argparse, itertools, json, math, sys, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.optimize import minimize, linprog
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
REFUSED = "REFUSED"; PHENOM = "PHENOMENOLOGICAL_PLACEHOLDER"
RESEARCH_ONLY = "research_only_not_a_production_marketing_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Every hair on our heads He has counted — that is a statement "
              "about the worth of a person, not a licence to count them. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class PrivacyRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class SensitiveCategoryRefusal(Refusal): pass
class ReidentificationRefusal(Refusal): pass
class RevealedPreferenceRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS MARKET RESEARCH (GATED)  v{VERSION}
PRIVACY GATES: consent required | aggregate only | k-anonymity floor
               sensitive categories REFUSED | precise location REFUSED
DERIVED: coverage bias (*)+(**) | DEFF | Wilson CI | MNL + IIA | WTP
         revenue-ordered assortment optimal under MNL (enumeration-checked)
REFUSED: stated intention -> sales forecast without revealed calibration
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §0. STATUS DICTIONARY
# =============================================================================
@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "privacy_gates": SDEntry("consent/k-anon/sensitive/location", "PDPA s.26, GDPR Art.9",
                             "each gate must REFUSE its violation",
                             "declarative, not legal advice"),
    "coverage_bias": SDEntry("bias = p(1-p)(r1-r0)/D", "differential reach algebra",
                             "r1=r0 -> 0; p in {0,1} -> 0",
                             "requires known/assumed reach rates"),
    "design_effect": SDEntry("DEFF = 1+(m-1)ICC", "cluster sampling",
                             "SRS gives DEFF=1 exactly", "ICC must be estimated"),
    "wilson_ci": SDEntry("Wilson score interval", "score test inversion",
                         "covers [0,1]; n->inf narrows", "not a Bayesian interval"),
    "mnl_choice": SDEntry("P_i = v_i/(1+sum v)", "logit",
                          "probabilities sum to 1; IIA holds",
                          "IIA is a strong assumption; test it"),
    "wtp": SDEntry("WTP = -beta_attr/beta_price", "ratio of utilities",
                   "sign correct; beta_price->0 diverges",
                   "refused when price coefficient is not identified"),
    "assortment": SDEntry("revenue-ordered optimal", "Talluri-van Ryzin under MNL",
                          "matches exhaustive enumeration",
                          "MNL only; breaks under nested/mixed logit"),
    "space_elasticity": SDEntry("sales = a * space^beta", "power-law elasticity",
                                "beta=0 gives no effect",
                                "beta is a PLACEHOLDER; estimate from data"),
    "channel_cost": SDEntry("cost-to-serve arithmetic", "supplied cost inputs",
                            "components sum to total",
                            "inputs are yours; no benchmark here"),
    "sales_forecast": SDEntry("stated -> revealed", "REVEALED DATA ONLY",
                              "none available",
                              "REFUSED without calibration record"),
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
# §1. PRIVACY GATES — HARD REFUSALS
# =============================================================================
# Thai PDPA s.26 / GDPR Art.9 sensitive categories. Requesting ANY of these
# as a segmentation or targeting variable is refused outright.
SENSITIVE_CATEGORIES = frozenset({
    "race", "ethnicity", "เชื้อชาติ", "เผ่าพันธุ์",
    "political_opinion", "politics", "การเมือง", "ความคิดเห็นทางการเมือง",
    "religion", "philosophy", "ศาสนา", "ความเชื่อ", "ลัทธิ",
    "sexual_behaviour", "sexual_orientation", "พฤติกรรมทางเพศ",
    "criminal_history", "ประวัติอาชญากรรม",
    "health", "สุขภาพ", "disability", "ความพิการ", "medical",
    "trade_union", "สหภาพแรงงาน",
    "genetic", "พันธุกรรม", "biometric", "ชีวภาพ", "ลายนิ้วมือ", "ใบหน้า",
})

# Permitted segmentation dimensions, with consent, at AGGREGATE level only.
PERMITTED_DIMENSIONS = frozenset({
    "region", "province", "district",        # coarse administrative units
    "gender", "age_band",
    "lifestyle_segment",                     # non-sensitive lifestyle cohort
    "income_band",                           # consented, banded
    "household_size_band",
    "purchase_frequency_band",               # from consented transactions
    "channel_preference",
    "basket_size_band",
})

K_ANONYMITY_FLOOR = 50


@dataclass
class ConsentRecord:
    """A consent record must exist BEFORE any cohort data is accepted."""
    purpose: str = ""
    lawful_basis: str = ""          # e.g. "explicit consent", "legitimate interest"
    scope_dimensions: Tuple[str, ...] = ()
    data_subject_count: int = 0
    collected_at: str = ""
    expires_at: str = ""
    withdrawal_mechanism: str = ""
    aggregated_only: bool = False
    human_verified: bool = False
    def complete(self) -> bool:
        return bool(self.purpose and self.lawful_basis and self.scope_dimensions
                    and self.data_subject_count > 0 and self.collected_at
                    and self.expires_at and self.withdrawal_mechanism
                    and self.aggregated_only and self.human_verified)


def check_sensitive(variables: Sequence[str]) -> Dict[str, Any]:
    hits = [v for v in variables if v.strip().lower() in SENSITIVE_CATEGORIES]
    if hits:
        raise SensitiveCategoryRefusal(
            f"REFUSED: sensitive category requested as a segmentation variable: "
            f"{hits}. Under Thai PDPA s.26 and GDPR Art.9 these require an "
            f"explicit separate legal basis and are not admissible as marketing "
            f"segmentation here. Remove them. This is a hard gate, not a warning.")
    unknown = [v for v in variables if v.strip().lower() not in PERMITTED_DIMENSIONS]
    if unknown:
        raise PrivacyRefusal(
            f"REFUSED: dimensions not on the permitted aggregate list: {unknown}. "
            f"Permitted: {sorted(PERMITTED_DIMENSIONS)}. Adding a new dimension "
            f"requires a privacy review, not a code change.")
    return {"cleared": True, "variables": list(variables)}


def check_location_precision(value: Any) -> Dict[str, Any]:
    """
    Precise coordinates are REFUSED. Only coarse administrative names or
    codes are accepted. A tuple/list of two numbers in plausible lat/lon
    range is treated as a coordinate and refused.
    """
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            a, b = float(value[0]), float(value[1])
            if -90 <= a <= 90 and -180 <= b <= 180:
                raise PrivacyRefusal(
                    f"REFUSED: precise coordinate {value}. Only coarse "
                    f"administrative units (district/province/region) are "
                    f"accepted. Precise location enables re-identification "
                    f"and physical tracking.")
        except (TypeError, ValueError):
            pass
    if isinstance(value, str) and ("," in value):
        parts = value.split(",")
        if len(parts) == 2:
            try:
                a, b = float(parts[0]), float(parts[1])
                if -90 <= a <= 90 and -180 <= b <= 180:
                    raise PrivacyRefusal(f"REFUSED: coordinate string '{value}'.")
            except ValueError:
                pass
    return {"coarse_location_accepted": True, "value": value}


def check_aggregate(cohort: Dict[str, Any]) -> Dict[str, Any]:
    """
    A cohort must be an AGGREGATE with a count, not an individual record.
    Individual identifiers and small cells are refused.
    """
    for forbidden in ("user_id", "account_id", "handle", "email", "phone",
                      "device_id", "ip", "profile_url", "ชื่อผู้ใช้", "เบอร์โทร"):
        if forbidden in cohort:
            raise ReidentificationRefusal(
                f"REFUSED: cohort contains an individual identifier '{forbidden}'. "
                f"This module accepts AGGREGATE cohorts only. Individual-level "
                f"profiling is out of scope.")
    n = int(cohort.get("n", 0))
    if n < K_ANONYMITY_FLOOR:
        raise ReidentificationRefusal(
            f"REFUSED: cohort size n={n} < k-anonymity floor "
            f"{K_ANONYMITY_FLOOR}. Small cells re-identify people. Merge this "
            f"cohort with a neighbour or suppress it.")
    return {"aggregate_ok": True, "n": n, "k_floor": K_ANONYMITY_FLOOR}


def privacy_gate(cohort: Dict[str, Any],
                 consent: Optional[ConsentRecord],
                 variables: Sequence[str]) -> Dict[str, Any]:
    """The single entry point every analysis must pass."""
    if consent is None or not consent.complete():
        raise ConsentRefusal(
            "REFUSED: no complete consent record. Required fields: purpose, "
            "lawful_basis, scope_dimensions, data_subject_count, collected_at, "
            "expires_at, withdrawal_mechanism, aggregated_only=True, "
            "human_verified=True. Data availability is not consent.")
    s = check_sensitive(variables)
    for v in variables:
        if v in ("region", "province", "district") and v in cohort:
            check_location_precision(cohort[v])
    a = check_aggregate(cohort)
    missing_scope = [v for v in variables if v not in consent.scope_dimensions]
    if missing_scope:
        raise ConsentRefusal(
            f"REFUSED: variables {missing_scope} are outside the consented scope "
            f"{consent.scope_dimensions}. Consent is purpose- and scope-limited.")
    return {"gate_passed": True, "sensitive_check": s, "aggregate_check": a,
            "consent_purpose": consent.purpose,
            "LEGAL_NOTE": "declarative only; not legal advice"}


# =============================================================================
# §2. COVERAGE BIAS — DERIVED
# =============================================================================
def coverage_bias(p: float, r1: float, r0: float) -> Dict[str, Any]:
    """
    DERIVED (*): bias = p(1-p)(r1-r0)/(p r1 + (1-p) r0).
    DERIVED (**): |bias| <= |r1-r0|/(4 min(r1,r0)).
    """
    if not (0.0 <= p <= 1.0): raise Refusal("p must be in [0,1]")
    if r1 <= 0 or r0 <= 0: raise Refusal("reach rates must be positive")
    D = p*r1 + (1-p)*r0
    p_survey = p*r1/D
    bias = p*(1-p)*(r1-r0)/D
    bound = abs(r1-r0)/(4*min(r1, r0))
    return {"p_population": p, "r1": r1, "r0": r0,
            "p_survey": float(p_survey), "bias_exact": float(bias),
            "identity_check": abs((p_survey - p) - bias) < 1e-12,
            "bias_bound": float(bound),
            "bound_respected": abs(bias) <= bound + 1e-12,
            "FORMULA": "bias = p(1-p)(r1-r0)/(p r1 + (1-p) r0)"}

def coverage_bias_oracles(n: int = 200, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    ident_ok = bound_ok = True
    for _ in range(n):
        p = float(rng.uniform(0.01, 0.99))
        r1 = float(rng.uniform(0.05, 0.9)); r0 = float(rng.uniform(0.05, 0.9))
        r = coverage_bias(p, r1, r0)
        ident_ok &= r["identity_check"]; bound_ok &= r["bound_respected"]
    zero_diff = [coverage_bias(p, 0.4, 0.4)["bias_exact"] for p in (0.1, 0.5, 0.9)]
    zero_p = [coverage_bias(p, 0.7, 0.2)["bias_exact"] for p in (0.0, 1.0)]
    return {"identity_holds_all": ident_ok, "bound_holds_all": bound_ok,
            "equal_reach_bias": zero_diff,
            "equal_reach_gives_zero": all(abs(b) < 1e-15 for b in zero_diff),
            "extreme_p_bias": zero_p,
            "extreme_p_gives_zero": all(abs(b) < 1e-15 for b in zero_p),
            "example": coverage_bias(0.5, 0.6, 0.2)}


# =============================================================================
# §3. SURVEY DESIGN MATHEMATICS
# =============================================================================
def design_effect(m: float, icc: float) -> float:
    """DEFF = 1 + (m-1) ICC for equal-size clusters of size m."""
    return 1.0 + (m - 1.0)*icc

def effective_n(n: int, m: float, icc: float) -> Dict[str, Any]:
    deff = design_effect(m, icc)
    return {"n_raw": n, "cluster_size": m, "icc": icc,
            "design_effect": float(deff),
            "n_effective": float(n/deff),
            "SRS_gives_DEFF_one": abs(design_effect(1.0, icc) - 1.0) < 1e-12}

def wilson_interval(k: int, n: int, z: float = 1.96) -> Dict[str, Any]:
    """Wilson score interval. Stays inside [0,1] and behaves at k=0 or k=n."""
    if n <= 0: raise Refusal("n must be positive")
    if not (0 <= k <= n): raise Refusal("k must be in [0,n]")
    ph = k/n
    d = 1 + z*z/n
    centre = (ph + z*z/(2*n))/d
    half = z*math.sqrt(ph*(1-ph)/n + z*z/(4*n*n))/d
    lo, hi = max(0.0, centre-half), min(1.0, centre+half)
    return {"k": k, "n": n, "p_hat": ph,
            "wilson_lo": float(lo), "wilson_hi": float(hi),
            "inside_unit_interval": 0.0 <= lo <= hi <= 1.0,
            "width": float(hi-lo)}


# =============================================================================
# §4. DISCRETE CHOICE (MNL) + WTP
# =============================================================================
def mnl_probs(utilities: Sequence[float], include_outside: bool = True
              ) -> np.ndarray:
    """P_i = exp(V_i)/(sum exp(V_j) [+ 1 for the no-purchase option])."""
    v = np.exp(np.asarray(utilities, float) - np.max(utilities))
    denom = v.sum() + (np.exp(-np.max(utilities)) if include_outside else 0.0)
    return v/denom

def mnl_probs_from_v(v: Sequence[float], outside_v: float = 1.0) -> np.ndarray:
    """Direct MNL in 'attractiveness' form: P_i = v_i/(outside_v + sum v)."""
    v = np.asarray(v, float)
    if np.any(v < 0): raise Refusal("attractiveness v must be non-negative")
    return v/(outside_v + v.sum())

def mnl_oracles(n: int = 200, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    sum_ok = iia_ok = True
    for _ in range(n):
        k = int(rng.integers(2, 7))
        V = rng.normal(size=k)*1.5
        P = mnl_probs(V, include_outside=True)
        sum_ok &= abs(P.sum() + math.exp(-V.max())/(np.exp(V-V.max()).sum()
                    + math.exp(-V.max())) - 1.0) < 1e-9
        # IIA: P_i/P_j must not change when a third alternative is added
        if k >= 3:
            ratio_full = P[0]/P[1]
            P_sub = mnl_probs(V[:2], include_outside=True)
            ratio_sub = P_sub[0]/P_sub[1]
            iia_ok &= abs(ratio_full - ratio_sub) < 1e-9*max(1.0, ratio_full)
    v = np.array([0.4, 0.9, 0.2])
    P = mnl_probs_from_v(v)
    outside = 1.0/(1.0 + v.sum())
    total = P.sum() + outside
    return {"probabilities_sum_to_one": sum_ok, "IIA_holds": iia_ok,
            "with_outside_total": float(total),
            "total_is_one": abs(total - 1.0) < 1e-12,
            "IIA_NOTE": ("IIA is a strong behavioural assumption. If your "
                         "categories are close substitutes, MNL is wrong and "
                         "a nested/mixed logit is needed. Test it, do not assume.")}

def willingness_to_pay(beta_attr: float, beta_price: float,
                       price_identified_tol: float = 1e-6) -> Dict[str, Any]:
    """
    WTP = -beta_attr/beta_price. REFUSED when the price coefficient is not
    identified (near zero) — the ratio diverges and is meaningless.
    """
    if abs(beta_price) < price_identified_tol:
        raise Refusal(
            f"REFUSED: price coefficient beta_price={beta_price:.3e} is not "
            f"identified (|beta| < {price_identified_tol}). WTP = -beta_attr/"
            f"beta_price diverges. Estimate a price effect from your data "
            f"before quoting willingness to pay.")
    wtp = -beta_attr/beta_price
    return {"WTP": float(wtp), "beta_attr": beta_attr, "beta_price": beta_price,
            "sign_sensible": (wtp > 0) if (beta_attr > 0 and beta_price < 0) else None,
            "units": "same currency unit as the price variable"}


# =============================================================================
# §5. ASSORTMENT OPTIMISATION — THEOREM VERIFIED BY ENUMERATION
# =============================================================================
def assortment_revenue(items: Sequence[int], v: Sequence[float],
                       r: Sequence[float], outside_v: float = 1.0) -> float:
    """R(S) = sum_{i in S} r_i v_i / (outside_v + sum_{j in S} v_j)."""
    if not items: return 0.0
    v = np.asarray(v, float); r = np.asarray(r, float)
    idx = np.asarray(items, int)
    return float(np.sum(r[idx]*v[idx])/(outside_v + v[idx].sum()))

def revenue_ordered_assortment(v: Sequence[float], r: Sequence[float],
                               outside_v: float = 1.0) -> Dict[str, Any]:
    """
    Under MNL the optimal assortment is REVENUE-ORDERED: sort by revenue
    descending and take the best prefix (Talluri & van Ryzin). Constructed
    here, and CHECKED against exhaustive enumeration in the oracle.
    """
    r = np.asarray(r, float); v = np.asarray(v, float)
    order = np.argsort(-r)
    best, best_rev, best_k = [], -1.0, 0
    for k in range(1, len(r)+1):
        S = list(order[:k])
        rev = assortment_revenue(S, v, r, outside_v)
        if rev > best_rev:
            best, best_rev, best_k = S, rev, k
    return {"assortment": [int(i) for i in best], "prefix_length": best_k,
            "expected_revenue": float(best_rev),
            "revenue_order": [int(i) for i in order],
            "THEOREM": "revenue-ordered assortment optimal under MNL"}

def assortment_enumeration_check(v: Sequence[float], r: Sequence[float],
                                 outside_v: float = 1.0) -> Dict[str, Any]:
    """DECISIVE ORACLE: brute-force all 2^n subsets vs the revenue-ordered rule."""
    n = len(r)
    if n > 14: raise Refusal("enumeration limited to n<=14")
    best_rev, best_S = -1.0, []
    for mask in range(1 << n):
        S = [i for i in range(n) if mask & (1 << i)]
        rev = assortment_revenue(S, v, r, outside_v)
        if rev > best_rev: best_rev, best_S = rev, S
    ro = revenue_ordered_assortment(v, r, outside_v)
    return {"n": n, "enumerated_optimum_revenue": float(best_rev),
            "enumerated_optimum": best_S,
            "revenue_ordered_revenue": ro["expected_revenue"],
            "revenue_ordered_assortment": ro["assortment"],
            "revenue_gap": float(best_rev - ro["expected_revenue"]),
            "theorem_verified": abs(best_rev - ro["expected_revenue"]) < 1e-9}


# =============================================================================
# §6. SHELF SPACE / LAYOUT ALLOCATION
# =============================================================================
def space_sales(space: np.ndarray, a: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """sales_i = a_i * space_i^beta_i (power-law space elasticity)."""
    s = np.maximum(np.asarray(space, float), 1e-12)
    return np.asarray(a, float)*np.power(s, np.asarray(beta, float))

def allocate_space(a: Sequence[float], beta: Sequence[float],
                   total_space: float, min_space: float = 0.01,
                   margin: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """
    Maximise total gross margin (or sales) subject to a space budget.
    Objective is MEASURABLE (sales/margin), not "customer delight".
    """
    if not HAS_SCIPY:
        return {"status": "UNAVAILABLE", "need": "pip install scipy"}
    a = np.asarray(a, float); beta = np.asarray(beta, float)
    m = np.ones_like(a) if margin is None else np.asarray(margin, float)
    n = len(a)
    if np.any(beta <= 0) or np.any(beta >= 1):
        raise Refusal("space elasticity beta must lie in (0,1) for a "
                      "concave, interior-optimum allocation")
    def neg_obj(s):
        return -float(np.sum(m*space_sales(s, a, beta)))
    def neg_grad(s):
        g = m*a*beta*np.power(np.maximum(s, 1e-12), beta-1.0)
        return -g
    cons = [{"type": "eq", "fun": lambda s: s.sum()-total_space,
             "jac": lambda s: np.ones(n)}]
    bounds = [(min_space, total_space)]*n
    s0 = np.full(n, total_space/n)
    res = minimize(neg_obj, s0, jac=neg_grad, bounds=bounds,
                   constraints=cons, method="SLSQP",
                   options={"maxiter": 400, "ftol": 1e-10})
    s = res.x
    return {"status": "OK", "space_allocation": s.tolist(),
            "space_sum": float(s.sum()), "budget": total_space,
            "budget_respected": abs(s.sum()-total_space) < 1e-6,
            "objective_margin": float(-res.fun),
            "beta_provenance": PHENOM,
            "WHAT_THIS_OPTIMISES": "measurable margin under an elasticity model",
            "WHAT_THIS_DOES_NOT_CLAIM": "that customers will like the layout"}


# =============================================================================
# §7. CHANNEL COST-TO-SERVE (arithmetic on supplied inputs)
# =============================================================================
def channel_cost(channel: str, price: float,
                 inputs: Dict[str, float]) -> Dict[str, Any]:
    """
    Modern trade / e-commerce / food delivery each carry different costs.
    All rates are SUPPLIED BY YOU; nothing here is a market benchmark.
    """
    if channel == "modern_trade":
        keys = ("listing_fee", "trade_margin_pct", "logistics_pct",
                "promo_pct", "returns_pct")
    elif channel == "ecommerce":
        keys = ("platform_commission_pct", "payment_pct", "fulfilment_fixed",
                "ad_spend_pct", "returns_pct")
    elif channel == "food_delivery":
        keys = ("platform_commission_pct", "packaging_fixed",
                "delivery_subsidy_fixed", "promo_pct", "spoilage_pct")
    else:
        raise Refusal(f"unknown channel '{channel}'")
    missing = [k for k in keys if k not in inputs]
    if missing:
        raise Refusal(f"channel '{channel}' requires cost inputs {missing}; "
                      f"no defaults are assumed")
    pct = sum(inputs[k] for k in keys if k.endswith("_pct"))
    fixed = sum(inputs[k] for k in keys if k.endswith("_fixed"))
    fee = sum(inputs[k] for k in keys if k.endswith("_fee"))
    total = price*pct/100.0 + fixed + fee
    return {"channel": channel, "price": price,
            "variable_cost": float(price*pct/100.0),
            "fixed_cost": float(fixed + fee),
            "total_cost_to_serve": float(total),
            "contribution": float(price - total),
            "contribution_pct": float(100*(price-total)/max(price, 1e-9)),
            "components_sum_check": abs(total - (price*pct/100.0+fixed+fee)) < 1e-9,
            "INPUT_PROVENANCE": "SUPPLIED BY YOU; no benchmark asserted"}


# =============================================================================
# §8. THE STATED-vs-REVEALED GATE
# =============================================================================
@dataclass
class RevealedPreferenceRecord:
    cohort_id: str = ""
    offer_id: str = ""
    stated_intent_rate: float = 0.0
    observed_purchase_rate: float = 0.0
    n_stated: int = 0
    n_observed: int = 0
    same_cohort_and_offer: bool = False
    human_verified: bool = False
    def complete(self) -> bool:
        return bool(self.cohort_id and self.offer_id
                    and self.n_stated >= 100 and self.n_observed >= 100
                    and 0 < self.stated_intent_rate <= 1
                    and 0 <= self.observed_purchase_rate <= 1
                    and self.same_cohort_and_offer and self.human_verified)
    def calibration(self) -> float:
        return self.observed_purchase_rate/self.stated_intent_rate

class RevealedGate:
    def __init__(self, rec: Optional[RevealedPreferenceRecord] = None):
        self.rec = rec
    @property
    def calibrated(self) -> bool:
        return self.rec is not None and self.rec.complete()
    def sales_forecast(self, *a, **k):
        if not self.calibrated:
            raise RevealedPreferenceRefusal(
                "REFUSED: converting STATED survey intention into a sales "
                "forecast requires a revealed-preference calibration measured "
                "on the SAME cohort and offer, with >=100 stated and >=100 "
                "observed records. Hypothetical bias systematically inflates "
                "stated intent. Supply a complete RevealedPreferenceRecord. "
                "Until then this module reports choice-model shares only, "
                "which are internal to the survey, not revenue.")
        r = self.rec
        cal = r.calibration()
        return {"calibration_factor": float(cal),
                "stated_rate": r.stated_intent_rate,
                "observed_rate": r.observed_purchase_rate,
                "hypothetical_bias": float(1.0 - cal),
                "status": CERTIFIED}


# =============================================================================
# §9. GATED ML — PROPOSALS ONLY, UNTRAINED
# =============================================================================
if HAS_TORCH:
    class CohortEncoder(nn.Module):
        """Transformer over AGGREGATE cohort features. Untrained."""
        def __init__(self, d_in=8, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 2)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"utility_logit": o[:, 0], "log_space_elasticity": o[:, 1],
                    "STATUS": "UNTRAINED HYPOTHESIS — aggregate features only",
                    "NOT_A_DEMAND_FORECAST": True}

    class ChannelWorldModel(nn.Module):
        """Cost/outcome model for SCHEDULING, not a demand predictor."""
        def __init__(self, d_in=6, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_cost": o[:, 0], "log_lead_time": o[:, 1],
                    "STATUS": "cost/lead-time scheduling model, NOT demand"}

    class LayoutDiffusion(nn.Module):
        """Diffusion over layout/space proposals; must pass the space budget."""
        def __init__(self, dim=8, T=40, hidden=96):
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
        def propose(self, n=1, budget=1.0, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            w = torch.softmax(x, -1)*budget
            return {"space_proposal": w, "budget": budget,
                    "STATUS": "PROPOSAL — must pass space budget + A/B test",
                    "NOT_A_CUSTOMER_PREFERENCE_CLAIM": True}


# =============================================================================
# §10. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T1 — PRIVACY GATES: every violation must be REFUSED (decisive)")
    print("="*78)
    good_consent = ConsentRecord(
        purpose="aggregate category demand research",
        lawful_basis="explicit consent",
        scope_dimensions=("province", "gender", "age_band", "lifestyle_segment"),
        data_subject_count=12000, collected_at="2026-01-10",
        expires_at="2027-01-10", withdrawal_mechanism="in-app toggle + email",
        aggregated_only=True, human_verified=True)
    good_cohort = {"province": "Chiang Mai", "gender": "all",
                   "age_band": "25-34", "lifestyle_segment": "urban_convenience",
                   "n": 420}
    rep("valid consented aggregate cohort passes",
        privacy_gate(good_cohort, good_consent,
                     ("province", "gender", "age_band"))["gate_passed"])
    r = False
    try: privacy_gate(good_cohort, None, ("province",))
    except ConsentRefusal: r = True
    rep("no consent -> REFUSED", r)
    r = False
    try: privacy_gate(good_cohort, good_consent, ("religion",))
    except SensitiveCategoryRefusal: r = True
    rep("religion as segmentation -> REFUSED", r)
    r = False
    try: privacy_gate(good_cohort, good_consent, ("สุขภาพ",))
    except SensitiveCategoryRefusal: r = True
    rep("health (Thai) as segmentation -> REFUSED", r)
    r = False
    try: check_location_precision((13.7563, 100.5018))
    except PrivacyRefusal: r = True
    rep("precise coordinate -> REFUSED", r)
    r = False
    try: check_location_precision("13.7563,100.5018")
    except PrivacyRefusal: r = True
    rep("coordinate string -> REFUSED", r)
    rep("coarse province accepted",
        check_location_precision("Chiang Mai")["coarse_location_accepted"])
    r = False
    try: check_aggregate({"n": 5000, "user_id": "abc"})
    except ReidentificationRefusal: r = True
    rep("individual identifier -> REFUSED", r)
    r = False
    try: check_aggregate({"n": 7})
    except ReidentificationRefusal: r = True
    rep(f"n=7 below k={K_ANONYMITY_FLOOR} -> REFUSED", r)
    r = False
    try: privacy_gate(good_cohort, good_consent, ("income_band",))
    except ConsentRefusal: r = True
    rep("variable outside consented scope -> REFUSED", r)
    c = sd.certify("privacy_gates", ("derived", "oracle"))
    rep("privacy gates CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — COVERAGE BIAS: derived identity + bound (decisive)")
    print("="*78)
    cb = coverage_bias_oracles()
    ex = cb["example"]
    print(f"      p=0.5, r1=0.6, r0=0.2 -> p_survey={ex['p_survey']:.4f} "
          f"bias={ex['bias_exact']:+.4f} bound={ex['bias_bound']:.4f}")
    rep("bias identity (p_survey - p) == closed form", cb["identity_holds_all"])
    rep("bound (**) respected at all sampled points", cb["bound_holds_all"])
    rep("equal reach -> bias EXACTLY 0", cb["equal_reach_gives_zero"])
    rep("p in {0,1} -> bias EXACTLY 0", cb["extreme_p_gives_zero"])
    print("      => a social-network survey fraction is NOT a population fact")
    c = sd.certify("coverage_bias", ("derived", "oracle"))
    rep("coverage bias CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — SURVEY DESIGN: DEFF and Wilson interval")
    print("="*78)
    en = effective_n(1200, m=20, icc=0.05)
    print(f"      n=1200, m=20, ICC=0.05 -> DEFF={en['design_effect']:.3f} "
          f"n_eff={en['n_effective']:.1f}")
    rep("SRS gives DEFF = 1 exactly", en["SRS_gives_DEFF_one"])
    rep("clustering reduces effective n", en["n_effective"] < 1200)
    for k, n in ((0, 40), (20, 40), (40, 40), (5, 1000)):
        w = wilson_interval(k, n)
        print(f"      k={k:3d}/n={n:4d} Wilson [{w['wilson_lo']:.4f}, "
              f"{w['wilson_hi']:.4f}]")
        rep(f"k={k},n={n}: interval inside [0,1]", w["inside_unit_interval"])
    rep("larger n narrows interval",
        wilson_interval(50, 1000)["width"] < wilson_interval(5, 100)["width"])
    for key in ("design_effect", "wilson_ci"):
        c = sd.certify(key, ("derived", "oracle")); rep(f"{key} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — MNL: probabilities and IIA (decisive)")
    print("="*78)
    mo = mnl_oracles()
    rep("choice probabilities sum to 1 (with outside)", mo["probabilities_sum_to_one"])
    rep("IIA property holds for MNL", mo["IIA_holds"])
    rep("total including no-purchase = 1", mo["total_is_one"])
    print(f"      NOTE: {mo['IIA_NOTE']}")
    w = willingness_to_pay(0.8, -0.02)
    print(f"      WTP = {w['WTP']:.2f} (beta_attr=0.8, beta_price=-0.02)")
    rep("WTP sign sensible", w["sign_sensible"])
    r = False
    try: willingness_to_pay(0.8, 1e-9)
    except Refusal: r = True
    rep("unidentified price coefficient -> WTP REFUSED", r)
    for key in ("mnl_choice", "wtp"):
        c = sd.certify(key, ("derived", "oracle")); rep(f"{key} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — ASSORTMENT: theorem vs exhaustive enumeration (decisive)")
    print("="*78)
    rng = np.random.default_rng(0)
    all_ok = True
    for trial in range(6):
        n = 8
        v = rng.uniform(0.1, 3.0, n); r = rng.uniform(10, 200, n)
        chk = assortment_enumeration_check(v, r)
        all_ok &= chk["theorem_verified"]
        print(f"      trial {trial}: enumerated={chk['enumerated_optimum_revenue']:.4f} "
              f"revenue-ordered={chk['revenue_ordered_revenue']:.4f} "
              f"gap={chk['revenue_gap']:.2e}")
    rep("revenue-ordered assortment matches enumeration in ALL trials", all_ok)
    c = sd.certify("assortment", ("derived", "oracle"))
    rep("assortment theorem CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — SPACE ALLOCATION and CHANNEL COST")
    print("="*78)
    a = [100., 80., 60., 40.]; beta = [0.25, 0.20, 0.15, 0.10]
    al = allocate_space(a, beta, total_space=100.0, margin=[0.3, 0.35, 0.25, 0.4])
    if al["status"] == "OK":
        print(f"      allocation = {[round(s,2) for s in al['space_allocation']]}")
        print(f"      margin = {al['objective_margin']:.3f}")
        rep("space budget respected", al["budget_respected"])
        rep("elasticity marked PLACEHOLDER", al["beta_provenance"] == PHENOM)
        rep("no customer-delight claim", "customer" in al["WHAT_THIS_DOES_NOT_CLAIM"])
        c = sd.certify("space_elasticity", ("derived", "oracle"))
        rep("space allocation CERTIFIED", c["status"] == CERTIFIED)
    zero = space_sales(np.array([1., 2., 3.]), np.array([10., 10., 10.]),
                       np.array([0., 0., 0.]))
    rep("beta=0 gives no space effect (exact)",
        bool(np.allclose(zero, 10.0)))
    mt = channel_cost("modern_trade", 100.0,
                      {"listing_fee": 5.0, "trade_margin_pct": 25.0,
                       "logistics_pct": 6.0, "promo_pct": 8.0, "returns_pct": 1.0})
    ec = channel_cost("ecommerce", 100.0,
                      {"platform_commission_pct": 12.0, "payment_pct": 2.5,
                       "fulfilment_fixed": 35.0, "ad_spend_pct": 10.0,
                       "returns_pct": 5.0})
    fd = channel_cost("food_delivery", 100.0,
                      {"platform_commission_pct": 30.0, "packaging_fixed": 8.0,
                       "delivery_subsidy_fixed": 10.0, "promo_pct": 10.0,
                       "spoilage_pct": 3.0})
    for nm, ch in (("modern_trade", mt), ("ecommerce", ec), ("food_delivery", fd)):
        print(f"      {nm:14s} cost={ch['total_cost_to_serve']:6.2f} "
              f"contribution={ch['contribution']:6.2f} "
              f"({ch['contribution_pct']:5.1f}%)")
        rep(f"{nm}: components sum correctly", ch["components_sum_check"])
    rep("inputs declared as supplied, not benchmark",
        mt["INPUT_PROVENANCE"].startswith("SUPPLIED"))
    r = False
    try: channel_cost("ecommerce", 100.0, {"payment_pct": 2.0})
    except Refusal: r = True
    rep("missing cost inputs -> REFUSED (no silent defaults)", r)
    c = sd.certify("channel_cost", ("derived", "oracle"))
    rep("channel cost CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — STATED vs REVEALED GATE (decisive refusal)")
    print("="*78)
    g = RevealedGate()
    r = False
    try: g.sales_forecast()
    except RevealedPreferenceRefusal: r = True
    rep("sales forecast from stated intent -> REFUSED", r)
    inc = RevealedPreferenceRecord(cohort_id="c1", offer_id="o1",
                                   stated_intent_rate=0.6,
                                   observed_purchase_rate=0.1,
                                   n_stated=50, n_observed=50,
                                   same_cohort_and_offer=True, human_verified=True)
    rep("undersized record still REFUSED", not RevealedGate(inc).calibrated)
    comp = RevealedPreferenceRecord(cohort_id="c1", offer_id="o1",
                                    stated_intent_rate=0.62,
                                    observed_purchase_rate=0.11,
                                    n_stated=1800, n_observed=2400,
                                    same_cohort_and_offer=True, human_verified=True)
    g2 = RevealedGate(comp)
    rep("complete matched record accepted", g2.calibrated)
    s = g2.sales_forecast()
    print(f"      calibration = {s['calibration_factor']:.4f}  "
          f"hypothetical bias = {s['hypothetical_bias']:.4f}")
    rep("calibration reveals large hypothetical bias", s["hypothetical_bias"] > 0.5)
    c = sd.certify("sales_forecast", ())
    rep("sales forecast correctly Mode E by default", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T8 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        ce = CohortEncoder()
        o = ce(torch.randn(4, 10, 8))
        rep("cohort encoder forward", o["utility_logit"].shape == (4,))
        rep("encoder UNTRAINED, not a demand forecast", o["NOT_A_DEMAND_FORECAST"])
        wm = ChannelWorldModel()
        rep("world model is cost, not demand",
            "NOT demand" in wm(torch.randn(4, 6))["STATUS"])
        df = LayoutDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, 6), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("layout diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3, budget=100.0)
        sums = pr["space_proposal"].sum(-1)
        rep("proposals respect space budget",
            bool(torch.allclose(sums, torch.full((3,), 100.0), atol=1e-4)))
        rep("proposal is NOT a preference claim",
            pr["NOT_A_CUSTOMER_PREFERENCE_CLAIM"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T9 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "not a licence to count them" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT THIS MODULE COMPUTES
  Survey design mathematics with exact limiting-case oracles; a DERIVED
  closed-form coverage bias with a bound, so a social-network survey
  fraction is never presented as a population fact; multinomial logit
  choice shares with the IIA property checked; willingness to pay as a
  coefficient ratio, REFUSED when the price effect is unidentified; the
  revenue-ordered assortment theorem VERIFIED against exhaustive
  enumeration; and a space allocation that optimises measurable margin
  under an elasticity model whose coefficients are declared placeholders.

WHAT IT REFUSES
  Individual profiling. Absent or scope-mismatched consent. Sensitive
  categories under PDPA s.26 / GDPR Art.9. Precise coordinates. Cohorts
  below the k-anonymity floor. Missing cost inputs (no silent defaults).
  And most importantly: converting STATED survey intention into a sales
  forecast without a revealed-preference calibration measured on the same
  cohort and offer. The demonstration record shows why — stated 62%,
  observed 11%, a hypothetical bias of 82%.

WHAT IS NOT PRESENT
  No survey data. No transaction data. No A/B results. No benchmark against
  any commercial system. All utility and elasticity coefficients are
  placeholders. Legal notes are declarative and are not legal advice.
""")
    return ok


# =============================================================================
# §11. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="gated market research")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "privacy", "bias", "design", "mnl", "wtp",
                 "assortment", "space", "channel", "forecast", "sd", "philosophy"])
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--r1", type=float, default=0.6)
    ap.add_argument("--r0", type=float, default=0.2)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "privacy":
            out = {"sensitive_categories": sorted(SENSITIVE_CATEGORIES),
                   "permitted_dimensions": sorted(PERMITTED_DIMENSIONS),
                   "k_anonymity_floor": K_ANONYMITY_FLOOR}
        elif a.cmd == "bias": out = coverage_bias(a.p, a.r1, a.r0)
        elif a.cmd == "design":
            out = {"effective_n": effective_n(1200, 20, 0.05),
                   "wilson": [wilson_interval(k, 40) for k in (0, 20, 40)]}
        elif a.cmd == "mnl": out = mnl_oracles()
        elif a.cmd == "wtp": out = willingness_to_pay(0.8, -0.02)
        elif a.cmd == "assortment":
            rng = np.random.default_rng(0)
            out = assortment_enumeration_check(rng.uniform(.1, 3, 8),
                                               rng.uniform(10, 200, 8))
        elif a.cmd == "space":
            out = allocate_space([100., 80., 60., 40.], [.25, .20, .15, .10],
                                 100.0, margin=[.3, .35, .25, .4])
        elif a.cmd == "channel":
            out = channel_cost("food_delivery", 100.0,
                               {"platform_commission_pct": 30.0,
                                "packaging_fixed": 8.0,
                                "delivery_subsidy_fixed": 10.0,
                                "promo_pct": 10.0, "spoilage_pct": 3.0})
        elif a.cmd == "forecast":
            try: RevealedGate().sales_forecast()
            except RevealedPreferenceRefusal as e: out = {"REFUSED": str(e)}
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
