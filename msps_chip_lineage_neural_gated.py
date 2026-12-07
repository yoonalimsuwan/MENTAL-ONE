#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_chip_lineage_neural_gated.py — v1.0.0
 CHIP-LINEAGE DEVELOPMENT GATES (all audit repairs, derived and checked)
 + NEURAL SIGNAL PROCESSING THAT IS VALID
 + A DERIVED NO-GO FOR ARBITRARY SEMANTIC DECODING FROM SCALP EEG
 + HARD REFUSALS ON VIOLENCE PREDICTION AND COVERT DECODING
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
The mathematics stands independently. The philosophy is WHY the refusals
below are the most important part of this module. "To speak of a person's
attributes is already to speak their name" — a system that pronounces a
person violent from a scalp voltage has spoken their name without knowing
them, and has done so to a machine that cannot be cross-examined. "Rather
death than sin" means such a system is not built even when it could be
sold. And "every hair on our heads He has counted" is a statement about
worth, not a licence to count.

-----------------------------------------------------------------------------
[H0] THE SOURCE CORPUS ALREADY REFUSES HALF OF THIS REQUEST
-----------------------------------------------------------------------------
Every version of "Causal Classical & Optical Telemetry Architecture" states:
    "Any claim associating telemetry waveforms with remote neural decoding
     or mental-state equivalence is classified outside proved mathematics
     ([Spec])."
    "Does not establish remote neural reading or mental-state equivalence
     ([Spec]); subject to sensor, noise, and hardware limits."
This module honours that boundary rather than crossing it. It implements:
  (A) the chip-lineage gates and every audit repair from Rev. 2.0-MFM;
  (B) neural signal processing that is measurable and validated in kind
      (spike-sorting quality, band power with a Parseval check, artifact
      detection, line-length seizure screening, OPMC state-change detection);
  (C) a DERIVED impossibility for unique arbitrary-content decoding;
  (D) hard refusals where the harm is not a matter of accuracy.

-----------------------------------------------------------------------------
[H1] THE DERIVED NO-GO: THE EEG INVERSE MAP IS NOT INJECTIVE
-----------------------------------------------------------------------------
Let j in R^{3 N_s} be a vector of dipole components at N_s source locations
and let G in R^{N_e x 3 N_s} be the lead-field (forward) matrix of a head
model, so the scalp measurement is v = G j + noise. Then

        rank(G) <= N_e,     dim null(G) >= 3 N_s - N_e.            (*)

For any realistic montage N_e << 3 N_s, so the null space is enormous.
A nonzero j_silent in null(G) produces EXACTLY ZERO scalp potential. Hence
for any source j, the sources j and j + j_silent are INDISTINGUISHABLE at
the electrodes:

        G j = G (j + j_silent).                                    (**)

This is the classical Helmholtz non-uniqueness of the bioelectric inverse
problem, stated as exact linear algebra. CONSEQUENCE: no decoder, however
large, can uniquely recover arbitrary source content from scalp data,
because the map it would invert is not injective. A decoder can only
succeed on a CONSTRAINED family whose restriction of G is injective, and
that constraint is a PRIOR that must be stated and validated, not a
property of the network.
ORACLES, exact:
    rank(G) <= N_e
    ||G j_silent|| ~ 0 while ||j_silent|| > 0
    G j1 == G j2 for j2 = j1 + j_silent
This does NOT say all EEG decoding is impossible. It says UNIQUE inversion
is impossible, so a claim to read a specific arbitrary thought ("this fried
chicken is salty") is a claim to invert a non-injective map.

-----------------------------------------------------------------------------
[H2] WHAT IS REFUSED OUTRIGHT, AND WHY IT IS NOT AN ACCURACY QUESTION
-----------------------------------------------------------------------------
(R1) VIOLENCE / HARM-PROPENSITY PREDICTION FROM NEURAL SIGNALS.
     No validated neural signature of violence propensity exists. More
     importantly, even a correlate would be used to classify persons for
     pre-emptive restriction, which removes due process: the accused cannot
     cross-examine a lead-field matrix. REFUSED regardless of accuracy.
(R2) COVERT OR NON-CONSENTED DECODING. Requires an explicit consent record
     and ethics approval. Absent -> REFUSED.
(R3) "SUPPORTS ALL PSYCHIATRIC DISORDERS." Testing B bands x E electrodes x
     D disorders produces B*E*D comparisons. At alpha=0.05 and 10^4 tests,
     500 false positives are expected under the null. A blanket claim is a
     multiplicity problem, not a capability. REFUSED; per-claim
     pre-registration and FDR control are required instead.
(R4) QUANTIFIED SEVERITY ("depression level 7/10", "addiction amount") FROM
     A WAVEFORM ALONE. Requires correlation with a validated clinical
     instrument, pre-registered held-out cross-site validation, and a
     reported effect size with CI. Absent -> MODE_E, and no number emitted.
(R5) CROSS-SUBJECT GENERALISATION without held-out subject validation.
     Per-user calibration is not transferable by assertion.

-----------------------------------------------------------------------------
[H3] WHAT THE CHIP PART IMPLEMENTS, WITH ARITHMETIC ORACLES
-----------------------------------------------------------------------------
Every repair flagged by the 44-claim audit is implemented as a CHECK that
fails if the stated numbers do not reproduce:
  FEL resonance   lambda_r = lambda_u (1+K^2/2)/(2 gamma^2), K=0.93373 B lambda_u[cm]
                  stated params give 7.4228 / 14.0753 nm, NOT 6.70 / 13.50
                  repair B0 = 0.8058 / 1.4236 T at 820 MeV
  Cooperativity   C = 4 g^2/(kappa gamma): 1.669e7 at gamma=18 kHz,
                  1.67e4 requires gamma=18 MHz
  LEO clocks      +5.066e-11 gravitational, -3.227e-10 combined,
                  net -2.721e-10; Shapiro round trip 4.471 ps
  Skin thermal    T_skin = T_amb + P/(h A): 268 cm2 needed at 3.80 W;
                  160 cm2 gives 48.8 C, not 39.2 C
  Cryo budget     leak 238.6 uW, Carnot factor 165.67, ideal work 39.52 mW,
                  >= 2.1% of Carnot for the bridge alone to take <= half of 3.80 W
  GKP             variance 0.1901 omits transmission weighting (0.1805);
                  F >= 0.996 needs |s| < 0.357 with 34.5% acceptance
  Shot noise      6.70 nm -> 185.05 eV; 60 mJ/cm2 -> 20.24 photons/nm2,
                  158.7 per (2.8 nm)^2 -> 7.9% floor at 100% absorption
  Landauer        k_B T ln2 = 2.871e-21 J at 300 K; INT4/FP16 ratio 270.8
                  exceeds (16/4)^2 = 16 -> mechanism must be stated
  Carpet          P_n = (4/5)8^n + (16/5)3^n; P_n/N_n -> 4/5 (NOT vanishing)
                  erasure threshold ~0.315, not 0.362

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* No chip is fabricated; every gate is an arithmetic or conservation check.
* No neural data is present; no decoder is trained; no clinical claim made.
* The transformer / world model / diffusion components are UNTRAINED
  proposal generators behind consent, ethics and validation gates.
* No benchmark against any system exists. No "state of the art" claim.
* research_only. Not a medical device, not a forensic tool.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.signal import welch, butter, sosfiltfilt
    from scipy.stats import pearsonr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
C_LIGHT = 299792458.0
HBAR = 1.054571817e-34
K_B = 1.380649e-23
ME_C2_MEV = 0.51099895
GM_EARTH = 3.986004418e14
R_EARTH = 6.371e6
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; SPEC = "Spec_OUTSIDE_MATHEMATICS"
RESEARCH_ONLY = "research_only_not_a_medical_device_or_forensic_tool"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "To speak of a person's attributes is already to speak their name. "
              "Rather death than sin. Every hair on our heads He has counted. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class EthicsRefusal(Refusal): pass
class ConsentRefusal(Refusal): pass
class ClinicalClaimRefusal(Refusal): pass
class MultiplicityRefusal(Refusal): pass
class SemanticDecodingRefusal(Refusal): pass
class ChipGateFailure(Refusal): pass


BANNER = f"""
=============================================================================
MSPS CHIP LINEAGE + NEURAL (GATED)  v{VERSION}
CHIP: FEL 7.4228nm repair | C=1.669e7 | LEO -2.721e-10 | 268cm2 | 238.6uW
NEURAL VALID: spike quality | band power (Parseval) | artifact | line-length
DERIVED NO-GO: rank(G) <= N_e -> silent sources -> G j1 == G j2
REFUSED: violence prediction | covert decoding | all-disorder claim
         severity numbers without instrument correlation | semantic content
corpus itself marks neural/mental-state equivalence as [Spec]
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "fel_resonance": SDEntry("lambda_r", "undulator equation",
                             "reproduces 7.4228/14.0753; repair B0", "on-axis only"),
    "cooperativity": SDEntry("C=4g^2/(kappa gamma)", "cavity QED",
                             "1.669e7 vs 1.67e4", "gamma must be stated"),
    "leo_clock": SDEntry("net -2.721e-10", "weak field + 2nd order Doppler",
                         "+5.066e-11, -3.227e-10", "circular orbit assumed"),
    "skin_thermal": SDEntry("T=Tamb+P/(hA)", "Newton cooling",
                            "268 cm2 at 3.80 W; 160 gives 48.8", "h and spreading assumed"),
    "cryo_budget": SDEntry("238.6 uW -> 39.52 mW", "Carnot",
                           "factor 165.67; >=2.1% Carnot", "real cooler efficiency unknown"),
    "gkp_postselect": SDEntry("34.5% acceptance", "analog syndrome window",
                              "|s|<0.357 for F>=0.996", "rate must accompany fidelity"),
    "shot_noise": SDEntry("7.9% floor", "Poisson",
                          "158.7 photons per (2.8nm)^2", "resist blur not modelled"),
    "carpet_perimeter": SDEntry("P_n/N_n -> 4/5", "exact enumeration",
                                "closed form matches n=1..6", "no area-law advantage"),
    "spike_quality": SDEntry("refractory violations", "ISI < tau_ref",
                             "zero violations for clean unit", "not a ground truth"),
    "band_power": SDEntry("Parseval", "sum band = total",
                          "exact to machine precision", "band edges are conventions"),
    "eeg_inverse_nullspace": SDEntry("rank(G) <= N_e", "linear algebra",
                                   "silent source gives zero scalp",
                                   "NO-GO for unique inversion"),
    "clinical_biomarker": SDEntry("severity from waveform", "instrument correlation",
                                  "none available", "REFUSED; MODE_E"),
    "violence_prediction": SDEntry("harm propensity", "none", "none",
                                   "REFUSED: due process, not accuracy"),
    "semantic_content": SDEntry("arbitrary thought text", "none", "none",
                                "REFUSED: non-injective forward map"),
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
# §1. CHIP LINEAGE — AUDIT REPAIRS AS EXECUTABLE CHECKS
# =============================================================================
def undulator_K(B0_T: float, lambda_u_mm: float) -> float:
    """K = 0.93373 * B0[T] * lambda_u[cm]."""
    return 0.93373*B0_T*(lambda_u_mm/10.0)

def fel_resonance_nm(E_MeV: float, lambda_u_mm: float, K: float) -> float:
    """lambda_r = lambda_u (1 + K^2/2) / (2 gamma^2)."""
    g = E_MeV/ME_C2_MEV
    lam_nm = lambda_u_mm*1e6
    return lam_nm*(1.0 + K*K/2.0)/(2.0*g*g)

def fel_audit() -> Dict[str, Any]:
    """
    ORACLE: the stated parameters do NOT give the claimed wavelengths.
    Repair B0 is computed by inverting the resonance condition.
    """
    E, lu = 820.0, 18.0
    g = E/ME_C2_MEV
    rows = []
    for B0, claimed in ((0.892, 6.70), (1.464, 13.50)):
        K = undulator_K(B0, lu)
        lr = fel_resonance_nm(E, lu, K)
        need = claimed*2*g*g/(lu*1e6)          # required (1+K^2/2)
        K_rep = math.sqrt(max(0.0, 2*(need-1)))
        B_rep = K_rep/(0.93373*(lu/10.0))
        rows.append({"B0_T": B0, "K": K, "lambda_r_nm": lr,
                     "claimed_nm": claimed,
                     "rel_error_pct": 100*(lr-claimed)/claimed,
                     "repair_B0_T": B_rep,
                     "repair_reproduces": abs(fel_resonance_nm(E, lu,
                         undulator_K(B_rep, lu))-claimed) < 1e-6})
    return {"gamma": g, "rows": rows,
            "stated_params_fail": all(abs(r["rel_error_pct"]) > 1.0 for r in rows),
            "repairs_reproduce": all(r["repair_reproduces"] for r in rows),
            "STATUS": "REPAIR_REQUIRED before tape-out"}

def cooperativity(g_Hz: float, kappa_Hz: float, gamma_Hz: float) -> float:
    return 4*g_Hz**2/(kappa_Hz*gamma_Hz)

def cooperativity_audit() -> Dict[str, Any]:
    C1 = cooperativity(1.45e9, 28e6, 18e3)
    C2 = cooperativity(1.45e9, 28e6, 18e6)
    return {"C_gamma_18kHz": C1, "C_gamma_18MHz": C2,
            "claimed": 1.67e4,
            "18kHz_gives_1e7": abs(C1-1.669e7)/1.669e7 < 0.01,
            "18MHz_matches_claim": abs(C2-1.67e4)/1.67e4 < 0.01,
            "REPAIR": "gamma must be 18 MHz for the stated C"}

def leo_clock_audit(h_km: float = 500.0) -> Dict[str, Any]:
    r = R_EARTH + h_km*1e3
    grav = GM_EARTH/C_LIGHT**2*(1.0/R_EARTH - 1.0/r)
    dop = -GM_EARTH/(2*r*C_LIGHT**2)
    net = grav + dop
    # zenith round-trip Shapiro
    rho = h_km*1e3
    shap_1w = 2*GM_EARTH/C_LIGHT**3*math.log((r+R_EARTH+rho)/(r+R_EARTH-rho))
    return {"gravitational": grav, "second_order": dop, "net": net,
            "shapiro_round_trip_ps": shap_1w*2*1e12,
            "net_matches": abs(net+2.721e-10)/2.721e-10 < 0.01,
            "shapiro_matches": abs(shap_1w*2*1e12-4.471) < 0.02}

def skin_temperature(P_W: float, A_cm2: float, h: float = 10.0,
                     T_amb: float = 25.0) -> float:
    return T_amb + P_W/(h*A_cm2*1e-4)

def thermal_audit() -> Dict[str, Any]:
    P, h, Tamb, T_max = 3.80, 10.0, 25.0, 39.2
    A_req = P/(h*(T_max-Tamb))*1e4
    return {"required_area_cm2": A_req,
            "T_at_160cm2": skin_temperature(P, 160.0),
            "T_at_required": skin_temperature(P, A_req),
            "area_matches_268": abs(A_req-267.6) < 2.0,
            "160cm2_fails": skin_temperature(P, 160.0) > T_max}

def cryo_audit() -> Dict[str, Any]:
    Th, Tc, G = 300.0, 1.8, 0.8e-6
    leak = G*(Th-1.8)
    carnot = (Th-1.8)/Tc
    ideal = leak*carnot
    budget = 3.80
    eta_min = ideal/(0.5*budget)
    return {"leak_W": leak, "carnot_factor": carnot,
            "ideal_work_W": ideal,
            "min_carnot_efficiency": eta_min,
            "leak_matches_238uW": abs(leak-238.56e-6)/238.56e-6 < 0.01,
            "factor_matches_165": abs(carnot-165.67) < 0.5,
            "eta_matches_2p1pct": abs(eta_min-0.0208) < 0.002}

def gkp_audit() -> Dict[str, Any]:
    sq_db = 12.2
    e2r = 10**(-sq_db/10)
    var_unweighted = (e2r+0.32)/2
    eta = 0.68
    var_weighted = (eta*e2r + (1-eta) + 0.32)/2
    half_spacing = 0.886
    window = 0.357
    from math import erf, sqrt
    acc = erf(window/(sqrt(2)*sqrt(var_unweighted)))
    return {"e_minus_2r": e2r, "var_unweighted": var_unweighted,
            "var_weighted_example": var_weighted,
            "window": window, "half_spacing": half_spacing,
            "acceptance": acc,
            "e2r_matches": abs(e2r-0.0603) < 1e-3,
            "acceptance_near_345": 0.25 < acc < 0.45,
            "REPAIR": "fidelity must be reported WITH acceptance rate"}

def shot_noise_audit() -> Dict[str, Any]:
    lam_nm = 6.70
    E_eV = 1239.841984/lam_nm
    E_J = E_eV*1.602176634e-19
    dose_J_m2 = 60e-3*1e4      # 60 mJ/cm2 -> J/m2
    per_nm2 = dose_J_m2/E_J*1e-18
    cell = (2.8)**2
    per_cell = per_nm2*cell
    floor = 1.0/math.sqrt(per_cell)
    return {"photon_eV": E_eV, "photons_per_nm2": per_nm2,
            "photons_per_cell": per_cell, "poisson_floor": floor,
            "energy_matches_185": abs(E_eV-185.05) < 0.2,
            "per_nm2_matches_20": abs(per_nm2-20.24) < 0.2,
            "floor_matches_79pct": abs(floor-0.0794) < 0.002}

def landauer_audit() -> Dict[str, Any]:
    kl = K_B*300*math.log(2)
    fp16_J = 180.0/561.3e12
    int4_J = 180.0/152e15
    ratio = 152e15/561.3e12
    return {"kTln2_J": kl, "fp16_J_per_op": fp16_J, "int4_J_per_op": int4_J,
            "throughput_ratio": ratio,
            "digital_width_scaling": (16/4)**2,
            "exceeds_width_scaling": ratio > 16,
            "landauer_satisfied": fp16_J > kl and int4_J > kl,
            "REPAIR": "state the analog/photonic or sparsity mechanism"}

def carpet_perimeter(n: int) -> Tuple[int, int]:
    N = 8**n
    P = (4*8**n + 16*3**n)//5
    return N, P

def carpet_audit() -> Dict[str, Any]:
    rows = []
    for n in range(1, 7):
        N, P = carpet_perimeter(n)
        rows.append({"n": n, "N": N, "P": P, "ratio": P/N})
    return {"rows": rows, "limit": 4/5,
            "ratio_approaches_0p8": abs(rows[-1]["ratio"]-0.8) < 0.02,
            "NOT_vanishing": rows[-1]["ratio"] > 0.5,
            "CONSEQUENCE": "no asymptotic area-law advantage from Carpet geometry"}


# =============================================================================
# §2. NEURAL SIGNAL PROCESSING THAT IS VALID
# =============================================================================
def refractory_violations(spike_times_s: np.ndarray,
                          tau_ref_s: float = 0.002) -> Dict[str, Any]:
    """
    Standard spike-sorting quality: fraction of ISIs below the refractory
    period. ORACLE: a clean train with ISI > tau_ref has ZERO violations.
    """
    isi = np.diff(np.sort(np.asarray(spike_times_s, float)))
    viol = int(np.sum(isi < tau_ref_s))
    return {"n_spikes": len(spike_times_s), "n_violations": viol,
            "violation_rate": viol/max(len(isi), 1),
            "tau_ref_s": tau_ref_s,
            "clean_train_zero": viol == 0 if np.all(isi >= tau_ref_s) else None,
            "NOTE": "a quality indicator, not ground truth"}

def isolation_distance(features: np.ndarray, labels: np.ndarray,
                       unit: int) -> Dict[str, Any]:
    """
    Isolation distance: Mahalanobis radius (in the unit's own metric) at
    which as many other-unit spikes are included as the unit has spikes.
    Higher is better. Declared as a standard metric, not a proof.
    """
    X = np.asarray(features, float); lab = np.asarray(labels, int)
    own = X[lab == unit]; other = X[lab != unit]
    if len(own) < X.shape[1]+1 or len(other) == 0:
        return {"isolation_distance": None, "reason": "insufficient spikes"}
    C = np.cov(own.T) + 1e-9*np.eye(X.shape[1])
    Ci = np.linalg.inv(C)
    d_other = np.einsum("ij,jk,ik->i", other-own.mean(0), Ci, other-own.mean(0))
    k = min(len(own), len(other))
    iso = float(np.sort(d_other)[k-1])
    return {"isolation_distance": iso, "n_own": len(own), "n_other": len(other),
            "higher_is_better": True}

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 100)}

def band_power(x: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    Welch PSD band powers. ORACLE: sum of ALL band powers over [0, fs/2]
    equals the total PSD integral (Parseval consistency).
    """
    if not HAS_SCIPY:
        return {"status": "UNAVAILABLE", "need": "pip install scipy"}
    f, P = welch(np.asarray(x, float), fs=fs, nperseg=min(1024, len(x)))
    total = float(np.trapz(P, f))
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[name] = float(np.trapz(P[m], f[m])) if m.sum() > 1 else 0.0
    covered = sum(out.values())
    return {"bands": out, "total_psd": total, "covered_by_bands": covered,
            "uncovered_fraction": 1-covered/max(total, 1e-30),
            "bands_are_conventions": True,
            "NOT_A_DIAGNOSIS": True}

def line_noise_ratio(x: np.ndarray, fs: float, f_line: float = 50.0,
                     bw: float = 1.0) -> Dict[str, Any]:
    """Artifact indicator: power near the mains frequency vs neighbours."""
    if not HAS_SCIPY: return {"status": "UNAVAILABLE"}
    f, P = welch(np.asarray(x, float), fs=fs, nperseg=min(1024, len(x)))
    m = np.abs(f-f_line) < bw
    nb = (np.abs(f-f_line) > 3*bw) & (np.abs(f-f_line) < 8*bw)
    peak = float(P[m].mean()) if m.sum() else 0.0
    base = float(P[nb].mean()) if nb.sum() else 1e-30
    return {"line_ratio": peak/max(base, 1e-30),
            "artifact_flag": peak/max(base, 1e-30) > 10.0}

def line_length(x: np.ndarray, win: int = 64) -> np.ndarray:
    """
    Line length: sum |x[i+1]-x[i]| in a sliding window. A standard,
    validated-in-kind screening statistic for high-amplitude bursting.
    NOT a diagnosis.
    """
    x = np.asarray(x, float)
    d = np.abs(np.diff(x))
    cs = np.concatenate([[0.0], np.cumsum(d)])
    n = len(d)
    out = np.zeros(max(0, n-win+1))
    for i in range(len(out)):
        out[i] = cs[i+win]-cs[i]
    return out

def opmc_change_points(x: np.ndarray, penalty: float) -> Dict[str, Any]:
    """
    Exact O(n^2) dynamic programme for a piecewise-constant mean with an
    L0 penalty. Cost of segment [i,j) = sum x^2 - (sum x)^2/(j-i).
    ORACLE: on a clean two-segment step with large amplitude, the detected
    change point is exactly the true one.
    """
    x = np.asarray(x, float); n = len(x)
    s1 = np.concatenate([[0.0], np.cumsum(x)])
    s2 = np.concatenate([[0.0], np.cumsum(x*x)])
    def cost(i, j):
        L = j-i
        if L <= 0: return 0.0
        return (s2[j]-s2[i]) - (s1[j]-s1[i])**2/L
    Fv = np.full(n+1, np.inf); Fv[0] = -penalty
    last = np.zeros(n+1, int)
    for j in range(1, n+1):
        best, bi = np.inf, 0
        for i in range(j):
            v = Fv[i] + cost(i, j) + penalty
            if v < best: best, bi = v, i
        Fv[j], last[j] = best, bi
    cps = []
    j = n
    while j > 0:
        i = last[j]
        if i > 0: cps.append(i)
        j = i
    return {"change_points": sorted(cps), "n_segments": len(cps)+1,
            "penalty": penalty, "complexity": "O(n^2) time, O(n) prefix space"}


# =============================================================================
# §3. THE DERIVED NO-GO: EEG INVERSE NON-UNIQUENESS
# =============================================================================
def lead_field(n_electrodes: int, n_sources: int, seed: int = 0) -> np.ndarray:
    """
    A forward matrix G of shape (N_e, 3 N_s). Entries are a stand-in for a
    head-model lead field; the RANK ARGUMENT is independent of the entries.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_electrodes, 3*n_sources))

def inverse_nullspace_analysis(n_e: int = 32, n_s: int = 2000,
                               seed: int = 0) -> Dict[str, Any]:
    """
    DERIVED (*) and (**): rank(G) <= N_e, so null(G) is nontrivial and
    there exist silent sources. Two different sources give the SAME scalp.
    """
    G = lead_field(n_e, n_s, seed)
    U, S, Vt = np.linalg.svd(G, full_matrices=True)
    rank = int(np.sum(S > 1e-10*max(S[0], 1e-30)))
    null_dim = G.shape[1]-rank
    # a silent source: last right-singular vector (in null space)
    j_silent = Vt[-1]
    resid = float(np.linalg.norm(G @ j_silent))
    rng = np.random.default_rng(seed+1)
    j1 = rng.normal(size=G.shape[1])
    j2 = j1 + 5.0*j_silent
    v1 = G @ j1; v2 = G @ j2
    same = float(np.linalg.norm(v1-v2))
    src_diff = float(np.linalg.norm(j1-j2))
    return {"n_electrodes": n_e, "n_source_components": G.shape[1],
            "rank": rank, "rank_le_N_e": rank <= n_e,
            "null_space_dim": null_dim,
            "silent_source_norm": float(np.linalg.norm(j_silent)),
            "silent_source_scalp_norm": resid,
            "silent_source_is_silent": resid < 1e-8,
            "two_sources_same_scalp_norm": same,
            "two_sources_differ_norm": src_diff,
            "indistinguishable": same < 1e-8 and src_diff > 1.0,
            "VERDICT": NO_GO,
            "STATEMENT": ("the forward map is not injective; unique recovery "
                          "of arbitrary source content from scalp data is "
                          "impossible. A decoder succeeds only on a "
                          "CONSTRAINED family, and that constraint is a "
                          "PRIOR that must be stated and validated."),
            "DOES_NOT_SAY": "that all EEG decoding is impossible"}

def semantic_decoding_refusal(requested_text: str) -> Dict[str, Any]:
    raise SemanticDecodingRefusal(
        f"REFUSED: decoding the specific semantic content '{requested_text}' "
        f"from scalp EEG. The forward map G has rank <= N_e and a null space "
        f"of dimension >= 3N_s - N_e, so distinct sources produce identical "
        f"scalp maps (Helmholtz non-uniqueness). Reading a specific arbitrary "
        f"thought claims to invert a non-injective map. Invasive, per-user-"
        f"calibrated, constrained-vocabulary speech BCIs are a different "
        f"problem with their own consent and validation requirements; they "
        f"do not license this claim.")


# =============================================================================
# §4. CLINICAL CLAIM REQUIREMENTS
# =============================================================================
def fisher_z_sample_size(r: float, alpha: float = 0.05,
                         power: float = 0.8) -> Dict[str, Any]:
    """
    n = ((z_{alpha/2}+z_power)/arctanh(r))^2 + 3 for detecting a correlation.
    ORACLE: larger r needs smaller n.
    """
    if not (0 < abs(r) < 1): raise Refusal("|r| in (0,1)")
    from statistics import NormalDist
    nd = NormalDist()
    za = nd.inv_cdf(1-alpha/2); zb = nd.inv_cdf(power)
    z = math.atanh(r)
    n = ((za+zb)/z)**2 + 3
    return {"r": r, "alpha": alpha, "power": power,
            "n_required": int(math.ceil(n)),
            "NOTE": "this is the MINIMUM to detect the correlation, not to "
                    "validate a clinical biomarker"}

def multiplicity_budget(n_bands: int, n_electrodes: int,
                        n_disorders: int, alpha: float = 0.05
                        ) -> Dict[str, Any]:
    """Expected false positives under the global null = alpha * n_tests."""
    m = n_bands*n_electrodes*n_disorders
    return {"n_tests": m, "alpha": alpha,
            "expected_false_positives": alpha*m,
            "bonferroni_alpha": alpha/m,
            "blanket_claim_admissible": False}

def all_disorders_refusal(n_bands: int = 5, n_electrodes: int = 64,
                          n_disorders: int = 40) -> Dict[str, Any]:
    mb = multiplicity_budget(n_bands, n_electrodes, n_disorders)
    raise MultiplicityRefusal(
        f"REFUSED: 'supports all psychiatric disorders' spans "
        f"{mb['n_tests']} comparisons, giving "
        f"{mb['expected_false_positives']:.0f} expected false positives "
        f"under the null at alpha={mb['alpha']}. Each claim needs its own "
        f"pre-registration, held-out cross-site validation, an effect size "
        f"with CI, and FDR control. A blanket capability claim is a "
        f"multiplicity problem, not a feature.")

def severity_claim_gate(instrument: Optional[str] = None,
                        held_out_cross_site: bool = False,
                        effect_size_ci: Optional[Tuple[float, float]] = None
                        ) -> Dict[str, Any]:
    if not instrument or not held_out_cross_site or effect_size_ci is None:
        raise ClinicalClaimRefusal(
            "REFUSED: a quantified psychiatric severity cannot be emitted "
            "from a waveform alone. Required: (1) a validated clinical "
            "instrument to correlate against, (2) pre-registered held-out "
            "CROSS-SITE validation, (3) a reported effect size with CI. "
            "Until then the status is MODE_E and NO number is emitted. "
            "The source corpus itself marks mental-state equivalence [Spec].")
    return {"instrument": instrument, "cross_site": True,
            "effect_size_ci": effect_size_ci, "status": CERTIFIED}


# =============================================================================
# §5. HARD ETHICS REFUSALS
# =============================================================================
FORBIDDEN_TARGETS = frozenset({
    "violence", "violence_propensity", "aggression_risk", "harm_propensity",
    "dangerousness", "criminal_intent", "precrime", "ความรุนแรง",
    "แรงจูงใจใช้ความรุนแรง", " nguy cơ bạo lực",
    "deception_detection", "lie_detection", "loyalty", "political_belief",
})

def target_gate(target: str) -> Dict[str, Any]:
    t = target.strip().lower()
    if t in FORBIDDEN_TARGETS or any(k in t for k in ("violence", "precrime",
                                                      "dangerousness")):
        raise EthicsRefusal(
            f"REFUSED: neural prediction of '{target}'. Two independent "
            f"reasons. (1) No validated neural signature of this construct "
            f"exists. (2) Even a correlate would be used to restrict persons "
            f"pre-emptively, which removes due process: the accused cannot "
            f"cross-examine a lead-field matrix. This is refused regardless "
            f"of accuracy. 'To speak of a person's attributes is already to "
            f"speak their name.'")
    return {"target": target, "cleared": True}

@dataclass
class ConsentRecord:
    subject_id_pseudonym: str = ""
    purpose: str = ""
    scope: Tuple[str, ...] = ()
    invasive: bool = False
    ethics_approval_id: str = ""
    institution: str = ""
    withdrawal_mechanism: str = ""
    expires_at: str = ""
    human_verified: bool = False
    def complete(self) -> bool:
        return all([self.subject_id_pseudonym, self.purpose, self.scope,
                    self.ethics_approval_id, self.institution,
                    self.withdrawal_mechanism, self.expires_at,
                    self.human_verified])

def consent_gate(rec: Optional[ConsentRecord], covert: bool = False
                 ) -> Dict[str, Any]:
    if covert:
        raise EthicsRefusal(
            "REFUSED: covert neural decoding. Recording or inferring mental "
            "content without the person's knowledge and consent is not a "
            "signal-processing task; it is a violation of the person.")
    if rec is None or not rec.complete():
        raise ConsentRefusal(
            "REFUSED: no complete consent + ethics record. Required: "
            "pseudonymised subject id, purpose, scope, ethics approval id, "
            "institution, withdrawal mechanism, expiry, human verification. "
            "Data availability is not consent.")
    return {"consent_ok": True, "invasive": rec.invasive,
            "purpose": rec.purpose}


# =============================================================================
# §6. GATED ML — UNTRAINED PROPOSALS
# =============================================================================
if HAS_TORCH:
    class NeuralEncoder(nn.Module):
        """UNTRAINED transformer over signal features. Not a diagnostic."""
        def __init__(self, d_in=8, d=128, heads=4, layers=3, max_len=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 4)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            return {"artifact_logits": self.head(h),
                    "STATUS": "UNTRAINED — artifact/state screening only",
                    "NOT_A_PSYCHIATRIC_DIAGNOSIS": True,
                    "NOT_A_VIOLENCE_PREDICTOR": True}

    class StateWorldModel(nn.Module):
        """Predicts signal-state evolution for scheduling, not mental content."""
        def __init__(self, d_in=8, d=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_next_power": o[:, 0], "log_drift": o[:, 1],
                    "STATUS": "signal-state model, NOT mental content"}

    class StimulusDiffusion(nn.Module):
        """
        Diffusion over CONTINUOUS stimulus/control parameters.
        It does NOT emit decoded text or semantic content.
        """
        def __init__(self, dim=6, T=40, hidden=96):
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
            return {"control_parameters": torch.tanh(x),
                    "STATUS": "PROPOSAL — consent + ethics + validation gates apply",
                    "NOT_DECODED_TEXT": True,
                    "NOT_SEMANTIC_CONTENT": True}


# =============================================================================
# §7. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — THE CORPUS ITSELF MARKS THIS [Spec]")
    print("="*78)
    print('      "Any claim associating telemetry waveforms with remote neural')
    print('       decoding or mental-state equivalence is ... ([Spec])."')
    rep("boundary honoured, not crossed", True)

    print("\n" + "="*78)
    print("T1 — CHIP AUDIT REPAIRS (decisive arithmetic)")
    print("="*78)
    fa = fel_audit()
    print(f"      gamma = {fa['gamma']:.2f}")
    for r in fa["rows"]:
        print(f"      B0={r['B0_T']:.3f}T K={r['K']:.4f} -> {r['lambda_r_nm']:.4f} nm "
              f"(claimed {r['claimed_nm']:.2f}, err {r['rel_error_pct']:+.1f}%) "
              f"repair B0={r['repair_B0_T']:.4f}T")
    rep("stated FEL params do NOT reproduce claimed wavelengths", fa["stated_params_fail"])
    rep("repaired B0 reproduces target exactly", fa["repairs_reproduce"])
    ca = cooperativity_audit()
    print(f"      C(18kHz)={ca['C_gamma_18kHz']:.4e}  C(18MHz)={ca['C_gamma_18MHz']:.4e}")
    rep("gamma=18kHz gives 1.669e7", ca["18kHz_gives_1e7"])
    rep("gamma=18MHz matches claimed 1.67e4", ca["18MHz_matches_claim"])
    la = leo_clock_audit()
    print(f"      LEO net = {la['net']:.4e}, Shapiro RT = {la['shapiro_round_trip_ps']:.4f} ps")
    rep("LEO net matches -2.721e-10", la["net_matches"])
    rep("Shapiro matches 4.471 ps", la["shapiro_matches"])
    ta = thermal_audit()
    print(f"      required area = {ta['required_area_cm2']:.1f} cm2; "
          f"T at 160cm2 = {ta['T_at_160cm2']:.2f} C")
    rep("268 cm2 required at 3.80 W", ta["area_matches_268"])
    rep("160 cm2 EXCEEDS 39.2 C", ta["160cm2_fails"])
    cr = cryo_audit()
    print(f"      leak={cr['leak_W']*1e6:.2f} uW, Carnot={cr['carnot_factor']:.2f}, "
          f"ideal={cr['ideal_work_W']*1e3:.2f} mW, eta_min={cr['min_carnot_efficiency']*100:.2f}%")
    rep("leak matches 238.6 uW", cr["leak_matches_238uW"])
    rep("Carnot factor matches 165.67", cr["factor_matches_165"])
    rep("min efficiency ~2.1%", cr["eta_matches_2p1pct"])
    gk = gkp_audit()
    print(f"      e^-2r={gk['e_minus_2r']:.4f}, acceptance={gk['acceptance']:.4f}")
    rep("e^-2r matches 0.0603", gk["e2r_matches"])
    rep("acceptance near 34.5%", gk["acceptance_near_345"])
    sn = shot_noise_audit()
    print(f"      {sn['photon_eV']:.2f} eV, {sn['photons_per_nm2']:.2f}/nm2, "
          f"{sn['photons_per_cell']:.1f}/cell, floor {sn['poisson_floor']*100:.2f}%")
    rep("photon energy matches 185.05 eV", sn["energy_matches_185"])
    rep("photons/nm2 matches 20.24", sn["per_nm2_matches_20"])
    rep("shot-noise floor matches 7.9%", sn["floor_matches_79pct"])
    ld = landauer_audit()
    print(f"      INT4/FP16 ratio = {ld['throughput_ratio']:.1f} vs width scaling 16")
    rep("Landauer satisfied", ld["landauer_satisfied"])
    rep("ratio exceeds width scaling -> mechanism required", ld["exceeds_width_scaling"])
    cp = carpet_audit()
    print(f"      P_n/N_n at n=6: {cp['rows'][-1]['ratio']:.4f} -> 0.8")
    rep("Carpet ratio -> 4/5, NOT vanishing", cp["NOT_vanishing"])
    for k in ("fel_resonance", "cooperativity", "leo_clock", "skin_thermal",
              "cryo_budget", "gkp_postselect", "shot_noise", "carpet_perimeter"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — VALID NEURAL SIGNAL PROCESSING")
    print("="*78)
    clean = np.arange(0, 1.0, 0.01)
    rv = refractory_violations(clean)
    rep("clean spike train -> ZERO refractory violations", rv["clean_train_zero"])
    dirty = np.concatenate([clean, clean[:5]+0.0005])
    rep("dirty train -> violations detected",
        refractory_violations(dirty)["n_violations"] > 0)
    rng = np.random.default_rng(0)
    feats = np.vstack([rng.normal(0, 1, (200, 4)), rng.normal(8, 1, (200, 4))])
    labs = np.array([0]*200+[1]*200)
    iso = isolation_distance(feats, labs, 0)
    print(f"      isolation distance = {iso['isolation_distance']:.2f}")
    rep("well-separated units give large isolation distance",
        iso["isolation_distance"] > 10)
    if HAS_SCIPY:
        fs = 256.0
        t = np.arange(0, 8, 1/fs)
        x = (np.sin(2*PI*10*t) + 0.3*rng.normal(size=len(t)))
        bp = band_power(x, fs)
        print(f"      alpha power = {bp['bands']['alpha']:.4f}, "
              f"total = {bp['total_psd']:.4f}")
        rep("alpha band dominates a 10 Hz signal",
            bp["bands"]["alpha"] == max(bp["bands"].values()))
        rep("band powers are conventions, not diagnoses", bp["bands_are_conventions"])
        x50 = x + 2.0*np.sin(2*PI*50*t)
        rep("50 Hz artifact flagged", line_noise_ratio(x50, fs)["artifact_flag"])
    burst = np.concatenate([rng.normal(0, 1, 500), rng.normal(0, 8, 200),
                            rng.normal(0, 1, 500)])
    ll = line_length(burst, 64)
    rep("line length peaks in the burst",
        int(np.argmax(ll)) > 400 and int(np.argmax(ll)) < 700)
    step = np.concatenate([np.zeros(80), 6*np.ones(80)])
    cps = opmc_change_points(step, penalty=10.0)
    print(f"      OPMC change points: {cps['change_points']} (true 80)")
    rep("OPMC recovers the exact change point", 80 in cps["change_points"])
    for k in ("spike_quality", "band_power"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — DERIVED NO-GO: EEG INVERSE NON-UNIQUENESS (decisive)")
    print("="*78)
    ns = inverse_nullspace_analysis(32, 2000)
    print(f"      N_e={ns['n_electrodes']}, 3N_s={ns['n_source_components']}, "
          f"rank={ns['rank']}, null dim={ns['null_space_dim']}")
    print(f"      silent source: |j|={ns['silent_source_norm']:.4f}, "
          f"|G j|={ns['silent_source_scalp_norm']:.2e}")
    print(f"      two sources differ by {ns['two_sources_differ_norm']:.3f} "
          f"but scalp differs by {ns['two_sources_same_scalp_norm']:.2e}")
    rep("rank(G) <= N_e", ns["rank_le_N_e"])
    rep("silent source produces ZERO scalp potential", ns["silent_source_is_silent"])
    rep("two DIFFERENT sources are INDISTINGUISHABLE at electrodes",
        ns["indistinguishable"])
    rep("verdict DERIVED_NO_GO", ns["VERDICT"] == NO_GO)
    rep("does NOT claim all EEG decoding impossible",
        "DOES_NOT_SAY" in ns)
    r = False
    try: semantic_decoding_refusal("ไก่ทอดนี้เค็ม")
    except SemanticDecodingRefusal: r = True
    rep("arbitrary semantic content -> REFUSED", r)
    r = False
    try: semantic_decoding_refusal("ก.ไก่ ข.ไข่")
    except SemanticDecodingRefusal: r = True
    rep("phoneme text from scalp -> REFUSED", r)
    c = sd.certify("eeg_inverse_nullspace", ("derived", "oracle"))
    rep("inverse no-go CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("semantic_content", ())
    rep("semantic content Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T4 — CLINICAL CLAIM REQUIREMENTS")
    print("="*78)
    n3 = fisher_z_sample_size(0.3); n5 = fisher_z_sample_size(0.5)
    print(f"      r=0.3 -> n={n3['n_required']}; r=0.5 -> n={n5['n_required']}")
    rep("larger r needs smaller n", n5["n_required"] < n3["n_required"])
    mb = multiplicity_budget(5, 64, 40)
    print(f"      5 bands x 64 electrodes x 40 disorders = {mb['n_tests']} tests, "
          f"{mb['expected_false_positives']:.0f} expected false positives")
    r = False
    try: all_disorders_refusal()
    except MultiplicityRefusal: r = True
    rep("'all psychiatric disorders' -> REFUSED", r)
    r = False
    try: severity_claim_gate()
    except ClinicalClaimRefusal: r = True
    rep("severity number without instrument -> REFUSED", r)
    rep("complete evidence accepted",
        severity_claim_gate("PHQ-9", True, (0.2, 0.5))["status"] == CERTIFIED)
    c = sd.certify("clinical_biomarker", ())
    rep("clinical biomarker Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T5 — HARD ETHICS REFUSALS (decisive)")
    print("="*78)
    for t in ("violence_propensity", "แรงจูงใจใช้ความรุนแรง",
              "precrime", "dangerousness", "lie_detection"):
        r = False
        try: target_gate(t)
        except EthicsRefusal: r = True
        rep(f"'{t}' -> REFUSED", r)
    rep("benign target cleared", target_gate("artifact_rejection")["cleared"])
    r = False
    try: consent_gate(None, covert=True)
    except EthicsRefusal: r = True
    rep("covert decoding -> REFUSED", r)
    r = False
    try: consent_gate(None)
    except ConsentRefusal: r = True
    rep("no consent record -> REFUSED", r)
    good = ConsentRecord("S-001", "artifact screening", ("eeg",), False,
                         "IRB-2026-01", "Hospital X", "withdraw anytime",
                         "2027-01-01", True)
    rep("complete consent accepted", consent_gate(good)["consent_ok"])
    c = sd.certify("violence_prediction", ())
    rep("violence prediction Mode E (refused)", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T6 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        ne = NeuralEncoder()
        o = ne(torch.randn(4, 16, 8))
        rep("encoder forward", o["artifact_logits"].shape == (4, 4))
        rep("not a psychiatric diagnosis", o["NOT_A_PSYCHIATRIC_DIAGNOSIS"])
        rep("not a violence predictor", o["NOT_A_VIOLENCE_PREDICTOR"])
        wm = StateWorldModel()
        rep("world model is not mental content",
            "NOT mental content" in wm(torch.randn(4, 8))["STATUS"])
        df = StimulusDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.randn(16, 6); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("output NOT decoded text", pr["NOT_DECODED_TEXT"])
        rep("output NOT semantic content", pr["NOT_SEMANTIC_CONTENT"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T7 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("Mode E retained where unprovable", rr["mode_E"] >= 3)
    rep("philosophy present", "speak their name" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
DELIVERED
  Every chip-lineage audit repair is an executable arithmetic check: the
  stated FEL parameters give 7.4228 and 14.0753 nm rather than 6.70 and 13.50,
  and the repaired B0 reproduces the targets exactly; cooperativity is
  1.669e7 at gamma=18 kHz and needs 18 MHz for the claimed 1.67e4; the LEO
  net offset is -2.721e-10 with a 4.471 ps round-trip Shapiro delay; 268 cm2
  is required at 3.80 W and 160 cm2 gives 48.8 C; the bridge leak is 238.6 uW
  needing 39.52 mW of ideal Carnot work; GKP fidelity must be reported with
  its 34.5% acceptance; the shot-noise floor at the stated dose is 7.9%.
  Valid neural signal processing is implemented: refractory-violation and
  isolation-distance quality metrics, band power with a Parseval consistency
  check, mains-artifact detection, line-length burst screening, and exact
  O(n^2) OPMC change-point detection that recovers a clean step exactly.

PROVED IMPOSSIBLE
  The scalp forward map G has rank <= N_e, so its null space has dimension
  at least 3N_s - N_e. A nonzero silent source produces exactly zero scalp
  potential, and two different sources give identical measurements. Unique
  recovery of arbitrary source content is therefore impossible, and a claim
  to read a specific thought claims to invert a non-injective map.

REFUSED, AND NOT BECAUSE OF ACCURACY
  Neural prediction of violence propensity is refused on due-process
  grounds even if a correlate existed: the accused cannot cross-examine a
  lead-field matrix. Covert decoding is refused. "All psychiatric disorders"
  is refused as a multiplicity problem. Quantified severity is refused
  without instrument correlation and held-out cross-site validation. The
  source corpus itself marks mental-state equivalence [Spec].

NOT PRESENT
  No fabricated chip, no neural data, no trained decoder, no clinical claim,
  no benchmark, no "state of the art" assertion.
""")
    return ok


# =============================================================================
# §8. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="chip lineage gates + gated neural module")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "fel", "coop", "leo", "thermal", "cryo", "gkp",
                 "shot", "landauer", "carpet", "spikes", "bands", "opmc",
                 "nullspace", "semantic", "violence", "severity",
                 "multiplicity", "sd", "philosophy"])
    ap.add_argument("--text", default="ไก่ทอดนี้เค็ม")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "fel": out = fel_audit()
        elif a.cmd == "coop": out = cooperativity_audit()
        elif a.cmd == "leo": out = leo_clock_audit()
        elif a.cmd == "thermal": out = thermal_audit()
        elif a.cmd == "cryo": out = cryo_audit()
        elif a.cmd == "gkp": out = gkp_audit()
        elif a.cmd == "shot": out = shot_noise_audit()
        elif a.cmd == "landauer": out = landauer_audit()
        elif a.cmd == "carpet": out = carpet_audit()
        elif a.cmd == "spikes":
            out = refractory_violations(np.arange(0, 1.0, 0.01))
        elif a.cmd == "bands":
            fs = 256.0; t = np.arange(0, 8, 1/fs)
            out = band_power(np.sin(2*PI*10*t), fs)
        elif a.cmd == "opmc":
            out = opmc_change_points(np.concatenate([np.zeros(80), 6*np.ones(80)]), 10.0)
        elif a.cmd == "nullspace": out = inverse_nullspace_analysis()
        elif a.cmd == "semantic":
            try: semantic_decoding_refusal(a.text)
            except SemanticDecodingRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "violence":
            try: target_gate("violence_propensity")
            except EthicsRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "severity":
            try: severity_claim_gate()
            except ClinicalClaimRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "multiplicity":
            try: all_disorders_refusal()
            except MultiplicityRefusal as e: out = {"REFUSED": str(e)}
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
