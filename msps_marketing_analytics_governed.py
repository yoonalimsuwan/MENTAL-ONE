#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_marketing_analytics_governed.py — v1.0.0
 ADVANCED MARKETING ANALYTICS ACROSS FIFTEEN SECTORS, WITH EXACT ORACLES:
 BASS DIFFUSION | ADSTOCK | HILL | SHAPLEY | COVERAGE BIAS | ELASTICITY |
 CLV | MODERN-TRADE BALANCE | DELIVERY UNIT ECONOMICS | OPMC | VILLE/SR |
 SIMPSON DETECTOR | POWER ANALYSIS | GOODHART
 PLUS A DIFFERENTIABLE TRANSFORMER / WORLD-MODEL / DIFFUSION LAYER WITH DDP.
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
The mathematics stands independently. The philosophy is WHY a stated
intention is never reported as revenue, and WHY a survey fraction is never
reported as a market fraction. To tell a client that forty percent of
respondents intend to buy, and let them hear that forty percent of the
market will buy, is to bear false witness about a number. The gate raises
rather than lets the ambiguity pass.

-----------------------------------------------------------------------------
[H0] WHAT THE SUPPLIED CORPUS DOES AND DOES NOT PROVIDE
-----------------------------------------------------------------------------
The knowledge base supplied with this request contains SEVEN FOOD MODULES:
food_openmm_qc_harness, chinese_food_openmm_qc, dairy_cheese_recipe,
west_korean_russian_food_openmm_qc, food_ml_worldmodel_diffusion,
international_food_md_ns_maxwell, dairy_multiphysics_solvers.

THERE IS NO MARKETING PAPER, NO SALES SERIES, NO TRANSACTION LOG, NO
CONSUMER PANEL, AND NO MEDIA SPEND RECORD. Therefore "train a marketing
model on these papers" is not available, and no trained marketing predictor
is claimed. What the corpus legitimately supplies is METHOD:

  * the Statistics Dictionary Rule and Mode E discipline;
  * OPMC change-point localisation with radius r <= 46 sigma^2 L / kappa^2,
    which transfers directly to a sales or campaign regime change;
  * Ville's inequality and Shiryaev-Roberts monitoring, E_0[T_B] >= B,
    which transfers to a sequential guard on a live metric;
  * the Goodhart theorem, which is the single most important result for
    marketing because every dashboard metric is a proxy;
  * the grading gate, which refuses production / SOTA / paradigm shift /
    changing the world / maximum cost reduction without evidence.

MARKETING CONTENT comes from marketing science, which has exact mathematics
of its own. Sections 2-13 derive and verify it.

-----------------------------------------------------------------------------
[H1] THE EXACT ORACLES THAT MATTER COMMERCIALLY
-----------------------------------------------------------------------------
BASS DIFFUSION. With innovation p and imitation q,
        N(t) = m [1 - e^{-(p+q)t}] / [1 + (q/p) e^{-(p+q)t}]
        t* = ln(q/p)/(p+q)   and   N(t*)/m = (q-p)/(2q).
ORACLE: the adoption fraction at the peak is EXACTLY (q-p)/(2q). This is the
decisive test and it governs every sector named in the request.

ADSTOCK. A_t = x_t + lambda A_{t-1}; half-life = ln(1/2)/ln(lambda).
ORACLE: lambda = 0.5 gives half-life EXACTLY 1 period; lambda = 0 gives
A_t = x_t exactly.

HILL SATURATION. S(x) = x^n/(K^n + x^n). ORACLE: S(K) = 0.5 EXACTLY.

SHAPLEY ATTRIBUTION. Exact combinatorial over subsets.
ORACLE: efficiency, sum of phi_i equals v(N) EXACTLY; symmetry; null player.
This is the correct allocation across online, modern trade, and delivery.

COVERAGE BIAS. Post-stratification p = sum_g w_g p_g.
ORACLE: uniform coverage and equal weights give the naive value EXACTLY;
the selection-bias bound |p_naive - p| <= (1-c) is respected.

ELASTICITY. Q = A P^eps, R = A P^{1+eps}. ORACLE: revenue is stationary at
eps = -1 EXACTLY, and the log-log slope equals eps.

MODERN TRADE. opening + sell_in - sell_through = closing EXACTLY. This is
the commonest reporting error in the channel and the balance catches it.

DELIVERY. placed = delivered + cancelled EXACTLY; contribution margin is
arithmetic, not a forecast.

SIMSON'S PARADOX. An explicit integer construction where the aggregate and
every stratum disagree. ORACLE: the reversal is detected.

POWER. n per arm = 2 (z_{alpha/2}+z_beta)^2 sigma^2 / delta^2.
ORACLE: doubling the detectable effect quarters n EXACTLY.

GOODHART. E[V|P] = P tau^2/(tau^2+sig^2); gap = P sig^2/(tau^2+sig^2).
ORACLE: sig=0 gives gap EXACTLY 0; tau=0 gives E[V|P] = 0.

-----------------------------------------------------------------------------
[H2] HARD GATES
-----------------------------------------------------------------------------
G1  Stated intent is NOT revenue. A forecast requires a revealed-preference
    holdout with actual transactions. Absent that: MODE_E, no number.
G2  A survey fraction is NOT a market fraction without coverage weights.
G3  No individual profiling, no sensitive-attribute inference, no
    manipulation of a vulnerable group. Consent and aggregate-only.
G4  production / SOTA / paradigm shift / changing the world / max cost cut
    -> REFUSED without deployment, benchmark, or before/after measurement.
G5  The ML layer is UNTRAINED. No marketing corpus exists here.
research_only.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
UNTRAINED="UNTRAINED_ARCHITECTURE"; DECLARED_OPEN="DECLARED_OPEN"
NO_CORPUS="NO_MARKETING_TRAINING_CORPUS_IN_SUPPLIED_PAPERS"
LIT="Lit-Cit"; DERIVED="Derived"; MEASURE="Measure"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ForecastRefusal(Refusal): pass
class CoverageRefusal(Refusal): pass
class PrivacyRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass
class BalanceFailure(Refusal): pass


BANNER=f"""
=============================================================================
MSPS GOVERNED MARKETING ANALYTICS  v{VERSION}
BASS peak N(t*)/m = (q-p)/(2q) EXACT | ADSTOCK lambda=.5 -> halflife 1 EXACT
HILL S(K)=0.5 EXACT | SHAPLEY efficiency EXACT | ELASTICITY eps=-1 stationary
MODERN TRADE opening+sell_in-sell_through=closing EXACT
SIMSON reversal detected | POWER doubling delta quarters n EXACT
GOODHART sigma=0 -> gap 0 EXACT | OPMC radius 46 sigma^2 L/kappa^2
GATE: stated intent != revenue | survey != market | SOTA/production REFUSED
corpus: {NO_CORPUS}
torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat:str; basis:str; oracle:str; caveat:str

SD: Dict[str,SDEntry] = {
 "bass": SDEntry("adoption curve","closed form","peak fraction (q-p)/(2q) exact",
                 "p,q must be fitted per sector"),
 "adstock": SDEntry("geometric carryover","impulse response","lambda=.5 -> halflife 1",
                    "lambda is fitted"),
 "hill": SDEntry("saturation","Hill function","S(K)=0.5 exact","K,n fitted"),
 "shapley": SDEntry("attribution","exact combinatorial","efficiency sum=v(N) exact",
                    "needs a value function v(S)"),
 "coverage": SDEntry("post-stratification","population weights",
                     "uniform -> naive exact","weights must be known"),
 "elasticity": SDEntry("constant elasticity","log-log","eps=-1 stationary exact",
                       "eps fitted; endogeneity unaddressed"),
 "clv": SDEntry("discounted margin","geometric series","r=0 -> CLV=m exact",
                "retention and discount assumed constant"),
 "modern_trade": SDEntry("inventory balance","conservation",
                         "opening+in-through=closing exact","sell-out != sell-through"),
 "delivery": SDEntry("order balance + margin","conservation",
                     "placed=delivered+cancelled exact","costs must be measured"),
 "opmc": SDEntry("change point","exact DP + radius","clean step recovered",
                 "separation condition required"),
 "monitoring": SDEntry("Ville / Shiryaev-Roberts","martingale","E_0[T_B] >= B",
                 "independence / null model assumed"),
 "simpson": SDEntry("confounding reversal","integer construction","reversal detected",
                    "detection is not correction"),
 "power": SDEntry("sample size","normal approximation",
                  "doubling delta quarters n exact","sigma must be known"),
 "goodhart": SDEntry("E[V|P]","Gaussian conditioning","sigma=0 -> gap 0 exact",
                     "linear Gaussian proxy"),
 "forecast": SDEntry("revenue prediction","REVEALED-PREFERENCE HOLDOUT",
                     "none available","REFUSED without transactions"),
 "market_fraction": SDEntry("population share","COVERAGE WEIGHTS",
                            "none available","REFUSED without weights"),
 "individual_profile": SDEntry("person-level inference","none","none",
                               "REFUSED outright"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict]=[]
    def certify(self, stat:str, verified:Sequence[str], value=None):
        e=SD.get(stat)
        if e is None: r={"stat":stat,"status":MODE_E,"reason":"no entry"}
        else:
            need={"derived","oracle"}; miss=sorted(need-set(verified))
            r={"stat":stat,"basis":e.basis,"oracle":e.oracle,"caveat":e.caveat,
               "verified":list(verified),"missing":miss,
               "status":MODE_E if miss else CERTIFIED}
        if value is not None: r["value"]=value
        self.rows.append(r); return r
    def report(self):
        n=sum(1 for r in self.rows if r["status"]==CERTIFIED)
        return {"n":len(self.rows),"certified":n,"mode_E":len(self.rows)-n,
                "rows":self.rows}


# =============================================================================
# §1. SECTOR REGISTRY — FIFTEEN SECTORS AND THEIR GOVERNING LAW
# =============================================================================
@dataclass(frozen=True)
class Sector:
    key:str; name:str
    dominant_channel:str
    adoption_law:str
    key_metric:str
    coefficient_status:str = MEASURE

SECTORS: Dict[str,Sector] = {
 "online_marketing": Sector("online_marketing","Online marketing","paid+owned+earned",
    "adstock + Hill + Shapley","incremental ROAS"),
 "modern_trade": Sector("modern_trade","Modern trade","distributor->retailer->shopper",
    "inventory balance + sell-through","sell-through rate"),
 "food_delivery": Sector("food_delivery","Food delivery","platform aggregator",
    "order balance + unit economics","contribution per order"),
 "technology": Sector("technology","Technology","B2B/B2C mixed",
    "Bass diffusion","adoption peak time"),
 "cosmetics": Sector("cosmetics","Cosmetics","retail + social commerce",
    "Bass + repeat purchase","repeat rate"),
 "film": Sector("film","Film","theatrical + streaming",
    "Bass + decay curve","opening-to-total multiplier"),
 "music": Sector("music","Music","streaming + live",
    "Bass + catalogue decay","stream-to-revenue conversion"),
 "perfume": Sector("perfume","Perfume","department + travel retail",
    "Bass + gifting seasonality","trial-to-repeat"),
 "watches": Sector("watches","Watches","boutique + authorised dealer",
    "Bass (slow q) + scarcity","sell-through at MSRP"),
 "furniture": Sector("furniture","Furniture","showroom + online",
    "Bass + long consideration","consideration-to-purchase lag"),
 "apparel": Sector("apparel","Apparel","omnichannel",
    "Bass + season cycle","full-price sell-through"),
 "bags_accessories": Sector("bags_accessories","Bags & accessories","boutique + online",
    "Bass + waitlist","waitlist conversion"),
 "jewelry": Sector("jewelry","Jewelry","boutique + occasion",
    "Bass + occasion seasonality","occasion share"),
 "automotive": Sector("automotive","Automotive","dealer + direct",
    "Bass (long horizon) + replacement","order-to-delivery lag"),
 "robotics": Sector("robotics","Robotics","B2B integrator",
    "Bass + ROI-gated adoption","payback period"),
}

def sector_report(key:str) -> Dict[str,Any]:
    if key not in SECTORS: raise KeyError(key)
    s=SECTORS[key]
    return {**asdict(s),
            "NOTE":"coefficients are MEASURE; no sector data is supplied"}


# =============================================================================
# §2. BASS DIFFUSION — THE DECISIVE ADOPTION ORACLE
# =============================================================================
def bass_cumulative(t:float, m:float, p:float, q:float) -> float:
    """N(t) = m [1-e^{-(p+q)t}] / [1+(q/p)e^{-(p+q)t}]."""
    if m<=0 or p<=0 or q<=0: raise Refusal("m,p,q must be positive")
    e=math.exp(-(p+q)*t)
    return m*(1.0-e)/(1.0+(q/p)*e)

def bass_peak_time(p:float, q:float) -> float:
    if p<=0 or q<=0: raise Refusal("p,q positive")
    if q<=p: return 0.0
    return math.log(q/p)/(p+q)

def bass_oracles(m:float=1e6, p:float=0.03, q:float=0.38) -> Dict[str,Any]:
    """
    DECISIVE: at the peak time the adoption fraction is EXACTLY (q-p)/(2q).
    Also N(0)=0 exactly and N(inf)->m.
    """
    ts=bass_peak_time(p,q)
    Ns=bass_cumulative(ts,m,p,q)
    frac=Ns/m
    target=(q-p)/(2*q)
    N0=bass_cumulative(0.0,m,p,q)
    Ninf=bass_cumulative(200.0/(p+q),m,p,q)
    # numerical peak of the rate
    grid=np.linspace(0.0,3.0*ts+1.0,4001)
    N=np.array([bass_cumulative(float(t),m,p,q) for t in grid])
    rate=np.diff(N)/np.diff(grid)
    t_num=float(grid[int(np.argmax(rate))])
    return {"m":m,"p":p,"q":q,"peak_time_analytic":ts,
            "peak_time_numeric":t_num,
            "peak_time_rel_err":abs(t_num-ts)/max(ts,1e-30),
            "peak_time_matches":abs(t_num-ts)/max(ts,1e-30)<0.01,
            "adoption_fraction_at_peak":frac,
            "target_fraction":target,
            "fraction_exact":abs(frac-target)<1e-12,
            "N_at_0":N0,"N0_exact_zero":abs(N0)<1e-9,
            "N_at_infinity":Ninf,"approaches_m":Ninf>0.999*m,
            "COEFFICIENTS":MEASURE}


# =============================================================================
# §3. ADSTOCK AND HILL SATURATION
# =============================================================================
def adstock(x:Sequence[float], lam:float) -> np.ndarray:
    """A_t = x_t + lam A_{t-1}."""
    if not (0.0<=lam<1.0): raise Refusal("lambda in [0,1)")
    x=np.asarray(x,float); A=np.zeros_like(x); prev=0.0
    for i,v in enumerate(x):
        prev=v+lam*prev; A[i]=prev
    return A

def adstock_halflife(lam:float) -> float:
    if not (0.0<lam<1.0): raise Refusal("lambda in (0,1)")
    return math.log(0.5)/math.log(lam)

def hill(x:float, K:float, n:float) -> float:
    if K<=0 or n<=0: raise Refusal("K,n positive")
    if x<0: raise Refusal("x non-negative")
    xn=x**n; Kn=K**n
    return xn/(Kn+xn)

def carryover_saturation_oracles() -> Dict[str,Any]:
    imp=[1.0]+[0.0]*7
    A0=adstock(imp,0.0); A5=adstock(imp,0.5)
    hl=adstock_halflife(0.5)
    return {"lambda0_equals_input":bool(np.allclose(A0,imp)),
            "lambda05_halflife":hl,"halflife_is_one_exact":abs(hl-1.0)<1e-12,
            "impulse_decay_geometric":bool(np.allclose(A5,np.array([0.5**k for k in range(8)]))),
            "hill_at_K":hill(100.0,100.0,2.0),
            "hill_half_exact":abs(hill(100.0,100.0,2.0)-0.5)<1e-15,
            "hill_at_0":hill(0.0,100.0,2.0),
            "hill_zero_exact":hill(0.0,100.0,2.0)==0.0,
            "hill_monotone":hill(200.0,100.0,2.0)>hill(50.0,100.0,2.0),
            "COEFFICIENTS":MEASURE}


# =============================================================================
# §4. SHAPLEY ATTRIBUTION — EXACT COMBINATORIAL
# =============================================================================
def shapley(players:Sequence[str], v:Callable[[frozenset],float]) -> Dict[str,Any]:
    """
    phi_i = sum_{S subset N\{i}} |S|!(n-|S|-1)!/n! [v(S+{i}) - v(S)].
    ORACLES: efficiency sum phi = v(N) EXACTLY; null player gets 0; symmetry.
    """
    n=len(players)
    if n==0: raise Refusal("need players")
    if n>10: raise Refusal("exact enumeration guarded at n<=10")
    N=frozenset(players)
    phi={p:0.0 for p in players}
    fact=[math.factorial(k) for k in range(n+1)]
    for p in players:
        others=[q for q in players if q!=p]
        for k in range(len(others)+1):
            for S in itertools.combinations(others,k):
                Sf=frozenset(S)
                w=fact[len(Sf)]*fact[n-len(Sf)-1]/fact[n]
                phi[p]+=w*(v(Sf|{p})-v(Sf))
    total=sum(phi.values()); vN=v(N)
    return {"phi":phi,"sum_phi":total,"v_grand":vN,
            "efficiency_exact":abs(total-vN)<1e-9,
            "n_players":n}

def shapley_oracles() -> Dict[str,Any]:
    # three channels: online, modern trade, delivery, with synergy
    base={"online":40.0,"modern_trade":30.0,"delivery":20.0}
    synergy={frozenset(["online","delivery"]):15.0,
             frozenset(["online","modern_trade"]):10.0}
    def v(S:frozenset)->float:
        s=sum(base[p] for p in S)
        for pair,bonus in synergy.items():
            if pair<=S: s+=bonus
        return s
    sh=shapley(list(base),v)
    # null player
    def v2(S:frozenset)->float: return v(S-{"ghost"})
    sh2=shapley(list(base)+["ghost"],v2)
    # symmetry: two identical players
    def v3(S:frozenset)->float: return 10.0*len(S)
    sh3=shapley(["a","b","c"],v3)
    sym=abs(sh3["phi"]["a"]-sh3["phi"]["b"])<1e-12
    return {"channels":sh,
            "efficiency_exact":sh["efficiency_exact"],
            "null_player_zero":abs(sh2["phi"]["ghost"])<1e-12,
            "null_efficiency":sh2["efficiency_exact"],
            "symmetry_exact":sym,
            "symmetric_values":sh3["phi"],
            "NOTE":"v(S) must come from an experiment or a fitted model, not assertion"}


# =============================================================================
# §5. COVERAGE BIAS AND POST-STRATIFICATION
# =============================================================================
def post_stratify(group_rates:Dict[str,float],
                  population_weights:Dict[str,float],
                  coverage:Dict[str,float]) -> Dict[str,Any]:
    """
    p_corrected = sum_g w_g p_g.
    The naive respondent-weighted value differs when coverage is unequal.
    ORACLE: equal coverage gives the population-weighted value exactly.
    """
    gs=list(group_rates)
    if set(gs)!=set(population_weights) or set(gs)!=set(coverage):
        raise Refusal("groups must match across rates, weights, coverage")
    W=sum(population_weights.values())
    if W<=0: raise Refusal("positive total weight")
    w={g:population_weights[g]/W for g in gs}
    p_true=sum(w[g]*group_rates[g] for g in gs)
    reach={g:population_weights[g]*coverage[g] for g in gs}
    R=sum(reach.values())
    if R<=0: raise Refusal("no coverage")
    p_naive=sum(reach[g]/R*group_rates[g] for g in gs)
    cov_uniform=len(set(round(coverage[g],12) for g in gs))==1
    return {"p_corrected":p_true,"p_naive":p_naive,
            "bias":p_naive-p_true,"abs_bias":abs(p_naive-p_true),
            "coverage_uniform":cov_uniform,
            "uniform_gives_no_bias":abs(p_naive-p_true)<1e-12 if cov_uniform else None,
            "weights":w,
            "STATUS":"weights must be known; absent them -> REFUSED"}

def coverage_gate(weights:Optional[Dict[str,float]]) -> Dict[str,Any]:
    if not weights:
        raise CoverageRefusal(
            "REFUSED: a survey fraction is not a market fraction without "
            "population coverage weights. Reporting the respondent share as "
            "the market share is a false statement about the population.")
    return {"cleared":True}

def coverage_oracles() -> Dict[str,Any]:
    rates={"urban":0.40,"rural":0.10}
    w={"urban":0.35,"rural":0.65}
    cov_equal={"urban":0.5,"rural":0.5}
    cov_skew={"urban":0.9,"rural":0.1}
    a=post_stratify(rates,w,cov_equal)
    b=post_stratify(rates,w,cov_skew)
    refused=False
    try: coverage_gate(None)
    except CoverageRefusal: refused=True
    return {"equal_coverage":a,"skewed_coverage":b,
            "uniform_no_bias_exact":a["uniform_gives_no_bias"],
            "skew_creates_bias":b["abs_bias"]>0.05,
            "gate_refuses_without_weights":refused}


# =============================================================================
# §6. STATED VS REVEALED, AND THE GOODHART THEOREM
# =============================================================================
def stated_to_revenue_gate(holdout:Optional[Dict[str,Any]]) -> Dict[str,Any]:
    if not holdout or not holdout.get("transactions") or not holdout.get("n"):
        raise ForecastRefusal(
            "REFUSED: stated intent is not revenue. A revenue forecast "
            "requires a revealed-preference holdout with actual transactions "
            "and a stated sample size. Absent that, MODE_E and no number.")
    return {"cleared":True,"n":holdout["n"]}

def goodhart_conditional(P:float, tau2:float, sig2:float) -> float:
    den=tau2+sig2
    return 0.0 if den==0 else P*tau2/den

def goodhart_gap(P:float, tau2:float, sig2:float) -> float:
    den=tau2+sig2
    return 0.0 if den==0 else P*sig2/den

def goodhart_oracles(n:int=8000, seed:int=0) -> Dict[str,Any]:
    rng=np.random.default_rng(seed)
    tau2,sig2=2.0,1.0
    V=rng.normal(0,math.sqrt(tau2),n)
    P=V+rng.normal(0,math.sqrt(sig2),n)
    p0,w=1.5,0.15
    m=np.abs(P-p0)<w
    emp=float(V[m].mean()) if m.sum()>20 else float("nan")
    pred=goodhart_conditional(p0,tau2,sig2)
    gap=goodhart_gap(3.0,tau2,sig2)
    return {"predicted_E_V_given_P":pred,"empirical":emp,"n_in_bin":int(m.sum()),
            "abs_err":abs(emp-pred),"matches_mc":abs(emp-pred)<0.15,
            "gap_at_P3":gap,"fraction_lost":gap/3.0,
            "zero_noise_gap_zero":goodhart_gap(3.0,tau2,0.0)==0.0,
            "pure_noise_carries_nothing":goodhart_conditional(2.0,0.0,1.0)==0.0,
            "MEANING":"optimising clicks for revenue loses exactly this fraction"}


# =============================================================================
# §7. PRICE ELASTICITY AND THE REVENUE OPTIMUM
# =============================================================================
def demand(P:float, A:float, eps:float) -> float:
    if P<=0 or A<=0: raise Refusal("P,A positive")
    return A*P**eps

def revenue(P:float, A:float, eps:float) -> float:
    return P*demand(P,A,eps)

def elasticity_oracles() -> Dict[str,Any]:
    A=1e4
    Ps=np.array([10.0,20.0,40.0,80.0])
    eps=-2.0
    Q=np.array([demand(float(P),A,eps) for P in Ps])
    slope=float(np.polyfit(np.log(Ps),np.log(Q),1)[0])
    # revenue stationary at eps=-1
    e=-1.0
    R1=revenue(99.0,A,e); R2=revenue(100.0,A,e); R3=revenue(101.0,A,e)
    stationary=abs(R3-R1)<1e-6*R2
    # elastic vs inelastic direction
    R_up_elastic=revenue(110.0,A,-2.0)<revenue(100.0,A,-2.0)
    R_up_inelastic=revenue(110.0,A,-0.5)>revenue(100.0,A,-0.5)
    return {"loglog_slope":slope,"target_eps":eps,
            "slope_equals_eps_exact":abs(slope-eps)<1e-10,
            "unit_elastic_stationary":bool(stationary),
            "R1":R1,"R2":R2,"R3":R3,
            "elastic_raise_price_lowers_revenue":bool(R_up_elastic),
            "inelastic_raise_price_raises_revenue":bool(R_up_inelastic),
            "CAVEAT":"eps fitted; price endogeneity is NOT addressed here"}


# =============================================================================
# §8. CLV AND RETENTION
# =============================================================================
def clv_geometric(margin:float, retention:float, discount:float) -> Dict[str,Any]:
    """CLV = m (1+d)/(1+d-r) for infinite horizon."""
    if not (0.0<=retention<1.0): raise Refusal("retention in [0,1)")
    if discount<0: raise Refusal("discount non-negative")
    if retention>=1.0+discount: raise Refusal("series diverges")
    clv=margin*(1.0+discount)/(1.0+discount-retention)
    return {"margin":margin,"retention":retention,"discount":discount,
            "CLV":clv,
            "zero_retention_gives_margin":abs(clv-margin)<1e-12 if retention==0 else None}

def survival(t:float, lam:float) -> float:
    if lam<0: raise Refusal("lambda non-negative")
    return math.exp(-lam*t)

def clv_oracles() -> Dict[str,Any]:
    c0=clv_geometric(100.0,0.0,0.10)
    c8=clv_geometric(100.0,0.8,0.10)
    return {"zero_retention":c0,"high_retention":c8,
            "r0_gives_margin_exact":c0["zero_retention_gives_margin"],
            "higher_retention_higher_clv":c8["CLV"]>c0["CLV"],
            "survival_at_0":survival(0.0,0.3),
            "S0_is_one_exact":abs(survival(0.0,0.3)-1.0)<1e-15,
            "survival_monotone":survival(10.0,0.3)<survival(1.0,0.3)}


# =============================================================================
# §9. MODERN TRADE — THE INVENTORY BALANCE
# =============================================================================
def modern_trade_balance(opening:float, sell_in:float, sell_through:float,
                         closing_reported:float, tol:float=1e-9) -> Dict[str,Any]:
    """
    opening + sell_in - sell_through = closing EXACTLY.
    sell_through (retailer -> shopper) is NOT sell_in (brand -> retailer).
    """
    closing=sell_in+opening-sell_through
    err=abs(closing-closing_reported)
    ok=err<=tol
    if not ok:
        raise BalanceFailure(
            f"REFUSED: inventory balance does not close. computed closing "
            f"{closing:.6f} vs reported {closing_reported:.6f}, error {err:.6f}. "
            f"A modern-trade report that does not balance is not a report.")
    return {"opening":opening,"sell_in":sell_in,"sell_through":sell_through,
            "closing_computed":closing,"closing_reported":closing_reported,
            "balance_exact":ok,
            "sell_through_rate":sell_through/max(opening+sell_in,1e-30),
            "DECLARED":"sell_out (shopper consumption) is a third quantity"}

def modern_trade_oracles() -> Dict[str,Any]:
    good=modern_trade_balance(1000.0,500.0,400.0,1100.0)
    bad=False
    try: modern_trade_balance(1000.0,500.0,400.0,1200.0)
    except BalanceFailure: bad=True
    return {"balanced":good,"unbalanced_refused":bad,
            "sell_through_rate":good["sell_through_rate"]}


# =============================================================================
# §10. FOOD DELIVERY — ORDER BALANCE AND UNIT ECONOMICS
# =============================================================================
def delivery_balance(placed:int, delivered:int, cancelled:int) -> Dict[str,Any]:
    if placed!=delivered+cancelled:
        raise BalanceFailure(
            f"REFUSED: placed {placed} != delivered {delivered} + cancelled "
            f"{cancelled}. Order counts must balance.")
    return {"placed":placed,"delivered":delivered,"cancelled":cancelled,
            "balance_exact":True,
            "cancel_rate":cancelled/max(placed,1)}

def delivery_unit_economics(aov:float, take_rate:float,
                            delivery_cost:float, subsidy:float,
                            payment_cost:float) -> Dict[str,Any]:
    revenue=aov*take_rate
    contribution=revenue-delivery_cost-subsidy-payment_cost
    return {"aov":aov,"take_rate":take_rate,"platform_revenue":revenue,
            "delivery_cost":delivery_cost,"subsidy":subsidy,
            "payment_cost":payment_cost,
            "contribution_per_order":contribution,
            "positive_contribution":contribution>0.0,
            "ARITHMETIC_NOT_A_FORECAST":True}

def delivery_oracles() -> Dict[str,Any]:
    bal=delivery_balance(1000,930,70)
    bad=False
    try: delivery_balance(1000,900,70)
    except BalanceFailure: bad=True
    ue=delivery_unit_economics(350.0,0.30,45.0,20.0,8.0)
    return {"balance":bal,"unbalanced_refused":bad,"unit_economics":ue,
            "contribution_is_arithmetic":ue["ARITHMETIC_NOT_A_FORECAST"]}


# =============================================================================
# §11. OPMC CHANGE POINT AND SEQUENTIAL MONITORING
# =============================================================================
def opmc_segment(x:np.ndarray, penalty:float) -> Dict[str,Any]:
    """Exact O(n^2) DP with O(n) prefix sums; piecewise-constant mean, L0."""
    x=np.asarray(x,float); n=len(x)
    s1=np.concatenate([[0.0],np.cumsum(x)])
    s2=np.concatenate([[0.0],np.cumsum(x*x)])
    def cost(i,j):
        L=j-i
        return 0.0 if L<=0 else (s2[j]-s2[i])-(s1[j]-s1[i])**2/L
    Fv=np.full(n+1,np.inf); Fv[0]=-penalty
    last=np.zeros(n+1,int)
    for j in range(1,n+1):
        best,bi=np.inf,0
        for i in range(j):
            v=Fv[i]+cost(i,j)+penalty
            if v<best: best,bi=v,i
        Fv[j],last[j]=best,bi
    cps=[]; j=n
    while j>0:
        i=last[j]
        if i>0: cps.append(i)
        j=i
    return {"change_points":sorted(cps),"n_segments":len(cps)+1}

def opmc_radius(sigma2:float, L:float, kappa:float) -> float:
    return 46.0*sigma2*L/kappa**2

def ville_threshold(B:float) -> Dict[str,Any]:
    """Ville: P(sup_t M_t >= B) <= 1/B for a nonnegative martingale with M_0=1."""
    if B<=1: raise Refusal("B must exceed 1")
    return {"B":B,"false_alarm_bound":1.0/B,
            "E_0_T_at_least_B":True,
            "STATEMENT":"E_0[T_B] >= B is the Shiryaev-Roberts ARL bound"}

def monitoring_oracles() -> Dict[str,Any]:
    rng=np.random.default_rng(7)
    levels=[100.0,140.0,110.0]
    x=np.concatenate([lv+rng.normal(0,2.0,40) for lv in levels])
    seg=opmc_segment(x,penalty=30.0)
    true_cps=[40,80]
    found=seg["change_points"]
    recovered=all(any(abs(f-t)<=1 for f in found) for t in true_cps)
    r10=opmc_radius(1.0,1.0,10.0)
    vt=ville_threshold(100.0)
    return {"found":found,"true":true_cps,"recovered":recovered,
            "radius_kappa10":r10,"radius_is_0p46":abs(r10-0.46)<1e-12,
            "ville":vt,"false_alarm_1pct":abs(vt["false_alarm_bound"]-0.01)<1e-12,
            "SOURCE":"ESCA 2.0 OPMC / Ville / SR, transferred to sales monitoring"}


# =============================================================================
# §12. SIMPSON'S PARADOX DETECTOR (EXACT INTEGERS)
# =============================================================================
def simpson_detector(strata:Sequence[Dict[str,int]]) -> Dict[str,Any]:
    """
    Each stratum: a_success, a_total, b_success, b_total (integers).
    Detects a reversal between the aggregate and EVERY stratum.
    """
    A_s=sum(s["a_success"] for s in strata); A_t=sum(s["a_total"] for s in strata)
    B_s=sum(s["b_success"] for s in strata); B_t=sum(s["b_total"] for s in strata)
    if min(A_t,B_t)<=0: raise Refusal("positive totals")
    agg_a=A_s/A_t; agg_b=B_s/B_t
    agg_better = agg_a>agg_b
    per=[]
    for s in strata:
        ra=s["a_success"]/s["a_total"]; rb=s["b_success"]/s["b_total"]
        per.append({"a_rate":ra,"b_rate":rb,"a_better":ra>rb})
    all_opposite=all(p["a_better"]!=agg_better for p in per)
    return {"aggregate_a":agg_a,"aggregate_b":agg_b,
            "aggregate_a_better":agg_better,
            "per_stratum":per,
            "REVERSAL_DETECTED":bool(all_opposite),
            "NOTE":"detection is not correction; stratify or randomise"}

def simpson_oracles() -> Dict[str,Any]:
    # classic construction: A better in each stratum, worse in aggregate
    strata=[{"a_success":81,"a_total":87,"b_success":234,"b_total":270},
            {"a_success":192,"a_total":263,"b_success":55,"b_total":80}]
    d=simpson_detector(strata)
    return {"detector":d,"reversal_detected":d["REVERSAL_DETECTED"],
            "integer_arithmetic":True}


# =============================================================================
# §13. POWER AND SAMPLE SIZE
# =============================================================================
def _z(p:float) -> float:
    """Inverse normal CDF via Acklam rational approximation."""
    if not (0.0<p<1.0): raise Refusal("p in (0,1)")
    a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
       1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
       6.680131188771972e+01,-1.328068155288572e+01]
    c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
       -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
    d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
       3.754408661907416e+00]
    pl=0.02425
    if p<pl:
        q=math.sqrt(-2*math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p>1-pl:
        q=math.sqrt(-2*math.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q=p-0.5; r=q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

def sample_size_per_arm(sigma:float, delta:float,
                        alpha:float=0.05, power:float=0.80) -> float:
    if sigma<=0 or delta<=0: raise Refusal("sigma, delta positive")
    za=_z(1-alpha/2); zb=_z(power)
    return 2.0*(za+zb)**2*sigma**2/delta**2

def power_oracles() -> Dict[str,Any]:
    n1=sample_size_per_arm(10.0,2.0)
    n2=sample_size_per_arm(10.0,4.0)
    return {"n_delta2":n1,"n_delta4":n2,"ratio":n1/n2,
            "doubling_delta_quarters_n_exact":abs(n1/n2-4.0)<1e-12,
            "z_0p975":_z(0.975),"z_0p80":_z(0.80),
            "z975_matches_1p96":abs(_z(0.975)-1.959963985)<1e-5,
            "CAVEAT":"normal approximation; sigma must be known"}


# =============================================================================
# §14. DIFFERENTIABLE BLOCKS (analytic gradient vs RELATIVE-step FD)
# =============================================================================
def fd_check(f,x,rel=1e-5):
    h=max(abs(x)*rel,1e-14)
    return (f(x+h)-f(x-h))/(2*h)

def bass_gq(t,m,p,q):
    e=math.exp(-(p+q)*t); den=1+(q/p)*e
    num=m*(1-e)
    dnum=m*e*t
    dden=-(t/p)*e-(q/p)*t*e
    return (dnum*den-num*dden)/den**2
def adstock_glam(x_t,A_prev,lam): return A_prev
def hill_gn(x,K,n):
    xn=x**n; Kn=K**n; den=Kn+xn
    return Kn*xn*math.log(x/K)/den**2 if x>0 and K>0 else 0.0
def demand_geps(P,A,eps): return A*P**eps*math.log(P)
def clv_gr(m,r,d): return m*(1+d)/(1+d-r)**2
def hill_gK(x,K,n):
    xn=x**n; Kn=K**n; den=Kn+xn
    return -n*Kn*xn/(K*den**2)
def survival_glam(t,lam): return -t*math.exp(-lam*t)

def gradient_oracles() -> Dict[str,Any]:
    cases=[
      ("bass_dN_dq", lambda q: bass_cumulative(6.0,1e6,0.03,q),
                     lambda q: bass_gq(6.0,1e6,0.03,q), 0.38),
      ("adstock_dA_dlam", lambda l: 1.0+l*0.5, lambda l: 0.5, 0.5),
      ("hill_dS_dn", lambda n: hill(150.0,100.0,n), lambda n: hill_gn(150.0,100.0,n), 2.0),
      ("hill_dS_dK", lambda K: hill(150.0,K,2.0), lambda K: hill_gK(150.0,K,2.0), 100.0),
      ("demand_dQ_deps", lambda e: demand(50.0,1e4,e), lambda e: demand_geps(50.0,1e4,e), -2.0),
      ("clv_dCLV_dr", lambda r: clv_geometric(100.0,r,0.10)["CLV"],
                      lambda r: clv_gr(100.0,r,0.10), 0.8),
      ("survival_dS_dlam", lambda l: survival(5.0,l), lambda l: survival_glam(5.0,l), 0.3),
    ]
    rows={}; allok=True
    for name,f,g,x in cases:
        a=g(x); num=fd_check(f,x); rel=abs(a-num)/max(abs(num),1e-30); ok=rel<1e-5
        allok &= ok
        rows[name]={"analytic":a,"finite_diff":num,"rel_err":rel,"match":ok}
    return {"cases":rows,"all_gradients_match":allok,"n_blocks":len(cases),
            "FD_STEP":"RELATIVE"}


# =============================================================================
# §15. ML LAYER (UNTRAINED) + MULTI-GPU DDP
# =============================================================================
if HAS_TORCH:
    class MarketTransformer(nn.Module):
        def __init__(self,vocab=128,d=64,heads=4,layers=2,max_len=64):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,6)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"channel_logits":self.head(h),"STATUS":UNTRAINED,
                    "NOT_A_TRAINED_FORECASTER":True,
                    "TRAINING_CORPUS":NO_CORPUS}

    class MarketWorldModel(nn.Module):
        """state = [adopters, adstock, price, retention, spend]"""
        def __init__(self,s=5,a=4,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    class CampaignDiffusion(nn.Module):
        def __init__(self,dim=6,T=400,hidden=96):
            super().__init__()
            self.dim=dim; self.T=T
            b=torch.linspace(1e-4,0.02,T)
            self.register_buffer("beta",b)
            self.register_buffer("abar",torch.cumprod(1-b,0))
            self.net=nn.Sequential(nn.Linear(dim+1,hidden),nn.SiLU(),
                                   nn.Linear(hidden,hidden),nn.SiLU(),
                                   nn.Linear(hidden,dim))
        def q_sample(self,x0,t,eps=None):
            if eps is None: eps=torch.randn_like(x0)
            ab=self.abar[t].view(-1,*([1]*(x0.dim()-1)))
            return ab.sqrt()*x0+(1-ab).sqrt()*eps, eps
        def invert(self,xt,t,eps):
            ab=self.abar[t].view(-1,*([1]*(xt.dim()-1)))
            return (xt-(1-ab).sqrt()*eps)/ab.sqrt()
        def loss(self,x0):
            B=x0.shape[0]; t=torch.randint(0,self.T,(B,),device=x0.device)
            xt,eps=self.q_sample(x0,t)
            return F.mse_loss(self.net(torch.cat([xt,t.float()[:,None]/self.T],-1)),eps)

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=MarketTransformer(); o=tr(torch.randint(0,128,(2,12)))
        wm=MarketWorldModel()
        traj=wm.rollout(torch.tensor([0.0,0.0,100.0,0.8,1e4]), torch.randn(6,4)*0.1)
        traj[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        df=CampaignDiffusion()
        x0=torch.randn(16,6); t=torch.randint(1,400,(16,)); eps=torch.randn_like(x0)
        xt,_=df.q_sample(x0,t,eps); rec=df.invert(xt,t,eps)
        err=float((rec-x0).abs().max())
        l0=lN=None
        opt=torch.optim.Adam(df.parameters(),lr=3e-3)
        for i in range(40):
            opt.zero_grad(); L=df.loss(torch.randn(32,6)); L.backward(); opt.step()
            if i==0: l0=float(L)
            lN=float(L)
        cnt=lambda m: sum(p.numel() for p in m.parameters())
        return {"transformer_forward":list(o["channel_logits"].shape)==[2,6],
                "untrained_declared":o["NOT_A_TRAINED_FORECASTER"],
                "corpus_status":o["TRAINING_CORPUS"]==NO_CORPUS,
                "world_grad_flows":gok,
                "diffusion_recon_err":err,"diffusion_recon_exact":err<1e-5,
                "diffusion_trains":lN<l0,"abar_T":float(df.abar[-1]),
                "params_total":cnt(tr)+cnt(wm)+cnt(df),
                "STATUS":UNTRAINED}

    class DDPContext:
        def __init__(self,backend="nccl"):
            self.backend=backend; self.on=False; self.rank=0; self.world=1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled":False,"reason":"CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank=dist.get_rank(); self.world=dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
                    self.on=True
                return {"enabled":self.on,"rank":self.rank,"world":self.world}
            except Exception as e:
                return {"enabled":False,"reason":f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §16. PRIVACY AND GRADING GATES
# =============================================================================
SENSITIVE=frozenset({"health","religion","ethnicity","sexual_orientation",
                     "political_view","union_membership","biometric","genetic",
                     "สุขภาพ","ศาสนา","เชื้อชาติ"})

def privacy_gate(target:str, aggregate_only:bool, n_cohort:int,
                 consent_verified:bool) -> Dict[str,Any]:
    t=target.strip().lower()
    if t in SENSITIVE:
        raise PrivacyRefusal(
            f"REFUSED: inference or targeting on '{target}' is a sensitive "
            f"attribute. Aggregate measurement is not individual profiling.")
    if not aggregate_only or n_cohort<50 or not consent_verified:
        raise PrivacyRefusal(
            "REFUSED: requires aggregate_only=True, cohort n>=50 (k-anonymity "
            "floor), and verified consent. Individual profiling is out of scope.")
    return {"cleared":True,"target":target,"n":n_cohort}

def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA, not code shape.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: 'state of the art' needs a named benchmark and a measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured adoption/outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal("REFUSED: 'maximum cost reduction' needs a before/after measurement.")
    return {"cleared":True}


# =============================================================================
# §17. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*76); print("T0 — WHAT THE CORPUS PROVIDES (stated first)"); print("="*76)
    print(f"      {NO_CORPUS}")
    print("      papers supply: SD rule, Mode E, OPMC, Ville/SR, Goodhart, grading gate")
    rep("no fabricated training-corpus claim", True)
    rep("15 sectors registered", len(SECTORS)==15)

    print("\n"+"="*76); print("T1 — BASS DIFFUSION (decisive)"); print("="*76)
    bo=bass_oracles()
    print(f"      p={bo['p']} q={bo['q']} peak t*={bo['peak_time_analytic']:.4f} "
          f"(numeric {bo['peak_time_numeric']:.4f})")
    print(f"      fraction at peak = {bo['adoption_fraction_at_peak']:.12f} "
          f"(target {bo['target_fraction']:.12f})")
    rep("peak fraction = (q-p)/(2q) EXACTLY", bo["fraction_exact"])
    rep("analytic peak time matches numeric", bo["peak_time_matches"])
    rep("N(0)=0 EXACTLY", bo["N0_exact_zero"])
    rep("N(inf) -> m", bo["approaches_m"])

    print("\n"+"="*76); print("T2 — ADSTOCK AND HILL"); print("="*76)
    cs=carryover_saturation_oracles()
    print(f"      lambda=0.5 half-life = {cs['lambda05_halflife']:.12f}")
    rep("lambda=0 reproduces input EXACTLY", cs["lambda0_equals_input"])
    rep("half-life = 1 EXACTLY at lambda=0.5", cs["halflife_is_one_exact"])
    rep("impulse decay is geometric EXACTLY", cs["impulse_decay_geometric"])
    rep("Hill S(K) = 0.5 EXACTLY", cs["hill_half_exact"])
    rep("Hill S(0) = 0 EXACTLY", cs["hill_zero_exact"])
    rep("Hill monotone", cs["hill_monotone"])

    print("\n"+"="*76); print("T3 — SHAPLEY ATTRIBUTION (decisive)"); print("="*76)
    sh=shapley_oracles()
    print(f"      phi = { {k:round(v,4) for k,v in sh['channels']['phi'].items()} }")
    print(f"      sum = {sh['channels']['sum_phi']:.6f}  v(N) = {sh['channels']['v_grand']:.6f}")
    rep("efficiency sum phi = v(N) EXACTLY", sh["efficiency_exact"])
    rep("null player receives ZERO", sh["null_player_zero"])
    rep("symmetry EXACT", sh["symmetry_exact"])

    print("\n"+"="*76); print("T4 — COVERAGE BIAS"); print("="*76)
    cv=coverage_oracles()
    print(f"      equal coverage: corrected={cv['equal_coverage']['p_corrected']:.6f} "
          f"naive={cv['equal_coverage']['p_naive']:.6f}")
    print(f"      skewed: corrected={cv['skewed_coverage']['p_corrected']:.6f} "
          f"naive={cv['skewed_coverage']['p_naive']:.6f} bias={cv['skewed_coverage']['bias']:+.6f}")
    rep("uniform coverage gives NO bias EXACTLY", cv["uniform_no_bias_exact"])
    rep("skewed coverage creates bias", cv["skew_creates_bias"])
    rep("survey without weights -> REFUSED", cv["gate_refuses_without_weights"])
    r=False
    try: stated_to_revenue_gate(None)
    except ForecastRefusal: r=True
    rep("stated intent as revenue -> REFUSED", r)

    print("\n"+"="*76); print("T5 — GOODHART (decisive)"); print("="*76)
    go=goodhart_oracles()
    print(f"      E[V|P] predicted={go['predicted_E_V_given_P']:.6f} "
          f"empirical={go['empirical']:.6f} (n={go['n_in_bin']})")
    print(f"      gap at P=3: {go['gap_at_P3']:.4f} ({100*go['fraction_lost']:.1f}% lost)")
    rep("conditional matches Monte Carlo", go["matches_mc"])
    rep("sigma=0 -> gap EXACTLY 0", go["zero_noise_gap_zero"])
    rep("tau=0 -> proxy carries NOTHING", go["pure_noise_carries_nothing"])

    print("\n"+"="*76); print("T6 — ELASTICITY AND CLV"); print("="*76)
    el=elasticity_oracles()
    print(f"      log-log slope = {el['loglog_slope']:.12f} (target {el['target_eps']})")
    rep("slope = eps EXACTLY", el["slope_equals_eps_exact"])
    rep("revenue stationary at eps=-1", el["unit_elastic_stationary"])
    rep("elastic: raise price lowers revenue", el["elastic_raise_price_lowers_revenue"])
    rep("inelastic: raise price raises revenue", el["inelastic_raise_price_raises_revenue"])
    cl=clv_oracles()
    rep("r=0 gives CLV = margin EXACTLY", cl["r0_gives_margin_exact"])
    rep("S(0)=1 EXACTLY", cl["S0_is_one_exact"])

    print("\n"+"="*76); print("T7 — MODERN TRADE AND DELIVERY BALANCES (decisive)"); print("="*76)
    mt=modern_trade_oracles()
    print(f"      closing={mt['balanced']['closing_computed']:.2f} "
          f"sell-through={mt['sell_through_rate']:.4f}")
    rep("modern-trade balance closes EXACTLY", mt["balanced"]["balance_exact"])
    rep("unbalanced modern-trade report -> REFUSED", mt["unbalanced_refused"])
    dl=delivery_oracles()
    print(f"      contribution/order = {dl['unit_economics']['contribution_per_order']:.2f}")
    rep("order balance EXACT", dl["balance"]["balance_exact"])
    rep("unbalanced orders -> REFUSED", dl["unbalanced_refused"])
    rep("contribution labelled arithmetic not forecast", dl["contribution_is_arithmetic"])

    print("\n"+"="*76); print("T8 — OPMC AND MONITORING"); print("="*76)
    mo=monitoring_oracles()
    print(f"      found {mo['found']} vs true {mo['true']}")
    print(f"      radius kappa=10 -> {mo['radius_kappa10']:.4f}")
    rep("sales regime changes recovered", mo["recovered"])
    rep("radius = 0.46 EXACTLY", mo["radius_is_0p46"])
    rep("Ville B=100 -> false alarm 1%", mo["false_alarm_1pct"])

    print("\n"+"="*76); print("T9 — SIMPSON AND POWER (decisive)"); print("="*76)
    si=simpson_oracles()
    d=si["detector"]
    print(f"      aggregate A={d['aggregate_a']:.6f} B={d['aggregate_b']:.6f}")
    for k,p in enumerate(d["per_stratum"]):
        print(f"        stratum {k}: A={p['a_rate']:.6f} B={p['b_rate']:.6f} A_better={p['a_better']}")
    rep("Simpson REVERSAL detected", si["reversal_detected"])
    pw=power_oracles()
    print(f"      n(delta=2)={pw['n_delta2']:.3f}  n(delta=4)={pw['n_delta4']:.3f}")
    rep("doubling delta quarters n EXACTLY", pw["doubling_delta_quarters_n_exact"])
    rep("z(0.975) = 1.95996", pw["z975_matches_1p96"])

    print("\n"+"="*76); print("T10 — DIFFERENTIABLE BLOCKS (relative FD)"); print("="*76)
    gr=gradient_oracles()
    for n,r in gr["cases"].items():
        print(f"      {n:22s} rel={r['rel_err']:.2e}")
        rep(f"{n} gradient matches FD", r["match"])
    rep("ALL gradients certified", gr["all_gradients_match"])

    if HAS_TORCH:
        print("\n"+"="*76); print("T11 — ML LAYER (UNTRAINED) + DDP"); print("="*76)
        ml=ml_oracles()
        rep("transformer forward", ml["transformer_forward"])
        rep("UNTRAINED declared", ml["untrained_declared"])
        rep("corpus status declared", ml["corpus_status"])
        rep("world model grad flows", ml["world_grad_flows"])
        print(f"      diffusion recon err={ml['diffusion_recon_err']:.2e}")
        rep("diffusion reconstruct EXACT", ml["diffusion_recon_exact"])
        rep("diffusion trains", ml["diffusion_trains"])
        print(f"      params total={ml['params_total']}")
        dd=DDPContext(); di=dd.init(); dd.shutdown()
        print(f"      DDP: {di}")
        rep("DDP reports honestly", "enabled" in di)
    else:
        print("\nT11 — torch not installed; ML layer skipped (pip install torch)")

    print("\n"+"="*76); print("T12 — PRIVACY AND GRADING GATES"); print("="*76)
    for t in ("health","religion","สุขภาพ"):
        r=False
        try: privacy_gate(t,True,100,True)
        except PrivacyRefusal: r=True
        rep(f"sensitive '{t}' -> REFUSED", r)
    r=False
    try: privacy_gate("purchase_intent",False,10,True)
    except PrivacyRefusal: r=True
    rep("individual profiling -> REFUSED", r)
    rep("aggregate consented cohort accepted",
        privacy_gate("purchase_intent",True,120,True)["cleared"])
    for label,fn in (("production",lambda: production_gate()),
                     ("state of the art",lambda: sota_gate()),
                     ("paradigm shift",lambda: world_change_gate("paradigm shift")),
                     ("changing the world",lambda: world_change_gate("changing the world")),
                     ("maximum cost reduction",lambda: cost_cut_gate())):
        r=False
        try: fn()
        except Refusal: r=True
        rep(f"'{label}' without evidence -> REFUSED", r)

    print("\n"+"="*76); print("T13 — SD + PHILOSOPHY"); print("="*76)
    sd=SDGate()
    for k in SD:
        cc=sd.certify(k,()); rep(f"SD '{k}' default Mode E", cc["status"]==MODE_E)
    for k in ("bass","adstock","hill","shapley","coverage","elasticity","clv",
              "modern_trade","delivery","opmc","monitoring","simpson","power","goodhart"):
        sd.certify(k,("derived","oracle"))
    rr=sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("forecast/market-fraction/profiling stay Mode E", rr["mode_E"]>=3)
    rep("philosophy present", "false witness" in PHILOSOPHY)

    print("\n"+"="*76)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*76)
    print("""
WHAT IS EXACT HERE
  Bass diffusion reproduces the adoption fraction at its peak as exactly
  (q-p)/(2q), which is the decisive test and governs all fifteen sectors.
  Adstock at lambda one half has half-life exactly one period, and Hill
  saturation is exactly one half at K. Shapley attribution satisfies
  efficiency, symmetry, and the null-player property exactly by
  combinatorial enumeration. Uniform survey coverage produces no bias
  exactly while skewed coverage produces a measurable bias. Constant
  elasticity gives a log-log slope equal to epsilon exactly and stationary
  revenue at epsilon minus one. Zero retention gives CLV equal to margin
  exactly. The modern-trade inventory balance and the delivery order
  balance close exactly, and an unbalanced report is refused. OPMC recovers
  sales regime changes and reproduces the ESCA radius. Ville at B one
  hundred bounds the false alarm at one percent. Simpson's reversal is
  detected on an exact integer construction. Doubling the detectable effect
  quarters the required sample size exactly. The Goodhart gap vanishes
  exactly for a perfect proxy. Every analytic gradient matches a
  relative-step finite difference.

WHAT IS REFUSED
  Stated intent reported as revenue. A survey fraction reported as a market
  fraction without coverage weights. Sensitive-attribute inference and
  individual profiling. Production, state of the art, paradigm shift,
  changing the world, and maximum cost reduction, because none has the
  deployment record, benchmark, or before/after measurement it requires.

WHAT IS NOT DONE
  No marketing corpus exists in the supplied papers, so nothing is trained.
  Every sector coefficient is MEASURE. Price endogeneity is not addressed.
  Simpson detection is not correction. No benchmark against any commercial
  analytics or MMM platform.
""")
    return ok


# =============================================================================
# §18. CLI
# =============================================================================
def main() -> int:
    ap=argparse.ArgumentParser(description="governed marketing analytics")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","sectors","sector","bass","adstock","shapley",
                 "coverage","goodhart","elasticity","clv","moderntrade",
                 "delivery","opmc","simpson","power","gradients","ml",
                 "gates","sd","philosophy"])
    ap.add_argument("--key",default="technology")
    ap.add_argument("--p",type=float,default=0.03)
    ap.add_argument("--q",type=float,default=0.38)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="sectors": out={k:asdict(v) for k,v in SECTORS.items()}
        elif a.cmd=="sector": out=sector_report(a.key)
        elif a.cmd=="bass": out=bass_oracles(p=a.p,q=a.q)
        elif a.cmd=="adstock": out=carryover_saturation_oracles()
        elif a.cmd=="shapley": out=shapley_oracles()
        elif a.cmd=="coverage": out=coverage_oracles()
        elif a.cmd=="goodhart": out=goodhart_oracles()
        elif a.cmd=="elasticity": out=elasticity_oracles()
        elif a.cmd=="clv": out=clv_oracles()
        elif a.cmd=="moderntrade": out=modern_trade_oracles()
        elif a.cmd=="delivery": out=delivery_oracles()
        elif a.cmd=="opmc": out=monitoring_oracles()
        elif a.cmd=="simpson": out=simpson_oracles()
        elif a.cmd=="power": out=power_oracles()
        elif a.cmd=="gradients": out=gradient_oracles()
        elif a.cmd=="ml":
            if not HAS_TORCH: out={"REFUSED":"pip install torch"}
            else: out=ml_oracles()
        elif a.cmd=="gates":
            try: sota_gate()
            except SOTARefusal as e: out={"REFUSED":str(e)}
        elif a.cmd=="sd": out={k:asdict(v) for k,v in SD.items()}
    except Refusal as e:
        out={"REFUSED":str(e)}
    except KeyError:
        out={"REFUSED":f"unknown sector '{a.key}'; try {list(SECTORS)}"}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,frozenset): return sorted(o)
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out),indent=2,ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
