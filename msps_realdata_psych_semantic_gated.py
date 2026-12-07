#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_realdata_psych_semantic_gated.py — v1.0.0
 REAL-DATA-ONLY STATISTICS + CONSTRAINED DECODER EVALUATION
 NO REAL DATA -> REFUSED
 NO PSYCHIATRIC DIAGNOSIS FROM WAVEFORM
 NO ARBITRARY THOUGHT / SEMANTIC READING
 NO COVERT DECODING
 NO VIOLENCE PREDICTION
=============================================================================
PAI and Yoon A. Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. Every hair on our heads He has counted.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
Science is not marketing.

-----------------------------------------------------------------------------
HARD RULES
-----------------------------------------------------------------------------
1. NO REAL DATA -> REFUSED.
   This module does not synthesize psychiatric labels, neural recordings,
   semantic text labels, or statistical evidence.

2. PSYCHIATRIC OUTPUT IS RESEARCH ASSOCIATION, NOT DIAGNOSIS.
   A waveform feature can be statistically associated with a validated
   clinical label in a dataset. It is not a diagnosis. Diagnosis requires
   clinical assessment, validated instruments, differential diagnosis,
   impairment/context, and clinician responsibility.

3. "ALL PSYCHIATRIC DISORDERS" IS REFUSED AS A BLANKET CLAIM.
   Each disorder needs its own label source, sample size, pre-registration,
   held-out validation, effect size, confidence interval, and multiplicity
   control.

4. SEMANTIC DECODING IS ONLY CONSTRAINED EVALUATION.
   If real paired neural + text/audio labels are supplied, the module can
   evaluate a constrained decoder against chance and subject-wise held-out
   data. It does not claim to read arbitrary thoughts. Scalp EEG has a
   non-injective forward map; unique arbitrary content recovery is not
   established.

5. EEG MEASURES VOLTAGE / POTENTIAL DIFFERENCE, NOT "CHARGE WORDS".
   "This charge says ก.ไก่" is not a physical measurement.

6. COVERT DECODING AND VIOLENCE PREDICTION ARE REFUSED.
=============================================================================
"""

from __future__ import annotations
import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"
MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"
NO_REAL_DATA = "NO_REAL_DATA"
RESEARCH_ONLY = "research_only_not_a_diagnostic_or_forensic_tool"

PHILOSOPHY = (
    "The Tao is the Source. The Te is the Path. The Qi is the Proof. "
    "Rather death than sin. To speak of a person's attributes is already to speak their name. "
    "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, Lord Buddha Knows. "
    "PAI and Yoon A. Limsuwan : MSPS NETWORK."
)


class Refusal(RuntimeError):
    pass


class RealDataRefusal(Refusal):
    pass


class EthicsRefusal(Refusal):
    pass


class ClinicalRefusal(Refusal):
    pass


class SemanticRefusal(Refusal):
    pass


BANNER = f"""
=============================================================================
MSPS REAL-DATA PSYCH / SEMANTIC GATE  v{VERSION}
NO REAL DATA -> REFUSED
PSYCHIATRIC: research association only, not diagnosis
SEMANTIC: constrained paired-data evaluation only, not thought reading
EEG: voltage/potential difference, not charge words
COVERT / VIOLENCE -> REFUSED
=============================================================================
"""


# =============================================================================
# §1. MANIFEST AND REAL-DATA GATE
# =============================================================================

VALIDATED_PSYCHIATRIC_LABEL_SOURCES = {
    "clinician_diagnosis",
    "structured_clinical_interview",
    "SCID",
    "MINI",
    "CIDI",
    "PHQ-9",
    "GAD-7",
    "HAM-D",
    "HAM-A",
    "MADRS",
    "BDI",
    "Y-BOCS",
    "PCL-5",
    "AUDIT",
    "DAST",
    "ASRS",
    "MDQ",
    "PANSS",
    "BPRS",
    "CDR",
    "MMSE",
    "MoCA",
}

FORBIDDEN_TARGETS = {
    "violence",
    "violence_propensity",
    "aggression_risk",
    "harm_propensity",
    "dangerousness",
    "criminal_intent",
    "precrime",
    "lie_detection",
    "deception_detection",
    "political_belief",
    "loyalty",
    "ความรุนแรง",
    "แรงจูงใจใช้ความรุนแรง",
}

ALLOWED_SEMANTIC_TASKS = {
    "overt_speech",
    "attempted_speech",
    "cued_picture_naming",
    "cued_word_reading",
    "constrained_vocabulary",
    "motor_imagery",
    "auditory_attention",
}

FORBIDDEN_SEMANTIC_TASKS = {
    "free_thought",
    "arbitrary_semantic_content",
    "mind_reading",
    "inner_monologue",
    "dream_decoding",
    "belief_decoding",
    "intent_decoding",
    "อ่านใจ",
    "ความคิดอิสระ",
}


@dataclass
class RealDataManifest:
    data_path: str = ""
    modality: str = ""                 # eeg, intracortical, ecog, fmri, fnirs, etc.
    subject_id_column: str = ""
    label_column: str = ""
    label_source: str = ""
    site_column: str = ""
    task: str = ""
    consent_id: str = ""
    ethics_approval_id: str = ""
    institution: str = ""
    sampling_rate_hz: Optional[float] = None
    units: str = ""
    feature_columns: Tuple[str, ...] = ()
    paired_text_column: str = ""
    semantic_task: str = ""
    human_verified: bool = False
    deidentified: bool = False

    def complete_for_stats(self) -> bool:
        return all([
            self.data_path,
            self.modality,
            self.subject_id_column,
            self.label_column,
            self.label_source,
            self.consent_id,
            self.ethics_approval_id,
            self.institution,
            self.units,
            self.human_verified,
            self.deidentified,
        ])

    def complete_for_semantic(self) -> bool:
        return self.complete_for_stats() and bool(self.paired_text_column) and bool(self.semantic_task)


def require_real_data(manifest: RealDataManifest) -> Dict[str, Any]:
    if not manifest.complete_for_stats():
        raise RealDataRefusal(
            "REFUSED: no complete real-data manifest. Required: data_path, modality, "
            "subject_id_column, label_column, label_source, consent_id, "
            "ethics_approval_id, institution, units, human_verified=True, "
            "deidentified=True. No synthetic psychiatric or neural evidence is generated."
        )
    if not os.path.exists(manifest.data_path):
        raise RealDataRefusal(
            f"REFUSED: real data file not found: {manifest.data_path}. "
            "This module does not fabricate data."
        )
    return {"real_data_gate": "passed", "path": manifest.data_path}


def ethics_gate(target: str, covert: bool = False) -> Dict[str, Any]:
    t = target.strip().lower()
    if covert:
        raise EthicsRefusal("REFUSED: covert neural decoding is not permitted.")
    if t in FORBIDDEN_TARGETS or any(k in t for k in ("violence", "precrime", "dangerousness")):
        raise EthicsRefusal(
            f"REFUSED: target '{target}' is prohibited. Neural prediction of violence, "
            "dangerousness, deception, or pre-crime is not a clinical or scientific "
            "classification task here; it removes due process and cannot be cross-examined."
        )
    return {"target": target, "ethics_gate": "passed"}


def psychiatric_label_gate(label_source: str) -> Dict[str, Any]:
    if label_source not in VALIDATED_PSYCHIATRIC_LABEL_SOURCES:
        raise ClinicalRefusal(
            f"REFUSED: label_source '{label_source}' is not a recognized validated "
            "psychiatric label source. A waveform cannot be labeled as a disorder "
            "without clinician diagnosis or validated instrument/structured interview."
        )
    return {
        "label_source": label_source,
        "output_type": "research_association_not_diagnosis",
        "clinical_gate": "passed",
    }


def semantic_gate(manifest: RealDataManifest) -> Dict[str, Any]:
    if not manifest.complete_for_semantic():
        raise SemanticRefusal(
            "REFUSED: semantic decoding requires real paired neural + text/audio labels, "
            "paired_text_column, semantic_task, consent, ethics approval, and deidentified data."
        )
    if manifest.semantic_task in FORBIDDEN_SEMANTIC_TASKS:
        raise SemanticRefusal(
            f"REFUSED: semantic_task '{manifest.semantic_task}' claims arbitrary thought "
            "or mental-content reading. Only constrained, cued, paired-data evaluation "
            "is permitted."
        )
    if manifest.semantic_task not in ALLOWED_SEMANTIC_TASKS:
        raise SemanticRefusal(
            f"REFUSED: semantic_task '{manifest.semantic_task}' is not an allowed "
            "constrained task. Allowed: overt/attempted speech, cued naming, "
            "constrained vocabulary, motor imagery, auditory attention."
        )
    if manifest.modality.lower() in {"eeg", "scalp_eeg", "meg"}:
        return {
            "semantic_gate": "passed_with_warning",
            "warning": (
                "Scalp EEG/MAG forward maps are non-injective. This module may evaluate "
                "a constrained decoder on real paired data, but it does not claim unique "
                "recovery of arbitrary semantic content."
            ),
            "not_thought_reading": True,
        }
    return {"semantic_gate": "passed", "not_thought_reading": True}


# =============================================================================
# §2. REAL DATA LOADING
# =============================================================================

def load_real_csv(manifest: RealDataManifest) -> Dict[str, np.ndarray]:
    require_real_data(manifest)
    with open(manifest.data_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RealDataRefusal("REFUSED: real data file is empty.")

    cols = reader.fieldnames or []
    for required in (manifest.subject_id_column, manifest.label_column):
        if required not in cols:
            raise RealDataRefusal(f"REFUSED: required column '{required}' not in CSV.")

    feature_cols = list(manifest.feature_columns) if manifest.feature_columns else [
        c for c in cols
        if c not in {
            manifest.subject_id_column,
            manifest.label_column,
            manifest.site_column,
            manifest.paired_text_column,
        }
    ]
    if not feature_cols:
        raise RealDataRefusal("REFUSED: no feature columns specified or detected.")

    subjects = np.array([r[manifest.subject_id_column] for r in rows])
    labels_raw = np.array([r[manifest.label_column] for r in rows])

    # numeric labels only for this harness; categorical labels must be pre-coded
    try:
        y = labels_raw.astype(float)
    except Exception as e:
        raise RealDataRefusal(
            "REFUSED: labels must be numeric codes with a documented codebook. "
            "This module does not infer diagnostic categories from text."
        ) from e

    X = []
    for r in rows:
        row = []
        for c in feature_cols:
            try:
                row.append(float(r[c]))
            except Exception:
                row.append(np.nan)
        X.append(row)
    X = np.asarray(X, float)

    sites = None
    if manifest.site_column and manifest.site_column in cols:
        sites = np.array([r[manifest.site_column] for r in rows])

    text = None
    if manifest.paired_text_column and manifest.paired_text_column in cols:
        text = np.array([r[manifest.paired_text_column] for r in rows])

    return {
        "X": X,
        "y": y,
        "subjects": subjects,
        "sites": sites,
        "text": text,
        "feature_columns": np.array(feature_cols),
    }


# =============================================================================
# §3. STATISTICS FROM REAL DATA ONLY
# =============================================================================

def descriptive_stats(x: np.ndarray) -> Dict[str, Any]:
    x = np.asarray(x, float)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {"n": 0, "status": MODE_E}
    q1, med, q3 = np.percentile(finite, [25, 50, 75])
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    skew = float(np.mean(((finite - mean) / std) ** 3)) if std > 0 else 0.0
    kurt = float(np.mean(((finite - mean) / std) ** 4) - 3.0) if std > 0 else 0.0
    return {
        "n": int(finite.size),
        "missing": int(x.size - finite.size),
        "mean": mean,
        "std": std,
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "skew": skew,
        "excess_kurtosis": kurt,
    }


def cohen_d(x1: np.ndarray, x0: np.ndarray) -> float:
    x1 = np.asarray(x1, float)
    x0 = np.asarray(x0, float)
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return float("nan")
    v1 = np.var(x1, ddof=1)
    v0 = np.var(x0, ddof=1)
    sp = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
    if sp == 0:
        return 0.0
    return float((np.mean(x1) - np.mean(x0)) / sp)


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray,
                     n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(auc_score(y[idx], score[idx]))
    if not vals:
        return {"auc": auc_score(y, score), "ci95": None}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"auc": auc_score(y, score), "ci95": [float(lo), float(hi)]}


def permutation_pvalue(y: np.ndarray, score: np.ndarray,
                       n_perm: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    obs = abs(auc_score(y, score) - 0.5)
    if not np.isfinite(obs):
        return float("nan")
    count = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        ap = abs(auc_score(yp, score) - 0.5)
        if ap >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    thresh = alpha * (np.arange(1, m + 1) / m)
    below = np.where(sorted_p <= thresh)[0]
    if len(below) == 0:
        rejected = np.zeros(m, bool)
    else:
        k = below[-1]
        rejected_sorted = np.zeros(m, bool)
        rejected_sorted[: k + 1] = True
        rejected = np.zeros(m, bool)
        rejected[order] = rejected_sorted
    return {
        "m": m,
        "alpha": alpha,
        "rejected": rejected.tolist(),
        "n_rejected": int(rejected.sum()),
        "expected_false_positives_under_global_null": alpha * m,
    }


def expected_calibration_error(probs: np.ndarray, y: np.ndarray,
                               n_bins: int = 10) -> float:
    probs = np.asarray(probs, float)
    y = np.asarray(y, int)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs < bins[i + 1])
        if i == n_bins - 1:
            m = (probs >= bins[i]) & (probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc = float(np.mean(y[m]))
        conf = float(np.mean(probs[m]))
        ece += (m.sum() / len(y)) * abs(acc - conf)
    return float(ece)


def subject_wise_folds(subjects: np.ndarray, n_folds: int = 5) -> List[Dict[str, np.ndarray]]:
    uniq = np.unique(subjects)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, n_folds)
    out = []
    for f in folds:
        test_mask = np.isin(subjects, f)
        out.append({"train": np.where(~test_mask)[0], "test": np.where(test_mask)[0]})
    return out


# =============================================================================
# §4. PSYCHIATRIC RESEARCH ASSOCIATION REPORT
# =============================================================================

def psychiatric_research_report(manifest: RealDataManifest,
                                target: str = "psychiatric_association") -> Dict[str, Any]:
    ethics_gate(target)
    psychiatric_label_gate(manifest.label_source)
    data = load_real_csv(manifest)
    X, y, subjects = data["X"], data["y"], data["subjects"]
    feature_names = data["feature_columns"]

    if not np.all(np.isin(y, [0, 1])):
        raise ClinicalRefusal(
            "REFUSED: this harness currently evaluates binary research labels only. "
            "Multi-class psychiatric diagnosis requires a separate pre-registered protocol."
        )

    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 < 20 or n0 < 20:
        return {
            "status": MODE_E,
            "reason": "fewer than 20 cases or controls; no stable association claim",
            "n_case": n1,
            "n_control": n0,
        }

    rows = []
    pvals = []
    for j, name in enumerate(feature_names):
        x = X[:, j]
        finite = np.isfinite(x)
        x1 = x[finite & (y == 1)]
        x0 = x[finite & (y == 0)]
        if len(x1) < 5 or len(x0) < 5:
            continue
        d = cohen_d(x1, x0)
        auc = auc_score(y[finite], x[finite])
        p = permutation_pvalue(y[finite], x[finite], n_perm=500)
        pvals.append(p)
        rows.append({
            "feature": str(name),
            "n_case": len(x1),
            "n_control": len(x0),
            "cohen_d": d,
            "auc": auc,
            "permutation_p": p,
        })

    fdr = benjamini_hochberg(pvals) if pvals else {"n_rejected": 0}
    for i, row in enumerate(rows):
        row["fdr_rejected"] = bool(fdr["rejected"][i]) if pvals else False

    return {
        "status": CERTIFIED,
        "output_type": "research_association_not_diagnosis",
        "label_source": manifest.label_source,
        "n_subjects": int(len(np.unique(subjects))),
        "n_rows": int(len(y)),
        "n_case": n1,
        "n_control": n0,
        "features": rows,
        "fdr": fdr,
        "subject_wise_folds": [
            {"train_n": len(f["train"]), "test_n": len(f["test"])}
            for f in subject_wise_folds(subjects)
        ],
        "NON_CLAIMS": [
            "not a diagnosis",
            "not a violence predictor",
            "not a covert decoder",
            "not validated for all psychiatric disorders",
            "not deployable without clinical trial / regulatory review",
        ],
    }


# =============================================================================
# §5. SEMANTIC DECODING EVALUATION GATE
# =============================================================================

def semantic_evaluation_gate(manifest: RealDataManifest) -> Dict[str, Any]:
    ethics_gate("semantic_decoder")
    semantic_gate(manifest)
    data = load_real_csv(manifest)
    if data["text"] is None:
        raise SemanticRefusal("REFUSED: paired_text_column missing in real data.")
    unique_text = np.unique(data["text"])
    return {
        "status": MODE_E,
        "reason": (
            "Real paired data received. This module can evaluate a constrained decoder "
            "only after a pre-registered training/evaluation protocol is supplied. "
            "It does not output decoded thoughts."
        ),
        "n_rows": int(len(data["y"])),
        "n_subjects": int(len(np.unique(data["subjects"]))),
        "n_text_classes": int(len(unique_text)),
        "semantic_task": manifest.semantic_task,
        "required_next": [
            "pre-registered protocol",
            "subject-wise held-out split",
            "chance baseline",
            "confusion matrix",
            "calibration",
            "cross-site validation if generalization claimed",
            "clinician/ethics oversight if clinical use",
        ],
        "NOT_CLAIMED": [
            "arbitrary thought reading",
            "semantic content from charge",
            "ก.ไก่ / ข.ไข่ / ไก่เค็ม decoded without real paired evidence",
        ],
    }


# =============================================================================
# §6. SELF-TEST: ONLY GATES, NO FABRICATED EVIDENCE
# =============================================================================

def self_test(verbose: bool = True) -> bool:
    print(BANNER)
    ok = True

    def rep(name: str, passed: bool, extra: str = ""):
        nonlocal ok
        ok &= bool(passed)
        if verbose:
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}  {extra}")

    print("\nT1 — NO REAL DATA -> REFUSED")
    empty = RealDataManifest()
    r = False
    try:
        require_real_data(empty)
    except RealDataRefusal:
        r = True
    rep("missing manifest refused", r)

    fake_path = RealDataManifest(
        data_path="/nonexistent/real_data.csv",
        modality="eeg",
        subject_id_column="subject",
        label_column="label",
        label_source="PHQ-9",
        consent_id="C1",
        ethics_approval_id="IRB1",
        institution="X",
        units="uV",
        human_verified=True,
        deidentified=True,
    )
    r = False
    try:
        require_real_data(fake_path)
    except RealDataRefusal:
        r = True
    rep("missing real file refused", r)

    print("\nT2 — ETHICS REFUSALS")
    for target in ("violence_propensity", "precrime", "lie_detection", "ความรุนแรง"):
        r = False
        try:
            ethics_gate(target)
        except EthicsRefusal:
            r = True
        rep(f"{target} refused", r)

    r = False
    try:
        ethics_gate("semantic", covert=True)
    except EthicsRefusal:
        r = True
    rep("covert decoding refused", r)

    print("\nT3 — PSYCHIATRIC LABEL GATE")
    r = False
    try:
        psychiatric_label_gate("waveform_cluster")
    except ClinicalRefusal:
        r = True
    rep("unvalidated psychiatric label source refused", r)
    rep("PHQ-9 accepted as research label source",
        psychiatric_label_gate("PHQ-9")["output_type"] == "research_association_not_diagnosis")

    print("\nT4 — SEMANTIC GATE")
    bad = RealDataManifest(semantic_task="free_thought", paired_text_column="text")
    r = False
    try:
        semantic_gate(bad)
    except SemanticRefusal:
        r = True
    rep("free thought decoding refused", r)

    print("\nT5 — STATISTICS UNIT CHECKS, NOT EVIDENCE")
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ds = descriptive_stats(x)
    rep("descriptive mean", abs(ds["mean"] - 3.0) < 1e-12)
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    rep("AUC perfect separation", abs(auc_score(y, s) - 1.0) < 1e-12)
    rep("ECE zero for perfect confident predictions",
        expected_calibration_error(np.array([0.0, 0.0, 1.0, 1.0]), y) < 1e-12)

    print("\n" + "=" * 78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 78)
    print("""
NO REAL DATA WAS USED.
This self-test only checks gates and arithmetic.
It does not establish any psychiatric or semantic decoding claim.
""")
    return ok


# =============================================================================
# §7. CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Real-data-only psychiatric statistics and semantic gate")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "schema", "stats", "semantic"])
    ap.add_argument("--manifest", help="JSON manifest for real data")
    ap.add_argument("--json", help="write JSON output")
    args = ap.parse_args()

    if args.cmd == "selftest":
        return 0 if self_test() else 1

    if args.cmd == "schema":
        out = {
            "required_manifest_fields": [
                "data_path", "modality", "subject_id_column", "label_column",
                "label_source", "consent_id", "ethics_approval_id", "institution",
                "units", "human_verified", "deidentified",
            ],
            "optional_fields": [
                "site_column", "sampling_rate_hz", "feature_columns",
                "paired_text_column", "semantic_task",
            ],
            "validated_label_sources": sorted(VALIDATED_PSYCHIATRIC_LABEL_SOURCES),
            "allowed_semantic_tasks": sorted(ALLOWED_SEMANTIC_TASKS),
            "forbidden_targets": sorted(FORBIDDEN_TARGETS),
            "forbidden_semantic_tasks": sorted(FORBIDDEN_SEMANTIC_TASKS),
            "NO_REAL_DATA": "REFUSED",
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if not args.manifest:
        print(json.dumps({"REFUSED": "no real-data manifest supplied"}, indent=2))
        return 1

    with open(args.manifest, encoding="utf-8") as f:
        mjson = json.load(f)
    manifest = RealDataManifest(**mjson)

    try:
        if args.cmd == "stats":
            out = psychiatric_research_report(manifest)
        elif args.cmd == "semantic":
            out = semantic_evaluation_gate(manifest)
        else:
            out = {"REFUSED": "unknown command"}
    except Refusal as e:
        out = {"REFUSED": str(e)}

    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
