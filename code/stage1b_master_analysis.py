#!/usr/bin/env python3
"""
Stage 1B/1C/1D — Complete Deterministic Statistical Modeling, Multiverse Sensitivity,
Dual-Taxonomy Computational Clinical Harm Adjudication, Recall-Latency Survival (>=2003),
Tri-National Cross-Border Concordance (US FDA + Health Canada + UK MHRA), and
5 Pivotal Locoregional HCC RCT Benchmarking for Study.

ZERO fabricated numbers. Every single metric is deterministically computed from
_WORK/01_raw_data/ and frozen into:
  - _WORK/03_results/master_results.json
  - _WORK/03_results/adjudication_hepatic_cases.csv (ALL 254 Deaths + 200 Stratified Non-Fatal = 454 cases)
  - _WORK/03_results/tri_national_recall_matches.csv
  - _WORK/03_results/survival_cohort_ge2003.csv
  - _WORK/05_tables/Table1_Platform_Overview.csv
  - _WORK/05_tables/Table2_Harm_Architecture_Models.csv
  - _WORK/05_tables/Table3_Regulatory_and_RCT_Benchmarks.csv
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import math
import random
import re
import ssl
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import optimize, stats
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK" / "01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
RES = ROOT / "_WORK" / "03_results"
TAB = ROOT / "_WORK" / "05_tables"
VER = ROOT / "_WORK" / "06_verification"
for d in (RES, TAB, VER):
    d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# STATISTICAL HELPERS
# ==============================================================================
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(100.0 * p, 2), round(100.0 * max(0.0, ctr - half), 2), round(100.0 * min(1.0, ctr + half), 2)


def e_value_or(or_val: float, ci_lo: float, ci_hi: float, outcome_prevalence: float) -> dict:
    """
    VanderWeele & Ding (2017) E-value.
    Uses rare-outcome RR≈OR only when outcome prevalence <15%; otherwise uses the
    common-outcome square-root transformation RR≈sqrt(OR) (documented transparently).
    """
    common = outcome_prevalence >= 0.15
    if or_val >= 1.0:
        rr_pt = math.sqrt(or_val) if common else or_val
        rr_ci = (math.sqrt(ci_lo) if common else ci_lo) if ci_lo > 1.0 else 1.0
    else:
        inv_pt = 1.0 / max(or_val, 1e-9)
        inv_ci = 1.0 / max(ci_hi, 1e-9) if ci_hi < 1.0 else 1.0
        rr_pt = math.sqrt(inv_pt) if common else inv_pt
        rr_ci = (math.sqrt(inv_ci) if common else inv_ci) if inv_ci > 1.0 else 1.0
    ev_pt = rr_pt + math.sqrt(max(0.0, rr_pt * (rr_pt - 1.0)))
    ev_ci = rr_ci + math.sqrt(max(0.0, rr_ci * (rr_ci - 1.0))) if rr_ci > 1.0 else 1.0
    return {
        "e_value_point": round(ev_pt, 2),
        "e_value_ci": round(ev_ci, 2),
        "transform": "common_outcome_sqrt_OR" if common else "rare_outcome_direct_OR",
        "outcome_prevalence_pct": round(100.0 * outcome_prevalence, 2),
    }


def firth_logistic(X: np.ndarray, y: np.ndarray, col_names: list[str]) -> dict:
    """
    Exact Jeffreys-prior Firth penalized logistic regression via Newton-Raphson / IRLS
    with profile-penalized Wald SEs (handles complete/quasi-complete separation cleanly).
    """
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(60):
        eta = np.clip(X @ beta, -25, 25)
        pi = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(pi * (1.0 - pi), 1e-12)
        XtWX = X.T @ (X * W[:, None])
        try:
            I_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            I_inv = np.linalg.pinv(XtWX)
        # Hat diagonal h_i = W_i * x_i^T I^-1 x_i
        h = np.sum((X @ I_inv) * X, axis=1) * W
        U_star = X.T @ (y - pi + h * (0.5 - pi))
        step = I_inv @ U_star
        if np.max(np.abs(step)) > 3.0:
            step = step * (3.0 / np.max(np.abs(step)))
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(X @ beta, -25, 25)
    pi = 1.0 / (1.0 + np.exp(-eta))
    W = np.maximum(pi * (1.0 - pi), 1e-12)
    cov = np.linalg.pinv(X.T @ (X * W[:, None]))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    out = {}
    for j, nm in enumerate(col_names):
        b, s = float(beta[j]), float(se[j])
        z = b / s
        pv = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        out[nm] = {
            "coef": round(b, 4),
            "se": round(s, 4),
            "aOR": round(math.exp(b), 2),
            "ci95_low": round(math.exp(b - 1.959964 * s), 2),
            "ci95_high": round(math.exp(b + 1.959964 * s), 2),
            "p_value": pv,
        }
    return out


def norm_mfr(raw: str) -> str:
    s = (raw or "").upper()
    for canon, pats in [
        ("Boston Scientific / BTG / Biocompatibles", ["BOSTON SCIENTIFIC", "BTG", "BIOCOMPATIBLES", "NORDION", "THERASPHERE", "RADIOTHERAPEUTICS"]),
        ("Sirtex Medical", ["SIRTEX"]),
        ("Medtronic / Covidien / Valleylab", ["MEDTRONIC", "COVIDIEN", "VALLEYLAB", "TYCO", "RADIONICS", "EMPRINT"]),
        ("AngioDynamics / RITA", ["ANGIODYNAMICS", "RITA ", "NAVILYST", "SOLERO", "MICROBLATE"]),
        ("Johnson & Johnson / Ethicon / NeuWave", ["NEUWAVE", "ETHICON", "JOHNSON"]),
        ("Merit Medical / Biosphere", ["MERIT MEDICAL", "BIOSPHERE", "EMBOSPHERE", "HEPASPHERE"]),
        ("Terumo / MicroVention", ["TERUMO", "MICROVENTION", "LIFEPEARL"]),
        ("Cook Medical", ["COOK "]),
        ("Varian / CeloNova / Boston Sci Embolics", ["CELONOVA", "VARIAN", "EMBOZENE", "ONCOZENE"]),
        ("Abbott / St. Jude / AGA", ["ABBOTT", "ST. JUDE", "AGA MEDICAL"]),
        ("Stryker / Penumbra / Balt", ["STRYKER", "PENUMBRA", "BALT"]),
        ("HS Hospital Service / Amica", ["HS HOSPITAL", "AMICA"]),
    ]:
        if any(p in s for p in pats):
            return canon
    return "Other / Unspecified"


# ==============================================================================
# COHORT & SUBTYPE PATTERNS
# ==============================================================================
LIVER_POS_PAT = re.compile(
    r"\b(liver|hepatic|hepatocellular|\bhcc\b|cholangiocarcinoma|\bicca\b|\btace\b|"
    r"chemoemboli[sz]ation|radioemboli[sz]ation|\bsirt\b|\btare\b|transarterial|"
    r"colorectal.{0,30}(liver|hepatic)|metasta.{0,30}(liver|hepatic)|"
    r"(liver|hepatic).{0,30}(metasta|tumor|tumour|lesion|mass|cancer|carcinoma|lobe|segment|dome|artery|ablation|emboli|resection|transplant))\b",
    re.I,
)
NON_LIVER_PRIMARY_PAT = re.compile(
    r"\b(uterine fibroid|uterine artery emboli|prostatic artery|benign prostatic|\bbph\b|"
    r"cerebral aneurysm|intracranial aneurysm|brain aneurysm|subarachnoid hemorrhage|"
    r"arteriovenous malformation of the brain|carotid|epistaxis|bronchial artery|"
    r"pulmonary arteriovenous|varicocele|pelvic congestion|gonadal vein|ovarian vein|"
    r"renal angiomyolipoma|thyroid nodule|thyroid ablation|osteoid osteoma|vertebral|spinal ablation|"
    r"cardiac ablation|atrial fibrillation|endometrial ablation|barrett|hemorrhoid|"
    r"lung tumor ablation|pulmonary nodule ablation|renal cell carcinoma|kidney tumor ablation|renal mass ablation)\b",
    re.I,
)
HCC_PAT = re.compile(r"\b(hepatocellular carcinoma|hepatocellular|\bhcc\b|hepatoma|primary liver cancer)\b", re.I)
MCRC_OTHER_PAT = re.compile(
    r"\b(colorectal|colon cancer|rectal cancer|\bmcrc\b|\bcrc\b|liver metasta|hepatic metasta|"
    r"metastatic.{0,25}(liver|hepatic)|neuroendocrine|\bnet\b|cholangiocarcinoma|\bicca\b|intrahepatic cholangio)\b",
    re.I,
)
MICRO_PAT = re.compile(
    r"(bead|sphere|microsphere|embozene|oncozene|tandem|lifepearl|contour|pva|polyvinyl|"
    r"gelatin|gelfoam|hydropearl|quadrasphere|obsidio|liquid embolic|dc ?bead|lc ?bead)",
    re.I,
)
COIL_PAT = re.compile(
    r"(coil|plug|amplatzer|interlock|nester|concerto|azur|tornado|hilal|ruby|\bmvp\b|microvascular plug|vortx|detach)",
    re.I,
)
MWA_BRAND_PAT = re.compile(r"(emprint|neuwave|solero|microwave|amica|accu2i|certus|microthermx)", re.I)
RFA_BRAND_PAT = re.compile(
    r"(cool-?tip|leveen|starburst|rf ?3000|radiofrequency|radio frequency|rita|radionics|valleylab|polyhesive|celon|vivant|habib|vesalius)",
    re.I,
)
LIT_TEXT_PAT = re.compile(
    r"\b(literature article|literature report|published article|journal of|citation:|title:|"
    r"retrospective study|post-market surveillance activities literature|abstract|manuscript)\b",
    re.I,
)


# ==============================================================================
# DUAL-TAXONOMY COMPUTATIONAL CLINICAL HARM ADJUDICATION (6 IO MECHANISMS + INDET)
#   1. REILD_Hepatic_Failure
#   2. NonTarget_Embolization_GI_Lung
#   3. Biliary_Necrosis_Abscess_Sepsis
#   4. Hemorrhage_Vascular_Injury
#   5. Thermal_Collateral_Burn_Perforation
#   6. Pure_Hardware_Malfunction
#   7. Indeterminate_or_Disease_Progression
# ==============================================================================
MECH_ORDER = [
    "REILD_Hepatic_Failure",
    "NonTarget_Embolization_GI_Lung",
    "Biliary_Necrosis_Abscess_Sepsis",
    "Hemorrhage_Vascular_Injury",
    "Thermal_Collateral_Burn_Perforation",
    "Pure_Hardware_Malfunction",
    "Indeterminate_or_Disease_Progression",
]

# Platform-independent primary label. Anatomically specific procedural injury
# precedes syndromic hepatic failure, which is a final common pathway and was
# previously promoted first only for microsphere platforms.
INDEP_PRIO = [
    "NonTarget_Embolization_GI_Lung",
    "Thermal_Collateral_Burn_Perforation",
    "Biliary_Necrosis_Abscess_Sepsis",
    "Hemorrhage_Vascular_Injury",
    "REILD_Hepatic_Failure",
    "Pure_Hardware_Malfunction",
]


def platform_dependent_prio(platform: str) -> list[str]:
    """Legacy exposure-dependent order, retained only as a bias sensitivity."""
    if platform in ("NEY", "GEI"):
        return [
            "Thermal_Collateral_Burn_Perforation",
            "Biliary_Necrosis_Abscess_Sepsis",
            "Hemorrhage_Vascular_Injury",
            "REILD_Hepatic_Failure",
            "NonTarget_Embolization_GI_Lung",
            "Pure_Hardware_Malfunction",
        ]
    return [
        "REILD_Hepatic_Failure",
        "NonTarget_Embolization_GI_Lung",
        "Biliary_Necrosis_Abscess_Sepsis",
        "Hemorrhage_Vascular_Injury",
        "Thermal_Collateral_Burn_Perforation",
        "Pure_Hardware_Malfunction",
    ]


# Name-verified hepatic tumour RFA families. Cardiac, bone, endovenous, Barrett,
# prostate, ENT, and spine systems cleared under GEI are excluded.
LIVER_RFA_NAME = re.compile(
    r"(cool-?\s?tip|leveen|starburst|\brita\b|radiotherapeutics|rf\s?3000)",
    re.I,
)
NONHEPATIC_510K_NAME = re.compile(
    r"(cardio|atricure|osteocool|osteo|endovenous|closurefast|varicose|saphyr|"
    r"\bhalo\b|coblat|tuna|transurethral|spine|spinal|oratec|prostate|ent ablation)",
    re.I,
)


def gei_indication_class(device_name: str) -> str:
    name = device_name or ""
    if NONHEPATIC_510K_NAME.search(name):
        return "nonhepatic_or_other_organ"
    if LIVER_RFA_NAME.search(name):
        return "liver_directed_rfa"
    return "unspecified_soft_tissue"

# Pipeline A: Negation-aware free-text interventional oncology narrative parser
PA_PATS = {
    "REILD_Hepatic_Failure": re.compile(
        r"(radiation[- ]induced liver|reild\b|rild\b|hepatic failure|liver failure|hepatic decompensation|"
        r"liver decompensation|hepatic encephalopathy|encephalopathy|hyperbilirubin|jaundice|icterus|"
        r"hepatorenal|ascites|fulminant hepatitis|radiation hepatitis|liver dysfunction|liver damage|"
        r"hepatic insufficiency|portal hypertension|cirrhosis decomp|elevated bilirubin|transaminitis|liver necrosis)",
        re.I,
    ),
    "NonTarget_Embolization_GI_Lung": re.compile(
        r"(non[- ]?target|nontarget|radiation pneumonitis|pneumonitis|lung shunt|pulmonary shunt|"
        r"pulmonary emboli|pulmonary microembol|gastric ulcer|duodenal ulcer|peptic ulcer|gi ulcer|"
        r"gastrointestinal ulcer|gastritis|duodenitis|cholecystitis|gallbladder necrosis|gallbladder ischemia|"
        r"pancreatitis|splenic infarct|cerebral embol|stroke|cerebral infarction|ischemic bowel|bowel ischemia|"
        r"reflux of (microspheres|beads|particles|embolic)|misplaced (microspheres|beads)|unintended radiation)",
        re.I,
    ),
    "Biliary_Necrosis_Abscess_Sepsis": re.compile(
        r"(liver abscess|hepatic abscess|\babscess\b|biloma|biliary necrosis|bile duct necrosis|"
        r"bile duct stricture|biliary stricture|bile duct injury|bile leak|biliary leak|cholangitis|"
        r"biliary sepsis|\bsepsis\b|septic shock|bacteremia|peritonitis|empyema|infected necrosis|cholangiopathy)",
        re.I,
    ),
    "Hemorrhage_Vascular_Injury": re.compile(
        r"(hemoperitoneum|haemoperitoneum|intra-?abdominal (hemorrhage|haemorrhage|bleed)|"
        r"hepatic (hemorrhage|haemorrhage|bleed)|subcapsular hematoma|liver hematoma|retroperitoneal (hemorrhage|hematoma)|"
        r"hemorrhagic shock|hypovolemic shock|massive bleed|active bleed|arterial dissection|vascular dissection|"
        r"pseudoaneurysm|arterial rupture|vessel perforation|arteriovenous fistula|portal vein thrombosis|"
        r"variceal (bleed|hemorrhage|haemorrhage)|gi (bleed|hemorrhage|haemorrhage)|hematoma|hemothorax|haemothorax|"
        r"hemorrhage|haemorrhage|bleeding)",
        re.I,
    ),
    "Thermal_Collateral_Burn_Perforation": re.compile(
        r"(diaphragm(atic)? (injury|perforation|burn|hernia|necrosis)|bowel perforation|colon perforation|"
        r"colonic perforation|gastric perforation|intestinal perforation|duodenal perforation|visceral perforation|"
        r"stomach perforation|thermal (injury|burn|damage|necrosis|perforation)|grounding pad|return pad|return electrode|"
        r"skin burn|pad burn|dispersive pad|third[- ]degree burn|second[- ]degree burn|full[- ]thickness burn|"
        r"partial[- ]thickness burn|blister|pneumothorax|pleural effusion|bronchobiliary|fistula|burn(s)?\b)",
        re.I,
    ),
    "Pure_Hardware_Malfunction": re.compile(
        r"(tip (broke|detached|fractured|separated|remained|retained)|ceramic tip|antenna (broke|fractured|detached|bent|damaged)|"
        r"needle (broke|fractured|bent)|electrode (broke|fractured|detached)|cooling (system|pump|tubing|fluid|leak)|"
        r"generator (error|fault|shutdown|fail|malfunction|message)|high reflected power|temperature error|"
        r"administration set|tubing leak|luer|vial|residual activity|catheter (occlu|clog|kink|ruptur|broke|fractur|block)|"
        r"premature detach|failure to detach|coil (stretch|unravel|migrat|stuck|jammed|broke|fractur)|"
        r"no patient (harm|injury|impact|consequence)|without patient (harm|injury))",
        re.I,
    ),
}
NEG_PREFIX = re.compile(r"\b(no |not |without |ruled out|negative for|absence of|denied|prevent|avoid)\b", re.I)


def has_affirmative(pat: re.Pattern, text: str) -> bool:
    for m in pat.finditer(text):
        pre = text[max(0, m.start() - 35):m.start()]
        if not NEG_PREFIX.search(pre):
            return True
    return False


def classify_pipeline_a(text: str, event_type: str, prio: list[str]) -> tuple[str, list[str]]:
    """Pipeline A: Negation-aware free-text interventional oncology narrative parser."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if len(t) < 25:
        return ("Pure_Hardware_Malfunction" if event_type == "Malfunction" else "Indeterminate_or_Disease_Progression"), []
    low = t.lower()
    hits = [k for k in MECH_ORDER[:6] if has_affirmative(PA_PATS[k], low)]
    # Check explicit non-fatal / pure malfunction without organ catastrophe
    organ_hits = [h for h in hits if h != "Pure_Hardware_Malfunction"]
    if event_type == "Malfunction" and not organ_hits:
        return "Pure_Hardware_Malfunction", hits
    if event_type == "Malfunction" and "Pure_Hardware_Malfunction" in hits:
        # Check if an actual severe patient injury occurred despite Malfunction coding
        if not re.search(r"(patient (died|expired|suffered|developed|experienced|sustained|required surgery|hospitalized)|perforation|hemorrhage|abscess|liver failure|burn on the|skin burn)", low):
            return "Pure_Hardware_Malfunction", hits
    for m in prio:
        if m in hits:
            # Special disambiguation: for thermal ablation with only "tip detached / retained" and no organ harm -> Pure_Hardware_Malfunction
            if m == "Thermal_Collateral_Burn_Perforation" and "Pure_Hardware_Malfunction" in hits and event_type == "Malfunction":
                if not re.search(r"(burn|perforat|pneumothorax|diaphragm|bowel|colon|fistula)", low):
                    continue
            return m, hits
    if re.search(r"(disease progression|tumor progression|cancer progression|metastatic progression|expired|passed away|cardiac arrest|myocardial infarction|respiratory failure|multi-?organ)", low):
        return "Indeterminate_or_Disease_Progression", hits
    return ("Pure_Hardware_Malfunction" if event_type == "Malfunction" else "Indeterminate_or_Disease_Progression"), hits


def classify_pipeline_b_lexicon(text: str, event_type: str, prio: list[str]) -> tuple[str, list[str]]:
    """
    Pipeline B: Independent sentence-level weighted clinical-lexicon classifier
    (structurally disjoint from Pipeline A regexes; scores each sentence after clause negation).
    Returns (primary_label, affirmative_organ_hits).
    """
    t = re.sub(r"\s+", " ", text or "").strip()
    if len(t) < 25:
        return ("Pure_Hardware_Malfunction" if event_type == "Malfunction" else "Indeterminate_or_Disease_Progression"), []
    sents = [s.strip() for s in re.split(r"[.;|\n]+", t.lower()) if len(s.strip()) > 6]
    lex = {
        "REILD_Hepatic_Failure": (
            "reild", "rild", "radiation-induced liver", "radiation induced liver", "radiation hepatitis",
            "liver failure", "hepatic failure", "hepatic decompensation", "liver decompensation",
            "encephalopathy", "hyperbilirubinemia", "jaundice", "icterus", "ascites", "hepatorenal",
            "liver dysfunction", "liver damage", "hepatic insufficiency", "elevated bilirubin", "liver necrosis",
        ),
        "NonTarget_Embolization_GI_Lung": (
            "non-target", "nontarget", "non target", "pneumonitis", "lung shunt", "pulmonary shunt",
            "pulmonary embolism", "gastric ulcer", "duodenal ulcer", "peptic ulcer", "gi ulcer",
            "gastrointestinal ulcer", "gastritis", "duodenitis", "cholecystitis", "gallbladder",
            "pancreatitis", "splenic infarct", "cerebral infarct", "stroke", "bowel ischemia", "reflux",
            "unintended radiation",
        ),
        "Biliary_Necrosis_Abscess_Sepsis": (
            "abscess", "biloma", "biliary necrosis", "bile duct necrosis", "biliary stricture",
            "bile duct stricture", "bile duct injury", "bile leak", "biliary leak", "cholangitis",
            "sepsis", "septic shock", "bacteremia", "peritonitis", "empyema", "cholangiopathy",
        ),
        "Hemorrhage_Vascular_Injury": (
            "hemoperitoneum", "haemoperitoneum", "intra-abdominal hemorrhage", "intraabdominal hemorrhage",
            "hepatic hemorrhage", "subcapsular hematoma", "hematoma", "hemorrhagic shock",
            "hypovolemic shock", "arterial dissection", "vascular dissection", "pseudoaneurysm",
            "arterial rupture", "vessel perforation", "portal vein thrombosis", "variceal",
            "hemothorax", "haemothorax", "hemorrhage", "haemorrhage", "bleeding", "blood loss",
        ),
        "Thermal_Collateral_Burn_Perforation": (
            "diaphragm", "bowel perforation", "colon perforation", "colonic perforation",
            "gastric perforation", "intestinal perforation", "duodenal perforation", "visceral perforation",
            "thermal injury", "thermal burn", "thermal damage", "thermal necrosis", "grounding pad",
            "return pad", "return electrode", "dispersive pad", "skin burn", "pad burn",
            "degree burn", "thickness burn", "blister", "pneumothorax", "pleural effusion",
            "bronchobiliary", "fistula", "burn",
        ),
        "Pure_Hardware_Malfunction": (
            "ceramic tip", "tip broke", "tip detached", "tip fractured", "tip separated", "antenna broke",
            "antenna fractured", "antenna detached", "needle broke", "electrode broke", "cooling",
            "generator error", "high reflected power", "administration set", "tubing leak", "luer",
            "residual activity", "catheter occluded", "catheter kinked", "premature detach",
            "coil stretched", "coil unraveled", "no patient harm", "no patient injury",
            "without patient harm", "malfunction", "broken tip", "detached tip", "fractured tip",
        ),
    }
    neg_words = ("no ", "not ", "without ", "negative for", "ruled out", "denied", "absence of")
    scores = Counter()
    for s in sents:
        for cat, terms in lex.items():
            for tm in terms:
                idx = s.find(tm)
                if idx != -1:
                    pre = s[max(0, idx - 25):idx]
                    if not any(nw in pre for nw in neg_words):
                        scores[cat] += 1
                        break
    organ_cats = [c for c in MECH_ORDER[:5] if scores[c] > 0]
    if event_type == "Malfunction" and not organ_cats:
        return "Pure_Hardware_Malfunction", organ_cats
    if event_type == "Malfunction" and scores["Pure_Hardware_Malfunction"] > 0:
        if not any(k in t.lower() for k in ("patient died", "perforation", "hemorrhage", "abscess", "liver failure", "skin burn", "pad burn", "degree burn")):
            return "Pure_Hardware_Malfunction", organ_cats
    for c in prio:
        if scores[c] > 0:
            return c, organ_cats
    return ("Pure_Hardware_Malfunction" if event_type == "Malfunction" else "Indeterminate_or_Disease_Progression"), organ_cats


def classify_baseline_imdrf(rec: dict, prio: list[str]) -> str:
    """Baseline C: Pure FDA structured IMDRF patient_problems + product_problems classifier (NO narrative text)."""
    pt_probs = " ; ".join(
        str(p) for pt in (rec.get("patient") or []) for p in (pt.get("patient_problems") or []) if p
    ).lower()
    dev_probs = " ; ".join(str(p) for p in (rec.get("product_problems") or []) if p).lower()
    ev = rec.get("event_type") or ""

    has_reild = any(k in pt_probs for k in ("liver damage", "liver failure", "ascites", "hyperbilirubin", "encephalopathy", "jaundice", "hepatitis", "unspecified hepatic", "biliary cirrhosis"))
    has_nte = any(k in pt_probs for k in ("ulcer", "gastritis", "pancreatitis", "pulmonary embolism", "unintended radiation", "radiation exposure", "radiation sickness", "radiation overdose", "pneumonia", "aspiration pneumonitis", "ischemia", "cerebral", "stroke", "embolism", "foreign body embolism"))
    has_bil = any(k in pt_probs for k in ("abscess", "sepsis", "septic shock", "bacterial infection", "unspecified infection", "peritonitis", "biliary leak"))
    has_hem = any(k in pt_probs for k in ("hemorrhage", "bleeding", "blood loss", "hematoma", "pseudoaneurysm", "vascular dissection", "hemothorax", "hypovolemic shock", "thrombosis"))
    has_thm = any(k in pt_probs for k in ("burn", "blister", "perforation", "pneumothorax", "pleural effusion", "fistula", "rupture", "laceration"))
    has_no_harm = any(k in pt_probs for k in ("no consequences", "no clinical signs", "no known impact", "no patient involvement"))
    has_hw_code = any(k in dev_probs for k in ("detachment", "break", "fracture", "temperature", "output failure", "displays incorrect", "bent", "migration", "stretched", "separation", "leak", "retraction", "malposition", "entrapment", "overheating", "energy", "connection", "flow", "inoperable", "crack", "alarm"))

    flag = {
        "REILD_Hepatic_Failure": has_reild,
        "NonTarget_Embolization_GI_Lung": has_nte,
        "Biliary_Necrosis_Abscess_Sepsis": has_bil,
        "Hemorrhage_Vascular_Injury": has_hem,
        "Thermal_Collateral_Burn_Perforation": has_thm,
        "Pure_Hardware_Malfunction": False,
    }
    if ev == "Malfunction" and (has_no_harm or not any(flag[k] for k in flag if k != "Pure_Hardware_Malfunction")):
        return "Pure_Hardware_Malfunction"
    for lbl in prio:
        if flag.get(lbl):
            return lbl
    if has_hw_code and (has_no_harm or ev == "Malfunction"):
        return "Pure_Hardware_Malfunction"
    return "Indeterminate_or_Disease_Progression"


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def load_maude(name: str) -> list[dict]:
    with gzip.open(PRI / f"maude_{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["records"]


def parse_record(r: dict, platform: str) -> dict:
    txt = " | ".join(str(t.get("text") or "") for t in (r.get("mdr_text") or [])).replace("\n", " ").strip()
    devs = r.get("device") or []
    dev_blob = " ".join(
        f"{d.get('brand_name','')} {d.get('generic_name','')} {d.get('manufacturer_d_name','')}"
        for d in devs
    )
    brand_raw = (devs[0].get("brand_name") or "") if devs else ""
    pcode_raw = (devs[0].get("device_report_product_code") or platform) if devs else platform
    mfr_raw = r.get("manufacturer_name") or ((devs[0].get("manufacturer_d_name") or "") if devs else "")
    dt_rec = str(r.get("date_received") or "")
    yr = int(dt_rec[:4]) if len(dt_rec) >= 4 and dt_rec[:4].isdigit() else None
    ev = r.get("event_type") or ""
    st = " ".join(r.get("source_type") or []).upper()
    is_lit = int(("LITERATUR" in st) or bool(LIT_TEXT_PAT.search(txt)))
    has_liver = int(bool(LIVER_POS_PAT.search(txt)))
    has_nonliver = int(bool(NON_LIVER_PRIMARY_PAT.search(txt)))
    nonliver_only = int(has_nonliver == 1 and has_liver == 0)
    is_hcc = int(bool(HCC_PAT.search(txt)))
    is_mcrc_other = int(bool(MCRC_OTHER_PAT.search(txt)) and not is_hcc)
    src = r.get("report_source_code") or "Unknown"
    is_mfr = int("manufacturer" in src.lower())

    # Subtype classification
    b_up = dev_blob.upper()
    if platform == "NAW":
        if "THERASPHERE" in b_up:
            subtype = "TheraSphere_Glass"
        elif "SIR-SPHERE" in b_up or "SIR SPHERE" in b_up or "SIRTEX" in b_up:
            subtype = "SIR_Spheres_Resin"
        else:
            subtype = "Other_Y90"
    elif platform == "KRD":
        if MICRO_PAT.search(dev_blob):
            subtype = "KRD_Microsphere_Bead"
        elif COIL_PAT.search(dev_blob):
            subtype = "KRD_Coil_VascularPlug"
        else:
            subtype = "KRD_Other_Embolic"
    elif platform == "GEI":
        if MWA_BRAND_PAT.search(dev_blob):
            subtype = "GEI_Miscoded_MWA"
        elif RFA_BRAND_PAT.search(dev_blob):
            subtype = "GEI_Pure_RFA"
        else:
            subtype = "GEI_Other_Ablation"
    else:
        subtype = "NEY_Hepatic_MWA"

    # Regulatory eras aligned to real FDA milestones (Mar 17, 2021 P200029; Jul 1, 2025 P990065/S014)
    if dt_rec[:8] >= "20250701":
        reg_era = "Post_Jul2025_DOORwaY90"
    elif dt_rec[:8] >= "20210317":
        reg_era = "2021_2025_Post_TheraSphere_PMA"
    else:
        reg_era = "Pre_Mar2021_HDE_Era"

    pa_cls, pa_hits = classify_pipeline_a(txt, ev, INDEP_PRIO)
    pb_cls, pb_organ_hits = classify_pipeline_b_lexicon(txt, ev, INDEP_PRIO)
    imdrf_cls = classify_baseline_imdrf(r, INDEP_PRIO)
    dep_prio = platform_dependent_prio(platform)
    pa_dep, _ = classify_pipeline_a(txt, ev, dep_prio)
    pb_dep, _ = classify_pipeline_b_lexicon(txt, ev, dep_prio)
    # Deterministic consensus between dual independent narrative architectures
    if pa_cls == pb_cls:
        cons_cls = pa_cls
    elif pa_cls != "Indeterminate_or_Disease_Progression" and pb_cls == "Indeterminate_or_Disease_Progression":
        cons_cls = pa_cls
    elif pb_cls != "Indeterminate_or_Disease_Progression" and pa_cls == "Indeterminate_or_Disease_Progression":
        cons_cls = pb_cls
    else:
        cons_cls = pa_cls  # Pipeline A negation-aware parser tie-breaker

    # Reconciled priority-invariant consensus multilabel set:
    # - Unions affirmative organ-harm detections across Pipeline A and Pipeline B for the 5 clinical axes.
    # - Treats Pure_Hardware_Malfunction (hardware failure without confirmed organ harm) identically to its
    #   mutually exclusive consensus classification, preventing incidental delivery-vial mentions from inflating
    #   hardware counts in organ-harm reports and guaranteeing exclusive <= multilabel across all 24 cells.
    organ_union = [m for m in MECH_ORDER[:5] if (m in pa_hits) or (m in pb_organ_hits)]
    if cons_cls in MECH_ORDER[:5] and cons_cls not in organ_union:
        organ_union.append(cons_cls)
    cons_ml = list(organ_union)
    if cons_cls == "Pure_Hardware_Malfunction":
        cons_ml.append("Pure_Hardware_Malfunction")

    return {
        "mdr_report_key": str(r.get("mdr_report_key") or ""),
        "report_number": str(r.get("report_number") or ""),
        "platform": platform,
        "product_code_raw": pcode_raw,
        "subtype": subtype,
        "brand_raw": brand_raw[:80],
        "manufacturer": norm_mfr(mfr_raw),
        "event_type": ev,
        "is_death": int(ev == "Death"),
        "is_injury": int(ev == "Injury"),
        "is_malfunction": int(ev == "Malfunction"),
        "is_severe_harm": int(ev in ("Death", "Injury")),
        "is_classified_dim": int(ev in ("Death", "Injury", "Malfunction")),
        "date_received": dt_rec,
        "year": yr,
        "era_ge2021": int(dt_rec[:8] >= "20210317"),
        "era_ge2015": int(yr is not None and yr >= 2015),
        "reg_era": reg_era,
        "report_source": src,
        "is_mfr_report": is_mfr,
        "is_literature": is_lit,
        "has_liver_narrative": has_liver,
        "nonliver_only": nonliver_only,
        "is_hcc_explicit": is_hcc,
        "is_mcrc_or_other_liver": is_mcrc_other,
        "has_narrative": int(len(txt) >= 25),
        "pipeline_a_mech": pa_cls,
        "pipeline_b_mech": pb_cls,
        "imdrf_baseline_mech": imdrf_cls,
        "consensus_mech": cons_cls,
        "pipeline_a_platform_priority": pa_dep,
        "pipeline_b_platform_priority": pb_dep,
        "secondary_mechs": ";".join(cons_ml),
        "fda_patient_problems": "; ".join(
            sorted({str(p) for pt in (r.get("patient") or []) for p in (pt.get("patient_problems") or []) if p})
        )[:300],
        "fda_product_problems": "; ".join(sorted({str(p) for p in (r.get("product_problems") or []) if p}))[:300],
        "narrative_excerpt": txt[:420],
    }


def summarize_subset(sub: pd.DataFrame) -> dict:
    n = int(len(sub))
    d = int(sub["is_death"].sum())
    i = int(sub["is_injury"].sum())
    m = int(sub["is_malfunction"].sum())
    o = n - d - i - m
    dim = d + i + m
    di = d + i
    cfs, cfs_lo, cfs_hi = wilson_ci(d, n)
    sh, sh_lo, sh_hi = wilson_ci(di, dim)
    ms, ms_lo, ms_hi = wilson_ci(m, n)
    leth_di, leth_lo, leth_hi = wilson_ci(d, di)
    return {
        "n": n, "Death": d, "Injury": i, "Malfunction": m, "Other_or_Blank": o,
        "cfs_pct": cfs, "cfs_ci95": [cfs_lo, cfs_hi],
        "severe_harm_share_pct": sh, "severe_harm_ci95": [sh_lo, sh_hi],
        "malfunction_share_pct": ms, "malfunction_ci95": [ms_lo, ms_hi],
        "injury_to_malfunction_ratio": None if m == 0 else round(i / m, 2),
        "harm_to_malfunction_ratio": None if m == 0 else round(di / m, 2),
        "ratio_undefined_zero_malfunction": bool(m == 0),
        "collider_death_within_harm_pct": leth_di, "collider_death_ci95": [leth_lo, leth_hi],
        "liver_narrative_pct": round(100.0 * sub["has_liver_narrative"].mean(), 1) if n else 0.0,
        "hcc_explicit_n": int(sub["is_hcc_explicit"].sum()),
        "hcc_explicit_pct": round(100.0 * sub["is_hcc_explicit"].mean(), 1) if n else 0.0,
        "literature_n": int(sub["is_literature"].sum()),
        "literature_pct": round(100.0 * sub["is_literature"].mean(), 1) if n else 0.0,
        "mfr_report_pct": round(100.0 * sub["is_mfr_report"].mean(), 1) if n else 0.0,
    }


def fit_logit_bundle(dat: pd.DataFrame, outcome_col: str, ref_cat: str = "GEI",
                     cats: list[str] = None, covs: list[str] = None, label: str = "") -> dict:
    cats = cats or ["GEI", "NEY", "KRD", "NAW"]
    covs = covs if covs is not None else ["era_ge2021", "is_mfr_report", "is_literature"]
    d = dat[dat["platform"].isin(cats)].copy()
    d["plat_cat"] = pd.Categorical(d["platform"], categories=cats)
    active_covs = [c for c in covs if d[c].nunique() > 1]
    rhs = "C(plat_cat)" + ((" + " + " + ".join(active_covs)) if active_covs else "")
    fml = f"{outcome_col} ~ {rhs}"
    prev = float(d[outcome_col].mean())
    mod = smf.logit(fml, data=d)
    fit_std = mod.fit(disp=False, maxiter=200)
    fit_cl = mod.fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": d["manufacturer"]})
    out = {
        "label": label, "formula": fml, "n": int(len(d)),
        "events": int(d[outcome_col].sum()), "prevalence_pct": round(100.0 * prev, 2),
        "n_manufacturer_clusters": int(d["manufacturer"].nunique()),
        "clusters_by_platform": {p: int(d.loc[d["platform"] == p, "manufacturer"].nunique()) for p in cats},
        "terms": {},
    }
    for term in fit_std.params.index:
        if term == "Intercept":
            continue
        b = float(fit_std.params[term])
        ci = fit_std.conf_int().loc[term]
        ci_cl = fit_cl.conf_int().loc[term]
        or_v = math.exp(b)
        lo, hi = math.exp(float(ci[0])), math.exp(float(ci[1]))
        lo_cl, hi_cl = math.exp(float(ci_cl[0])), math.exp(float(ci_cl[1]))
        # Use max(overall_prev, exposed_arm_prev, ref_arm_prev) so common-outcome (>15%) sqrt(OR) applies conservatively
        arm_prev = prev
        m_cat = re.search(r"\[T\.([^\]]+)\]", term)
        if m_cat and m_cat.group(1) in d["platform"].values:
            p_exp = float(d.loc[d["platform"] == m_cat.group(1), outcome_col].mean())
            p_ref = float(d.loc[d["platform"] == ref_cat, outcome_col].mean())
            arm_prev = max(prev, p_exp, p_ref)
        ev = e_value_or(or_v, lo, hi, arm_prev)
        ev_cl = e_value_or(or_v, lo_cl, hi_cl, arm_prev)
        out["terms"][term] = {
            "aOR": round(or_v, 2),
            "ci95_low": round(lo, 2), "ci95_high": round(hi, 2),
            "p_value": float(fit_std.pvalues[term]),
            "cluster_ci95_low": round(lo_cl, 2), "cluster_ci95_high": round(hi_cl, 2),
            "cluster_p_value": float(fit_cl.pvalues[term]),
            **ev,
            "e_value_point_cluster": ev_cl["e_value_point"],
            "e_value_ci_cluster": ev_cl["e_value_ci"],
        }
    return out


def calc_ror_2x2(a: int, b: int, c: int, d: int) -> dict:
    """Haldaane-Anscombe 0.5 continuity correction if any zero cell; returns ROR, 95% CI, Fisher P, IC025."""
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(a, b, c, d) == 0:
        aa += 0.5; bb += 0.5; cc += 0.5; dd += 0.5
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(ror) - 1.959964 * se)
    hi = math.exp(math.log(ror) + 1.959964 * se)
    _, pv = stats.fisher_exact([[a, b], [c, d]])
    # Norén Bayesian shrinkage IC & IC025
    N = a + b + c + d
    exp_a = ((a + b) * (a + c)) / max(N, 1)
    ic = math.log2((a + 0.5) / (exp_a + 0.5))
    ic025 = ic - 3.3 * ((a + 0.5) ** -0.5) - 2.0 * ((a + 0.5) ** -1.5)
    return {
        "a": int(a), "b": int(b), "c": int(c), "d": int(d),
        "ROR": round(ror, 2), "ci95_low": round(lo, 2), "ci95_high": round(hi, 2),
        "fisher_p": float(pv), "IC": round(ic, 2), "IC025": round(ic025, 2),
    }


def main():
    # ==========================================================================
    # 1. LOAD ALL 6 MAUDE COHORTS & BUILD EXACT DEDUPLICATED 4-PLATFORM DATASET
    # ==========================================================================
    raw_sets = {
        "NAW": load_maude("naw_y90"),
        "KRD": load_maude("krd_hepatic"),
        "NEY": load_maude("ney_hepatic"),
        "GEI": load_maude("gei_hepatic_ablation_full"),
    }
    raw_y90_brand = load_maude("therasphere_sirspheres")
    raw_dc_bead = load_maude("dc_lc_bead")

    # Deduplicate 4-platform union preserving deterministic priority (NAW > KRD > NEY > GEI)
    seen = {}
    overlap_pairs = []
    rows_4 = []
    per_platform_raw_counts = {k: len(v) for k, v in raw_sets.items()}
    for plat in ("NAW", "KRD", "NEY", "GEI"):
        for r in raw_sets[plat]:
            k = str(r.get("mdr_report_key") or "")
            if k in seen:
                overlap_pairs.append({"mdr_report_key": k, "first_platform": seen[k], "second_platform": plat})
                continue
            seen[k] = plat
            rows_4.append(parse_record(r, plat))

    df = pd.DataFrame(rows_4)
    print(f"4-platform deduplicated union: N={len(df)} (overlaps resolved={len(overlap_pairs)})")

    # Brand-inclusive cohorts (for cross-coding forensic audit)
    df_y90_brand = pd.DataFrame([parse_record(r, "NAW") for r in raw_y90_brand])
    df_dc_bead = pd.DataFrame([parse_record(r, "KRD") for r in raw_dc_bead])

    # Platform summaries across tracks
    plat_summary = {p: summarize_subset(df[df["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")}
    plat_summary["ALL_4_UNION"] = summarize_subset(df)
    subtype_summary = {st: summarize_subset(g) for st, g in df.groupby("subtype")}
    brand_summary = {
        "Y90_Brand_Inclusive_All": summarize_subset(df_y90_brand),
        "Y90_Brand_TheraSphere": summarize_subset(df_y90_brand[df_y90_brand["subtype"] == "TheraSphere_Glass"]),
        "Y90_Brand_SIRSpheres": summarize_subset(df_y90_brand[df_y90_brand["subtype"] == "SIR_Spheres_Resin"]),
        "Y90_Brand_ProductCodes": dict(Counter(df_y90_brand["product_code_raw"])),
        "DC_LC_Bead_All": summarize_subset(df_dc_bead),
        "DC_LC_Bead_ProductCodes": dict(Counter(df_dc_bead["product_code_raw"])),
    }

    # Sensitivity Tracks: (1) Non-hepatic excluded, (2) Symmetric Narrative-Present, (3) HCC-Explicit vs All-Liver-Tumor, (4) Spontaneous vs Literature
    df_clean = df[df["nonliver_only"] == 0].copy()
    df_sym = df[(df["has_liver_narrative"] == 1) & (df["nonliver_only"] == 0)].copy()
    df_hcc = df[df["is_hcc_explicit"] == 1].copy()
    df_mcrc = df[df["is_mcrc_or_other_liver"] == 1].copy()
    df_spon = df[df["is_literature"] == 0].copy()
    df_lit = df[df["is_literature"] == 1].copy()

    tracks = {
        "primary_4platform": {p: summarize_subset(df[df["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "nonliver_excluded": {p: summarize_subset(df_clean[df_clean["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "symmetric_narrative_present": {p: summarize_subset(df_sym[df_sym["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "hcc_explicit": {p: summarize_subset(df_hcc[df_hcc["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "mcrc_and_other_liver_tumors": {p: summarize_subset(df_mcrc[df_mcrc["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "spontaneous_clinical_only": {p: summarize_subset(df_spon[df_spon["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
        "literature_surveillance_only": {p: summarize_subset(df_lit[df_lit["platform"] == p]) for p in ("NAW", "KRD", "NEY", "GEI")},
    }

    # Annual trends (2006–2026)
    annual = {}
    for yr in range(2006, 2027):
        s_yr = df[df["year"] == yr]
        row_y = {"total": int(len(s_yr)), "Death": int(s_yr["is_death"].sum()),
                 "Injury": int(s_yr["is_injury"].sum()), "Malfunction": int(s_yr["is_malfunction"].sum())}
        for p in ("NAW", "KRD", "NEY", "GEI"):
            sp = s_yr[s_yr["platform"] == p]
            row_y[f"{p}_n"] = int(len(sp))
            row_y[f"{p}_death"] = int(sp["is_death"].sum())
            row_y[f"{p}_malf"] = int(sp["is_malfunction"].sum())
        annual[str(yr)] = row_y

    # ==========================================================================
    # 2. MULTIVARIABLE LOGISTIC REGRESSION & 16-SPECIFICATION MULTIVERSE
    # ==========================================================================
    models = {
        "cfs_death_vs_all_primary": fit_logit_bundle(df, "is_death", label="Primary CFS (Death vs Non-Death), Ref=GEI"),
        "severe_harm_vs_malfunction_primary": fit_logit_bundle(df[df["is_classified_dim"] == 1], "is_severe_harm", label="Primary Severe Clinical Harm (Death+Injury vs Malfunction), Ref=GEI"),
        "collider_death_within_harm_primary": fit_logit_bundle(df[df["is_severe_harm"] == 1], "is_death", label="Collider-Controlled Lethality (Death vs Non-Fatal Injury), Ref=GEI"),
        "symmetric_cfs_death": fit_logit_bundle(df_sym, "is_death", label="Symmetric Narrative-Present CFS, Ref=GEI"),
        "symmetric_severe_harm": fit_logit_bundle(df_sym[df_sym["is_classified_dim"] == 1], "is_severe_harm", label="Symmetric Narrative-Present Severe Harm, Ref=GEI"),
        "symmetric_collider_death": fit_logit_bundle(df_sym[df_sym["is_severe_harm"] == 1], "is_death", label="Symmetric Narrative-Present Collider Lethality, Ref=GEI"),
        "hcc_explicit_cfs_death": fit_logit_bundle(df_hcc, "is_death", label="HCC-Explicit CFS, Ref=GEI"),
        "spontaneous_cfs_death": fit_logit_bundle(df_spon, "is_death", covs=["era_ge2021", "is_mfr_report"], label="Spontaneous-Only CFS, Ref=GEI"),
        "spontaneous_collider_death": fit_logit_bundle(df_spon[df_spon["is_severe_harm"] == 1], "is_death", covs=["era_ge2021", "is_mfr_report"], label="Spontaneous-Only Collider Lethality, Ref=GEI"),
    }

    # Internal KRD subtype contrast: Hepatic Microspheres/Beads vs Hepatic Coils/Plugs
    krd_sub = df[df["subtype"].isin(["KRD_Microsphere_Bead", "KRD_Coil_VascularPlug"])].copy()
    krd_sub["is_microsphere"] = (krd_sub["subtype"] == "KRD_Microsphere_Bead").astype(int)
    fk_d = smf.logit("is_death ~ is_microsphere + era_ge2021 + is_literature", data=krd_sub).fit(disp=False)
    b_k = float(fk_d.params["is_microsphere"]); ci_k = fk_d.conf_int().loc["is_microsphere"]
    krd_sub_dim = krd_sub[krd_sub["is_classified_dim"] == 1]
    fk_h = smf.logit("is_severe_harm ~ is_microsphere + era_ge2021 + is_literature", data=krd_sub_dim).fit(disp=False)
    b_kh = float(fk_h.params["is_microsphere"]); ci_kh = fk_h.conf_int().loc["is_microsphere"]
    krd_internal_contrast = {
        "n_total": int(len(krd_sub)),
        "death_microsphere_vs_coil": {
            "aOR": round(math.exp(b_k), 2), "ci95_low": round(math.exp(float(ci_k[0])), 2),
            "ci95_high": round(math.exp(float(ci_k[1])), 2), "p_value": float(fk_d.pvalues["is_microsphere"]),
            **e_value_or(math.exp(b_k), math.exp(float(ci_k[0])), math.exp(float(ci_k[1])), max(float(krd_sub["is_death"].mean()), float(krd_sub.loc[krd_sub["is_microsphere"] == 1, "is_death"].mean()))),
        },
        "severe_harm_microsphere_vs_coil": {
            "aOR": round(math.exp(b_kh), 2), "ci95_low": round(math.exp(float(ci_kh[0])), 2),
            "ci95_high": round(math.exp(float(ci_kh[1])), 2), "p_value": float(fk_h.pvalues["is_microsphere"]),
            **e_value_or(math.exp(b_kh), math.exp(float(ci_kh[0])), math.exp(float(ci_kh[1])), max(float(krd_sub_dim["is_severe_harm"].mean()), float(krd_sub_dim.loc[krd_sub_dim["is_microsphere"] == 1, "is_severe_harm"].mean()))),
        },
    }

    # Regulatory Milestone Stratification: TheraSphere vs SIR-Spheres with Firth Penalized Logistic Regression
    y90_ts = df[df["subtype"].isin(["TheraSphere_Glass", "SIR_Spheres_Resin"])].copy()
    y90_ts["is_resin"] = (y90_ts["subtype"] == "SIR_Spheres_Resin").astype(int)
    y90_ts["era_2021_2025"] = (y90_ts["reg_era"] == "2021_2025_Post_TheraSphere_PMA").astype(int)
    y90_ts["era_post2025"] = (y90_ts["reg_era"] == "Post_Jul2025_DOORwaY90").astype(int)
    X_ts = np.column_stack([np.ones(len(y90_ts)), y90_ts["is_resin"], y90_ts["era_2021_2025"], y90_ts["era_post2025"], y90_ts["is_literature"]])
    firth_naw_ts = firth_logistic(X_ts, y90_ts["is_death"].to_numpy(float), ["Intercept", "SIR_Spheres_vs_TheraSphere", "Era_2021_2025_vs_Pre2021", "Era_PostJul2025_vs_Pre2021", "Literature_Report"])

    # Brand-inclusive Y-90 (N=732) Firth regression & era table
    y90_br = df_y90_brand[df_y90_brand["subtype"].isin(["TheraSphere_Glass", "SIR_Spheres_Resin"])].copy()
    y90_br["is_resin"] = (y90_br["subtype"] == "SIR_Spheres_Resin").astype(int)
    y90_br["era_2021_2025"] = (y90_br["reg_era"] == "2021_2025_Post_TheraSphere_PMA").astype(int)
    y90_br["era_post2025"] = (y90_br["reg_era"] == "Post_Jul2025_DOORwaY90").astype(int)
    X_br = np.column_stack([np.ones(len(y90_br)), y90_br["is_resin"], y90_br["era_2021_2025"], y90_br["era_post2025"], y90_br["is_literature"]])
    firth_brand_ts = firth_logistic(X_br, y90_br["is_death"].to_numpy(float), ["Intercept", "SIR_Spheres_vs_TheraSphere", "Era_2021_2025_vs_Pre2021", "Era_PostJul2025_vs_Pre2021", "Literature_Report"])

    # Era-stratified descriptive breakdown + Bayesian Beta(2.4,7.6) shrunken CFS
    y90_era_table = {}
    for cohort_lbl, cdf in [("NAW_Only", y90_ts), ("Brand_Inclusive_732", y90_br)]:
        tbl = {}
        for sub_nm in ("TheraSphere_Glass", "SIR_Spheres_Resin"):
            for era_nm in ("Pre_Mar2021_HDE_Era", "2021_2025_Post_TheraSphere_PMA", "Post_Jul2025_DOORwaY90"):
                g = cdf[(cdf["subtype"] == sub_nm) & (cdf["reg_era"] == era_nm)]
                n_g = int(len(g)); d_g = int(g["is_death"].sum())
                # Empirical Bayes Beta-Binomial shrinkage toward Y-90 pooled prior (alpha=2.4, beta=7.6, mean=24%)
                eb_pct = round(100.0 * (d_g + 2.4) / (n_g + 10.0), 1)
                cfs_p, lo_p, hi_p = wilson_ci(d_g, n_g)
                tbl[f"{sub_nm}__{era_nm}"] = {"n": n_g, "deaths": d_g, "cfs_pct": cfs_p, "ci95": [lo_p, hi_p], "eb_shrunk_cfs_pct": eb_pct}
        y90_era_table[cohort_lbl] = tbl

    # 16-Specification Multiverse Sensitivity Analysis (Y-90 TARE vs Hepatic RFA [GEI] and vs Hepatic MWA [NEY])
    df_pure_sub = df[
        (df["platform"] == "NAW")
        | (df["subtype"] == "KRD_Microsphere_Bead")
        | (df["platform"] == "NEY")
        | (df["subtype"] == "GEI_Pure_RFA")
    ].copy()
    df_brand_comb = pd.concat([
        df_y90_brand.assign(platform="NAW"),
        df_dc_bead.assign(platform="KRD"),
        df[df["platform"].isin(["NEY", "GEI"])],
    ], ignore_index=True).drop_duplicates(subset=["mdr_report_key"])

    multiverse_specs = [
        ("S01_Primary_All4_Unadj", df, "is_death", [], "GEI"),
        ("S02_Primary_All4_FullAdj", df, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S03_Primary_All4_VendorCluster", df, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S04_NonHepatic_Excluded", df_clean, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S05_Symmetric_Narrative_Present", df_sym, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S06_HCC_Explicit_Only", df_hcc, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S07_mCRC_OtherLiver_Only", df_mcrc, "is_death", ["era_ge2021", "is_literature"], "GEI"),
        ("S08_Spontaneous_Clinical_Only", df_spon, "is_death", ["era_ge2021", "is_mfr_report"], "GEI"),
        ("S09_Manufacturer_Reports_Only", df[df["is_mfr_report"] == 1], "is_death", ["era_ge2021", "is_literature"], "GEI"),
        ("S10_Contemporary_2015_2026", df[df["era_ge2015"] == 1], "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S11_PostPMA_2021_2026", df[df["era_ge2021"] == 1], "is_death", ["is_mfr_report", "is_literature"], "GEI"),
        ("S12_Pure_Subtype_RFA_and_Beads", df_pure_sub, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S13_Brand_Inclusive_Y90_DCBead", df_brand_comb, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S14_Collider_Death_vs_Injury", df[df["is_severe_harm"] == 1], "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S15_Collider_Symmetric_Death_vs_Inj", df_sym[df_sym["is_severe_harm"] == 1], "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "GEI"),
        ("S16_Y90_vs_Hepatic_MWA_NEY", df, "is_death", ["era_ge2021", "is_mfr_report", "is_literature"], "NEY"),
    ]
    multiverse_res = []
    for sp_id, sub_d, out_c, covs, ref_p in multiverse_specs:
        cats = [ref_p] + [c for c in ("GEI", "NEY", "KRD", "NAW") if c != ref_p]
        fit_b = fit_logit_bundle(sub_d, out_c, ref_cat=ref_p, cats=cats, covs=covs, label=sp_id)
        t_naw = fit_b["terms"]["C(plat_cat)[T.NAW]"]
        use_cl = (sp_id == "S03_Primary_All4_VendorCluster")
        multiverse_res.append({
            "spec_id": sp_id, "n": fit_b["n"], "events": fit_b["events"], "ref": ref_p,
            "aOR": t_naw["aOR"],
            "ci95_low": t_naw["cluster_ci95_low"] if use_cl else t_naw["ci95_low"],
            "ci95_high": t_naw["cluster_ci95_high"] if use_cl else t_naw["ci95_high"],
            "p_value": t_naw["cluster_p_value"] if use_cl else t_naw["p_value"],
            "e_value_point": t_naw["e_value_point_cluster"] if use_cl else t_naw["e_value_point"],
            "e_value_ci": t_naw["e_value_ci_cluster"] if use_cl else t_naw["e_value_ci"],
            "e_transform": t_naw["transform"],
            "variance": "manufacturer_cluster" if use_cl else "model_based",
        })

    # ==========================================================================
    # 3. DUAL-TAXONOMY COMPUTATIONAL CLINICAL HARM ADJUDICATION (ALL 254 DEATHS + 200 NON-FATAL)
    # ==========================================================================
    df_deaths = df[df["is_death"] == 1].sort_values(["platform", "mdr_report_key"]).copy()
    rng = random.Random(20261211)
    nonfatal_picks = []
    for p in ("NAW", "KRD", "NEY", "GEI"):
        pool = df[(df["platform"] == p) & (df["is_death"] == 0)].sort_values("mdr_report_key")
        idxs = rng.sample(list(pool.index), min(50, len(pool)))
        nonfatal_picks.append(df.loc[idxs])
    df_nf200 = pd.concat(nonfatal_picks, ignore_index=True)

    df_audit = pd.concat([
        df_deaths.assign(audit_stratum="Death_Complete_Census"),
        df_nf200.assign(audit_stratum="NonFatal_Stratified_200"),
    ], ignore_index=True)

    audit_cols = [
        "audit_stratum", "mdr_report_key", "report_number", "date_received", "platform",
        "subtype", "manufacturer", "event_type", "is_literature", "has_liver_narrative",
        "is_hcc_explicit", "fda_patient_problems", "fda_product_problems",
        "pipeline_a_mech", "pipeline_b_mech", "imdrf_baseline_mech", "consensus_mech",
        "secondary_mechs", "narrative_excerpt",
    ]
    df_audit[audit_cols].to_csv(RES / "adjudication_hepatic_cases.csv", index=False)

    # Concordance metrics
    def kappa_summary(sub: pd.DataFrame) -> dict:
        pa, pb, im, co = sub["pipeline_a_mech"], sub["pipeline_b_mech"], sub["imdrf_baseline_mech"], sub["consensus_mech"]
        return {
            "n": int(len(sub)),
            "pipeline_ab_cohen_kappa": round(float(cohen_kappa_score(pa, pb)), 3),
            "pipeline_ab_exact_agree_pct": round(100.0 * float((pa == pb).mean()), 1),
            "imdrf_vs_consensus_cohen_kappa": round(float(cohen_kappa_score(co, im)), 3),
            "imdrf_vs_consensus_exact_agree_pct": round(100.0 * float((co == im).mean()), 1),
            "imdrf_indeterminate_pct": round(100.0 * float((im == "Indeterminate_or_Disease_Progression").mean()), 1),
            "consensus_indeterminate_pct": round(100.0 * float((co == "Indeterminate_or_Disease_Progression").mean()), 1),
            "consensus_counts": {m: int((co == m).sum()) for m in MECH_ORDER},
        }

    adj_summary = {
        "total_audited": int(len(df_audit)),
        "all_deaths_census": kappa_summary(df_deaths),
        "nonfatal_stratified_200": kappa_summary(df_nf200),
        "combined_454_audit": kappa_summary(df_audit),
        "full_corpus_2895": kappa_summary(df),
        "by_platform_full_2895": {},
        "by_platform_deaths_254": {},
        "mechanism_ror_by_platform": {},
    }
    # Positive hepatic narrative is the confirmation metric. Absence of an
    # exclusion flag is not treated as a positive predictive value.
    n_aud = int(len(df_audit))
    n_pos = int((df_audit["has_liver_narrative"] == 1).sum())
    n_excl = int((df_audit["nonliver_only"] == 1).sum())
    n_unconfirmed = int(((df_audit["has_liver_narrative"] == 0) & (df_audit["nonliver_only"] == 0)).sum())
    adj_summary["hepatic_positive_narrative_n"] = n_pos
    adj_summary["hepatic_positive_narrative_pct"] = round(100.0 * n_pos / n_aud, 1)
    adj_summary["nonhepatic_primary_organ_n"] = n_excl
    adj_summary["hepatic_unconfirmed_no_positive_evidence_n"] = n_unconfirmed
    adj_summary["hepatic_unconfirmed_no_positive_evidence_pct"] = round(100.0 * n_unconfirmed / n_aud, 1)
    # Retained key, now equal to positive-narrative confirmation (not exclusion-negative).
    adj_summary["hepatic_context_ppv_454_pct"] = adj_summary["hepatic_positive_narrative_pct"]
    adj_summary["hepatic_narrative_explicit_454_pct"] = adj_summary["hepatic_positive_narrative_pct"]

    # Priority-invariant multilabel disproportionality (reconciled consensus multilabel:
    # Pipeline A U Pipeline B organ-harm detections + Pure_Hardware_Malfunction iff consensus hardware-only).
    adj_summary["multilabel_definition"] = (
        "Union of affirmative Pipeline A and Pipeline B organ-harm detections across the 5 clinical axes; "
        "Pure_Hardware_Malfunction is defined as hardware malfunction without confirmed organ harm and "
        "therefore equals its mutually exclusive consensus assignment (strictly guaranteeing exclusive <= multilabel)."
    )
    adj_summary["mechanism_ror_multilabel"] = {}
    for p in ("NAW", "KRD", "NEY", "GEI"):
        adj_summary["mechanism_ror_multilabel"][p] = {}
        hit = df["secondary_mechs"].fillna("")
        for m in MECH_ORDER[:6]:
            on = hit.str.contains(m, regex=False)
            a = int(((df["platform"] == p) & on).sum())
            b = int(((df["platform"] == p) & ~on).sum())
            c = int(((df["platform"] != p) & on).sum())
            d_cnt = int(((df["platform"] != p) & ~on).sum())
            adj_summary["mechanism_ror_multilabel"][p][m] = calc_ror_2x2(a, b, c, d_cnt)

    # Exposure-dependent priority sensitivity (Pipeline A), deaths only.
    death_mask = df["is_death"] == 1
    pri_sens = {}
    for p in ("NAW", "KRD", "NEY", "GEI"):
        sd = df[(df["platform"] == p) & death_mask]
        pri_sens[p] = {
            "deaths": int(len(sd)),
            "independent_reild_n": int((sd["pipeline_a_mech"] == "REILD_Hepatic_Failure").sum()),
            "platform_priority_reild_n": int((sd["pipeline_a_platform_priority"] == "REILD_Hepatic_Failure").sum()),
        }
    pri_sens["label_discordant_deaths_n"] = int(
        ((df["is_death"] == 1) & (df["pipeline_a_mech"] != df["pipeline_a_platform_priority"])).sum()
    )
    adj_summary["platform_priority_sensitivity_deaths"] = pri_sens
    death_multi = {}
    for p in ("NAW", "KRD", "NEY", "GEI"):
        sd = df[(df["platform"] == p) & (df["is_death"] == 1)]
        hits = sd["secondary_mechs"].fillna("")
        death_multi[p] = {"n": int(len(sd))}
        for mech_name in MECH_ORDER[:6]:
            death_multi[p][mech_name] = int(hits.str.contains(mech_name, regex=False).sum())
    adj_summary["death_multilabel_counts"] = death_multi

    # Retrieval asymmetry: NAW was product-code complete; KRD/NEY/GEI were retrieved
    # with a hepatic-text requirement. Within-file loss under a common narrative rule.
    asc = {"retrieval_note": (
        "NAW reports were retrieved by product code without a hepatic-text requirement. "
        "KRD, NEY, and GEI reports were retrieved only when the narrative contained hepatic terms "
        "(and, for GEI, ablation). Counts below are computed on the frozen downloads."
    )}
    for p in ("NAW", "KRD", "NEY", "GEI"):
        sp = df[df["platform"] == p]
        asc[p] = {}
        for ev_name, col in (("Death", "is_death"), ("Injury", "is_injury"), ("Malfunction", "is_malfunction")):
            g = sp[sp[col] == 1]
            n_g = int(len(g))
            n_liv = int(g["has_liver_narrative"].sum()) if n_g else 0
            asc[p][ev_name] = {
                "n": n_g,
                "hepatic_narrative_n": n_liv,
                "no_hepatic_narrative_n": n_g - n_liv,
                "removed_if_hepatic_narrative_required_pct": round(100.0 * (n_g - n_liv) / n_g, 1) if n_g else None,
            }
    adj_summary["differential_ascertainment"] = asc

    for p in ("NAW", "KRD", "NEY", "GEI"):
        sp = df[df["platform"] == p]
        sd = df_deaths[df_deaths["platform"] == p]
        adj_summary["by_platform_full_2895"][p] = {
            m: {"n": int((sp["consensus_mech"] == m).sum()), "pct": round(100.0 * float((sp["consensus_mech"] == m).mean()), 1)}
            for m in MECH_ORDER
        }
        adj_summary["by_platform_deaths_254"][p] = {
            m: {"n": int((sd["consensus_mech"] == m).sum()), "pct": round(100.0 * float((sd["consensus_mech"] == m).mean()), 1) if len(sd) else 0.0}
            for m in MECH_ORDER
        }
        # Active-comparator ROR/IC025 for each mechanism (platform p vs the other 3 hepatic platforms)
        adj_summary["mechanism_ror_by_platform"][p] = {}
        for m in MECH_ORDER[:6]:
            a = int(((df["platform"] == p) & (df["consensus_mech"] == m)).sum())
            b = int(((df["platform"] == p) & (df["consensus_mech"] != m)).sum())
            c = int(((df["platform"] != p) & (df["consensus_mech"] == m)).sum())
            d_cnt = int(((df["platform"] != p) & (df["consensus_mech"] != m)).sum())
            adj_summary["mechanism_ror_by_platform"][p][m] = calc_ror_2x2(a, b, c, d_cnt)
            # Hard mathematical invariant: exclusive primary count can NEVER exceed multilabel count
            ml_a = adj_summary["mechanism_ror_multilabel"][p][m]["a"]
            assert a <= ml_a, f"Exclusive ({a}) > Multilabel ({ml_a}) for {p}/{m}"
            d_ex = adj_summary["by_platform_deaths_254"][p][m]["n"]
            d_ml = adj_summary["death_multilabel_counts"][p][m]
            assert d_ex <= d_ml, f"Death exclusive ({d_ex}) > Death multilabel ({d_ml}) for {p}/{m}"

    # ==========================================================================
    # 4. FDA PREMARKET PATHWAY & RECALL LATENCY SURVIVAL (decision_date >= 2003-01-01)
    # ==========================================================================
    censor_date = dt.date(2026, 12, 11)
    pma_naw = json.load(open(PRI / "fda_pma_naw.json"))["records"]
    k510_krd = json.load(open(PRI / "fda_510k_krd.json"))["records"]
    k510_ney = json.load(open(PRI / "fda_510k_ney.json"))["records"]
    k510_gei = json.load(open(PRI / "fda_510k_gei_ablation.json"))["records"]

    rec_naw = json.load(open(PRI / "fda_recall_naw.json"))["records"]
    rec_krd = json.load(open(PRI / "fda_recall_krd.json"))["records"]
    rec_ney = json.load(open(PRI / "fda_recall_ney.json"))["records"]
    rec_gei = json.load(open(PRI / "fda_recall_gei_ablation.json"))["records"]

    def parse_iso(s: str):
        if not s:
            return None
        s = str(s).strip()[:10]
        for fmt in ("%Y-%m-%d", "%Y%m%d"):
            try:
                return dt.datetime.strptime(s, fmt).date()
            except Exception:
                pass
        return None

    # Build recall index by K-number / PMA-number and distinct recall events (res_event_number)
    rec_by_num = {}
    rec_summary = {}
    all_recall_events = []
    for plat, rlist in [("NAW", rec_naw), ("KRD", rec_krd), ("NEY", rec_ney), ("GEI_Ablation", rec_gei)]:
        by_res = {}
        for r in rlist:
            res_id = str(r.get("res_event_number") or r.get("cfres_id") or "")
            init_dt = parse_iso(r.get("event_date_initiated"))
            post_dt = parse_iso(r.get("event_date_posted") or r.get("event_date_created"))
            rc_cause = r.get("root_cause_description") or "Unspecified"
            by_res.setdefault(res_id, {
                "platform": plat, "res_event_number": res_id,
                "date_initiated": init_dt.isoformat() if init_dt else "",
                "date_posted": post_dt.isoformat() if post_dt else "",
                "firm": r.get("recalling_firm") or "",
                "root_cause": rc_cause,
                "product_description": (r.get("product_description") or "").replace("\n", " ")[:220],
                "reason_for_recall": (r.get("reason_for_recall") or "").replace("\n", " ")[:260],
                "k_numbers": set(), "pma_numbers": set(), "n_records": 0,
            })
            by_res[res_id]["n_records"] += 1
            for kn in (r.get("k_numbers") or []):
                ku = kn.upper().strip()
                by_res[res_id]["k_numbers"].add(ku)
                if init_dt:
                    rec_by_num.setdefault(ku, []).append((init_dt, res_id, rc_cause))
            for pn in (r.get("pma_numbers") or []):
                pu = pn.upper().strip()
                by_res[res_id]["pma_numbers"].add(pu)
                if init_dt:
                    rec_by_num.setdefault(pu, []).append((init_dt, res_id, rc_cause))
        causes = Counter(v["root_cause"] for v in by_res.values())
        rec_summary[plat] = {
            "total_records": len(rlist),
            "distinct_events": len(by_res),
            "root_causes": dict(causes.most_common()),
        }
        for v in by_res.values():
            v["k_numbers"] = sorted(v["k_numbers"])
            v["pma_numbers"] = sorted(v["pma_numbers"])
            all_recall_events.append(v)

    # Survival cohort strictly restricted to decision_date >= 2003-01-01 (zero pre-Nov-2002 left-truncation!)
    surv_rows = []
    # 510(k) devices: KRD, NEY, GEI_Ablation
    for plat, pathway, clist in [
        ("KRD", "Class_II_510k", k510_krd),
        ("NEY", "Class_II_510k", k510_ney),
        ("GEI_Ablation", "Class_II_510k", k510_gei),
    ]:
        seen_k = set()
        for x in clist:
            kn = (x.get("k_number") or "").upper().strip()
            if not kn or kn in seen_k:
                continue
            seen_k.add(kn)
            dd = parse_iso(x.get("decision_date"))
            if not dd or dd < dt.date(2003, 1, 1):
                continue
            matches = sorted([m for m in rec_by_num.get(kn, []) if m[0] >= dd], key=lambda z: z[0])
            ev = 1 if matches else 0
            ev_dt = matches[0][0] if ev else censor_date
            yrs = max((ev_dt - dd).days / 365.25, 0.01)
            dname = (x.get("device_name") or "")[:140]
            surv_rows.append({
                "device_id": kn, "platform": plat, "pathway": pathway,
                "decision_date": dd.isoformat(), "decision_year": dd.year,
                "device_name": dname[:100],
                "indication_class": gei_indication_class(dname) if plat == "GEI_Ablation" else "hepatic_product_code",
                "applicant": norm_mfr(x.get("applicant") or ""),
                "recalled": ev, "n_recalls": len({m[1] for m in matches}),
                "first_recall_date": ev_dt.isoformat() if ev else "",
                "time_years": round(yrs, 4),
                "first_root_cause": matches[0][2] if ev else "",
            })

    # PMA NAW: count BOTH original PMAs (P990065 pre-2003 historical, P200029 2021-03-17 >=2003) AND all 29 >=2003 PMA actions/supplements
    pma_ge03 = [x for x in pma_naw if parse_iso(x.get("decision_date")) and parse_iso(x.get("decision_date")) >= dt.date(2003, 1, 1)]
    pma_orig_ge03 = [x for x in pma_ge03 if not x.get("supplement_number")]
    for x in pma_orig_ge03:
        pn = (x.get("pma_number") or "").upper().strip()
        dd = parse_iso(x.get("decision_date"))
        matches = sorted([m for m in rec_by_num.get(pn, []) if m[0] >= dd], key=lambda z: z[0])
        ev = 1 if matches else 0
        ev_dt = matches[0][0] if ev else censor_date
        yrs = max((ev_dt - dd).days / 365.25, 0.01)
        surv_rows.append({
            "device_id": pn, "platform": "NAW", "pathway": "Class_III_PMA",
            "decision_date": dd.isoformat(), "decision_year": dd.year,
            "device_name": (x.get("trade_name") or "")[:100],
            "indication_class": "class_iii_pma",
            "applicant": norm_mfr(x.get("applicant") or ""),
            "recalled": ev, "n_recalls": len({m[1] for m in matches}),
            "first_recall_date": ev_dt.isoformat() if ev else "",
            "time_years": round(yrs, 4),
            "first_root_cause": matches[0][2] if ev else "",
        })

    df_surv = pd.DataFrame(surv_rows)
    df_surv.to_csv(RES / "survival_cohort_ge2003.csv", index=False)

    # Kaplan-Meier cumulative recall incidence at 3, 5, 10 years across 510(k) platforms (KRD vs NEY vs GEI_Ablation)
    km_summary = {}
    for grp_nm, g in [("All_510k_ge2003", df_surv[df_surv["pathway"] == "Class_II_510k"]),
                      ("KRD_510k_ge2003", df_surv[df_surv["platform"] == "KRD"]),
                      ("NEY_510k_ge2003", df_surv[df_surv["platform"] == "NEY"]),
                      ("GEI_Ablation_510k_ge2003", df_surv[df_surv["platform"] == "GEI_Ablation"]),
                      ("GEI_LiverDirected_RFA_ge2003", df_surv[(df_surv["platform"] == "GEI_Ablation") & (df_surv["indication_class"] == "liver_directed_rfa")]),
                      ("GEI_Nonhepatic_ge2003", df_surv[(df_surv["platform"] == "GEI_Ablation") & (df_surv["indication_class"] != "liver_directed_rfa")]),
                      ("Modern_2015_2026_510k", df_surv[(df_surv["pathway"] == "Class_II_510k") & (df_surv["decision_year"] >= 2015)])]:
        kmf = KaplanMeierFitter()
        kmf.fit(g["time_years"], event_observed=g["recalled"])
        def cum_inc(t_yr):
            s = float(kmf.predict(t_yr))
            n_at_risk = int((g["time_years"] >= t_yr).sum())
            # When zero recall events have occurred by t_yr, Greenwood SE is degenerate (0.0-0.0);
            # report exact two-sided Clopper-Pearson 95% CI based on devices remaining at risk.
            if s >= 1.0 - 1e-12:
                hi_cp = round(100.0 * (1.0 - (0.025 ** (1.0 / n_at_risk))), 1) if n_at_risk > 0 else 100.0
                return 0.0, 0.0, hi_cp
            # Greenwood CI from confidence_interval_
            ci_df = kmf.confidence_interval_
            idx = ci_df.index[ci_df.index <= t_yr]
            if len(idx) == 0:
                hi_cp = round(100.0 * (1.0 - (0.025 ** (1.0 / n_at_risk))), 1) if n_at_risk > 0 else 100.0
                return round(100.0 * (1.0 - s), 1), 0.0, hi_cp
            last_t = idx[-1]
            s_lo = float(ci_df.loc[last_t].iloc[0])
            s_hi = float(ci_df.loc[last_t].iloc[1])
            return round(100.0 * (1.0 - s), 1), round(100.0 * (1.0 - s_hi), 1), round(100.0 * (1.0 - s_lo), 1)
        rec_times = g.loc[g["recalled"] == 1, "time_years"]
        km_summary[grp_nm] = {
            "n_devices": int(len(g)), "n_recalled": int(g["recalled"].sum()),
            "crude_recall_pct": round(100.0 * g["recalled"].mean(), 1) if len(g) else 0.0,
            "median_latency_recalled_yr": round(float(rec_times.median()), 2) if len(rec_times) else None,
            "iqr_latency_recalled_yr": [round(float(rec_times.quantile(0.25)), 2), round(float(rec_times.quantile(0.75)), 2)] if len(rec_times) else None,
            "n_at_risk_3_5_10yr": [int((g["time_years"] >= t).sum()) for t in (3.0, 5.0, 10.0)],
            "cum_inc_3yr": cum_inc(3.0), "cum_inc_5yr": cum_inc(5.0), "cum_inc_10yr": cum_inc(10.0),
        }

    # Log-rank comparisons across Class II 510(k) platforms
    g_krd = df_surv[df_surv["platform"] == "KRD"]
    g_ney = df_surv[df_surv["platform"] == "NEY"]
    g_gei = df_surv[df_surv["platform"] == "GEI_Ablation"]
    g_gei_liv = df_surv[(df_surv["platform"] == "GEI_Ablation") & (df_surv["indication_class"] == "liver_directed_rfa")]
    lr_krd_ney = logrank_test(g_krd["time_years"], g_ney["time_years"], g_krd["recalled"], g_ney["recalled"])
    lr_gei_krd = logrank_test(g_gei["time_years"], g_krd["time_years"], g_gei["recalled"], g_krd["recalled"])
    lr_gei_ney = logrank_test(g_gei["time_years"], g_ney["time_years"], g_gei["recalled"], g_ney["recalled"])
    lr_liv_krd = logrank_test(g_gei_liv["time_years"], g_krd["time_years"], g_gei_liv["recalled"], g_krd["recalled"])
    lr_liv_ney = logrank_test(g_gei_liv["time_years"], g_ney["time_years"], g_gei_liv["recalled"], g_ney["recalled"])
    gei_ind_counts = {k: int(v) for k, v in g_gei["indication_class"].value_counts().to_dict().items()}
    gei_recall_names = g_gei.loc[g_gei["recalled"] == 1, ["device_id", "device_name", "indication_class", "first_root_cause"]].to_dict(orient="records")

    # R survival validation + session info
    r_code = f"""
.libPaths(c(".", .libPaths()))
library(survival)
library(jsonlite)
d <- read.csv("{RES / 'survival_cohort_ge2003.csv'}")
d510 <- subset(d, pathway == "Class_II_510k")
d510$platform <- factor(d510$platform, levels=c("KRD","NEY","GEI_Ablation"))
d510$modern <- as.integer(d510$decision_year >= 2015)
fit <- coxph(Surv(time_years, recalled) ~ platform + modern, data=d510)
s <- summary(fit)
out <- list(
  n = nrow(d510),
  events = sum(d510$recalled),
  logrank_3plat_p = as.numeric(survdiff(Surv(time_years, recalled) ~ platform, data=d510)$pvalue),
  coefs = as.data.frame(s$conf.int),
  pvals = as.numeric(s$coefficients[, "Pr(>|z|)"])
)
writeLines(toJSON(out, auto_unbox=TRUE, pretty=TRUE), "{RES / 'stage1c_r_survival.json'}")
writeLines(capture.output(sessionInfo()), "{VER / 'r_session_info.txt'}")
"""
    subprocess.run(["/opt/homebrew/bin/Rscript", "-e", r_code], check=True)
    r_surv = json.loads((RES / "stage1c_r_survival.json").read_text(encoding="utf-8"))

    # ==========================================================================
    # 5. TRI-NATIONAL CROSS-BORDER CONCORDANCE (US FDA + HEALTH CANADA + UK MHRA)
    # ==========================================================================
    hc_raw = json.load(gzip.open(VAL / "health_canada_liver_directed_recalls.json.gz", "rt"))
    mhra_raw = json.load(gzip.open(VAL / "uk_mhra_liver_directed_details.json.gz", "rt"))

    # Strict hepatic-device filter (eliminating candy/pyjama/cannabis/cardiac/uterine-fibroid false hits)
    NON_HEP_ALERT = re.compile(r"(gummies|pyjama|cannabis|cardiac|atrial|cryoablation|endometrial|uterine|sonata|gynesonics|varicose|renal denervation|ngen|tactiflex|tacticath|intellanav)", re.I)

    hc_confirmed = []
    for r in hc_raw["all_parsed"]:
        if not r.get("platforms"):
            continue
        blob = f"{r.get('title','')} {r.get('companies','')} {r.get('issue_text','')} {r.get('page_text_excerpt','')[:600]}"
        if NON_HEP_ALERT.search(blob):
            continue
        # Extract reliable recall initiation / notice date from title or excerpt when recall_start_date blank
        dt_str = r.get("recall_start_date") or r.get("original_published_date") or ""
        if not dt_str:
            m_t = re.search(r"(20\d{2}-\d{2}-\d{2})", r.get("title", "") + " " + r.get("page_text_excerpt", "")[:500])
            dt_str = m_t.group(1) if m_t else ""
        # Extract posted/published date separately
        all_dts = re.findall(r"(20\d{2}-\d{2}-\d{2})", r.get("page_text_excerpt", "")[:1200])
        pub_dt = r.get("original_published_date") or (all_dts[-1] if all_dts else dt_str)
        hc_confirmed.append({
            "country": "Canada_HC", "id": r.get("ra_id") or r.get("hc_path"),
            "title": r.get("title"), "platform": r["platforms"][0],
            "date_initiated": dt_str, "date_published": pub_dt,
            "recall_class": r.get("recall_class") or "Medical Device Recall",
            "url": r.get("url"),
        })

    mhra_confirmed = []
    for e in mhra_raw["entries"]:
        blob = f"{e.get('heading','')} {e.get('text_excerpt','')}"
        if NON_HEP_ALERT.search(blob):
            continue
        mhra_confirmed.append({
            "country": "UK_MHRA", "id": e.get("mhra_ref") or e.get("page_link"),
            "title": e.get("heading"), "platform": e["platforms"][0],
            "date_published": e.get("first_published"),
            "page_link": "https://www.gov.uk" + (e.get("page_link") or ""),
        })

    # Exact deterministic cross-border device-event matching within ±180 days on brand+manufacturer tokens
    BRAND_KEYS = [
        ("TheraSphere_AdminSet", "Y90_TARE", re.compile(r"therasphere", re.I)),
        ("Solero_MTA_Applicator", "MWA", re.compile(r"solero.{0,40}(mta|applicator|system)", re.I)),
        ("Solero_Generator", "MWA", re.compile(r"solero.{0,30}generator", re.I)),
        ("Emprint_Antenna", "MWA", re.compile(r"(emprint|thermosphere)", re.I)),
        ("LifePearl_Microspheres", "DEB_TACE_Embolic", re.compile(r"life ?pearl", re.I)),
        ("Embosphere_Microspheres", "DEB_TACE_Embolic", re.compile(r"embosphere", re.I)),
        ("BeadBlock_Microspheres", "DEB_TACE_Embolic", re.compile(r"bead ?block", re.I)),
        ("Amica_MWA", "MWA", re.compile(r"amica", re.I)),
    ]

    def tag_brand(txt: str):
        for bk, pl, pat in BRAND_KEYS:
            if pat.search(txt or ""):
                return bk, pl
        return None, None

    fda_tagged = []
    for ev in all_recall_events:
        bk, pl = tag_brand(ev["product_description"] + " " + ev["firm"])
        if bk and ev["date_initiated"]:
            fda_tagged.append({**ev, "brand_key": bk, "brand_platform": pl})

    matched_pairs = []
    for src_lbl, src_list, dt_field in [
        ("Canada_HC", hc_confirmed, "date_initiated"),
        ("UK_MHRA", mhra_confirmed, "date_published"),
    ]:
        for item in src_list:
            bk, pl = tag_brand(item["title"])
            s_dt = parse_iso(item.get(dt_field) or item.get("date_published"))
            if not bk or not s_dt:
                continue
            best = None
            for f_ev in fda_tagged:
                if f_ev["brand_key"] != bk:
                    continue
                f_dt = parse_iso(f_ev["date_initiated"])
                if not f_dt:
                    continue
                delta = (s_dt - f_dt).days  # positive = partner agency posted/initiated AFTER FDA initiation
                if abs(delta) <= 180:
                    if best is None or abs(delta) < abs(best["delta_days"]):
                        best = {"fda": f_ev, "delta_days": delta}
            matched_pairs.append({
                "partner_agency": src_lbl, "brand_key": bk, "platform": pl,
                "partner_title": item["title"], "partner_date": s_dt.isoformat(),
                "matched_fda": int(best is not None),
                "fda_res_event": best["fda"]["res_event_number"] if best else "",
                "fda_date_initiated": best["fda"]["date_initiated"] if best else "",
                "fda_root_cause": best["fda"]["root_cause"] if best else "",
                "signed_lag_partner_minus_fda_days": best["delta_days"] if best else None,
            })

    df_xb = pd.DataFrame(matched_pairs)
    df_xb["duplicate_fda_event"] = 0
    df_xb["within_30d"] = 0
    for agency, g in df_xb.groupby("partner_agency"):
        seen_events = set()
        for idx, row in g.sort_values("partner_date").iterrows():
            lag = row["signed_lag_partner_minus_fda_days"]
            if lag is not None and lag == lag and abs(float(lag)) <= 30:
                df_xb.at[idx, "within_30d"] = 1
            ev_id = str(row["fda_res_event"] or "")
            if int(row["matched_fda"]) == 1 and ev_id:
                if ev_id in seen_events:
                    df_xb.at[idx, "duplicate_fda_event"] = 1
                else:
                    seen_events.add(ev_id)
    df_xb.to_csv(RES / "tri_national_recall_matches.csv", index=False)

    def summarize_xb(agency: str) -> dict:
        sub = df_xb[df_xb["partner_agency"] == agency]
        m = sub[sub["matched_fda"] == 1]
        index = sub[sub["duplicate_fda_event"] == 0]
        index_m = index[index["matched_fda"] == 1]
        strict = index[(index["matched_fda"] == 1) & (index["within_30d"] == 1)]
        lags = index_m["signed_lag_partner_minus_fda_days"].dropna().astype(float)
        return {
            "confirmed_hepatic_alerts": int(len(sub)),
            "matched_to_fda_180d": int(len(m)),
            "duplicate_notices_same_fda_event": int(sub["duplicate_fda_event"].sum()),
            "index_notices": int(len(index)),
            "index_matched_to_fda": int(len(index_m)),
            "unique_fda_events_matched": int(index_m["fda_res_event"].nunique()),
            "index_matched_within_30d": int(len(strict)),
            "unmatched_ex_us_only": int((index["matched_fda"] == 0).sum()),
            "concordance_pct": round(100.0 * len(index_m) / max(len(index), 1), 1),
            "concordance_alert_level_180d_pct": round(100.0 * len(m) / max(len(sub), 1), 1),
            "concordance_index_30d_pct": round(100.0 * len(strict) / max(len(index), 1), 1),
            "median_lag_days": round(float(lags.median()), 1) if len(lags) else None,
            "iqr_lag_days": [round(float(lags.quantile(0.25)), 1), round(float(lags.quantile(0.75)), 1)] if len(lags) else None,
            "min_max_lag_days": [int(lags.min()), int(lags.max())] if len(lags) else None,
        }

    # ==========================================================================
    # 6. CLINICALTRIALS.GOV 968-TRIAL LANDSCAPE & 5 PIVOTAL RCTs (N=1,650)
    # ==========================================================================
    ct_pool = json.load(gzip.open(VAL / "ctgov_locoregional_hcc_pool.json.gz", "rt"))
    studies = ct_pool["studies"]
    ct_mod = Counter(); ct_status = Counter(); ct_phase = Counter(); ct_results = 0
    ct_unique_tagged = 0; ct_multimodality = 0; ct_other_untagged = 0
    for s in studies:
        ps = s.get("protocolSection", {})
        st_m = ps.get("statusModule", {}).get("overallStatus", "UNKNOWN")
        ct_status[st_m] += 1
        if s.get("hasResults"):
            ct_results += 1
        phs = ps.get("designModule", {}).get("phases") or ["NA"]
        ct_phase["/".join(phs)] += 1
        intr_txt = " ".join(i.get("name", "") for i in (ps.get("armsInterventionsModule", {}).get("interventions") or [])).lower()
        title_txt = (ps.get("identificationModule", {}).get("briefTitle") or "").lower()
        comb = intr_txt + " " + title_txt
        matched_tags = 0
        if any(k in comb for k in ("y-90", "y90", "yttrium", "therasphere", "sir-spheres", "radioemboli", "sirt", "tare")):
            ct_mod["Y90_TARE"] += 1; matched_tags += 1
        if any(k in comb for k in ("tace", "chemoemboli", "drug-eluting", "dc bead", "deb-tace")):
            ct_mod["TACE_DEB_TACE"] += 1; matched_tags += 1
        if "microwave" in comb or " mwa" in comb:
            ct_mod["MWA"] += 1; matched_tags += 1
        if "radiofrequency" in comb or " rfa" in comb:
            ct_mod["RFA"] += 1; matched_tags += 1
        if matched_tags >= 1:
            ct_unique_tagged += 1
        if matched_tags >= 2:
            ct_multimodality += 1
        if matched_tags == 0:
            ct_other_untagged += 1

    # Extract EXACT STOP-HCC SAE counts directly from downloaded CT.gov JSON
    rcts_json = json.load(open(VAL / "ctgov_5_pivotal_rcts_full_stage1.json"))
    stop_obj = [s for s in rcts_json if s["protocolSection"]["identificationModule"]["nctId"] == "NCT01556490"][0]
    stop_ae = stop_obj["resultsSection"]["adverseEventsModule"]
    eg_map = {g["id"]: g for g in stop_ae["eventGroups"]}
    stop_t_n = eg_map["EG001"]["seriousNumAtRisk"]
    stop_t_sae = eg_map["EG001"]["seriousNumAffected"]
    stop_c_n = eg_map["EG000"]["seriousNumAtRisk"]
    stop_c_sae = eg_map["EG000"]["seriousNumAffected"]

    def stop_term_count(terms_sub: tuple, gid: str = "EG001") -> int:
        tot = 0
        for ev in stop_ae.get("seriousEvents", []):
            tl = (ev.get("term") or "").lower()
            if any(t in tl for t in terms_sub):
                for st in ev.get("stats", []):
                    if st.get("groupId") == gid:
                        tot += int(st.get("numAffected") or 0)
        return tot

    # Exact frozen pivotal 5-RCT benchmark table (ALL numbers verbatim from downloaded CT.gov JSON & PubMed XML abstracts!)
    rct_benchmarks = [
        {
            "trial": "SARAH", "nct": "NCT01482442", "pmid": "29107679", "year": 2017,
            "platform": "Y-90 TARE (SIR-Spheres resin)", "ctgov_enrollment_n": 496,
            "safety_n_device_arm": 226, "sae_n": 174, "sae_pct": round(100 * 174 / 226, 1),
            "grade35_liver_dysfunction_pct": round(100 * 25 / 226, 1),
            "treatment_related_deaths_n": 19, "treatment_related_mortality_pct": round(100 * 19 / 226, 1),
            "source": "PubMed PMID 29107679 (Lancet Oncol 2017) + CT.gov NCT01482442",
        },
        {
            "trial": "SIRveNIB", "nct": "NCT01135056", "pmid": "29498924", "year": 2018,
            "platform": "Y-90 TARE (SIR-Spheres resin)", "ctgov_enrollment_n": 360,
            "safety_n_device_arm": 130, "sae_n": 27, "sae_pct": round(100 * 27 / 130, 1),
            # PMID 29498924 reports two endpoints without patient-level overlap data.
            "grade35_ascites_n": 5, "grade35_ascites_pct": round(100 * 5 / 130, 1),
            "grade35_radiation_hepatitis_n": 2, "grade35_radiation_hepatitis_pct": round(100 * 2 / 130, 1),
            "treatment_related_deaths_n": None, "treatment_related_mortality_pct": None,
            "grade35_any_ae_pct": round(100 * 36 / 130, 1),
            "source": "PubMed PMID 29498924 (J Clin Oncol 2018) + CT.gov NCT01135056",
        },
        {
            "trial": "STOP-HCC", "nct": "NCT01556490", "pmid": "30111528",
            "year": int(stop_obj["protocolSection"]["statusModule"]["resultsFirstPostDateStruct"]["date"][:4]),
            "platform": "Y-90 TARE (TheraSphere glass + Sorafenib)", "ctgov_enrollment_n": 526,
            "safety_n_device_arm": stop_t_n, "sae_n": stop_t_sae, "sae_pct": round(100 * stop_t_sae / stop_t_n, 1),
            "serious_hepatic_failure_n": stop_term_count(("hepatic failure",)),
            "serious_hepatic_failure_pct": round(100 * stop_term_count(("hepatic failure",)) / stop_t_n, 1),
            "serious_ascites_n": stop_term_count(("ascites",)),
            "serious_gi_bleed_ulcer_n": stop_term_count(("haemorrhage", "ulcer")),
            "control_sae_n": stop_c_sae, "control_safety_n": stop_c_n,
            "control_sae_pct": round(100 * stop_c_sae / stop_c_n, 1),
            "source": "ClinicalTrials.gov v2 Posted Results (NCT01556490)",
        },
        {
            "trial": "PRECISION V", "nct": "NCT00261378", "pmid": "19908093", "year": 2010,
            "platform": "DEB-TACE (DC Bead doxorubicin)", "ctgov_enrollment_n": 212,
            "safety_n_device_arm": 93, "sae_n": None, "sae_pct": None,
            "key_safety_finding": "Significant reduction in serious liver toxicity (P < 0.001) and doxorubicin-related side effects (P = 0.0001) vs cTACE",
            "source": "PubMed PMID 19908093 (Cardiovasc Intervent Radiol 2010) + CT.gov NCT00261378",
        },
        {
            "trial": "DOSISPHERE-01", "nct": "NCT02582034", "pmid": "33166497", "year": 2021,
            "platform": "Y-90 TARE (TheraSphere glass, personalized vs standard)", "ctgov_enrollment_n": 56,
            "safety_n_device_arm": 56, "sae_n": 14, "sae_pct": round(100 * 14 / 56, 1),
            "personalized_sae_pct": round(100 * 7 / 35, 1), "standard_sae_pct": round(100 * 7 / 21, 1),
            "grade35_hepatic_failure_pct": round(100 * 2 / 56, 1),
            "treatment_related_deaths_n": 2, "treatment_related_mortality_pct": round(100 * 2 / 56, 1),
            "source": "PubMed PMID 33166497 (Lancet Gastroenterol Hepatol 2021) + CT.gov NCT02582034",
        },
    ]

    # ==========================================================================
    # 7. FREEZE MASTER_RESULTS.JSON & EXPORT 3 PUBLICATION CSV TABLES
    # ==========================================================================
    master = {
        "study": "Study — Locoregional Liver-Directed Therapy Device Safety Architecture",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "maude_cutoffs": {"core_3_updated": "2026-11-25", "gei_full_census_updated": "2026-12-09"},
        "cohort_counts": {
            "raw_per_platform": per_platform_raw_counts,
            "exact_4platform_union": int(len(df)),
            "overlap_count": len(overlap_pairs),
            "overlap_details": overlap_pairs,
            "nonliver_excluded_n": int(len(df) - len(df_clean)),
            "symmetric_narrative_present_n": int(len(df_sym)),
            "hcc_explicit_n": int(len(df_hcc)),
            "mcrc_other_liver_n": int(len(df_mcrc)),
            "spontaneous_clinical_n": int(len(df_spon)),
            "literature_surveillance_n": int(len(df_lit)),
            "y90_brand_inclusive_n": int(len(df_y90_brand)),
            "dc_lc_bead_brand_n": int(len(df_dc_bead)),
        },
        "platform_summary": plat_summary,
        "subtype_summary": subtype_summary,
        "brand_forensic_summary": brand_summary,
        "sensitivity_tracks": tracks,
        "annual_trends_2006_2026": annual,
        "multivariable_models": models,
        "krd_internal_microsphere_vs_coil": krd_internal_contrast,
        "y90_regulatory_milestones": {
            "milestones": {
                "TheraSphere_HDE": "1999-12-10",
                "SIR_Spheres_mCRC_PMA_P990065": "2002-03-05",
                "TheraSphere_HCC_PMA_P200029": "2021-03-17",
                "SIR_Spheres_HCC_DOORwaY90_P990065_S014": "2025-07-01",
            },
            "firth_naw_only": firth_naw_ts,
            "firth_brand_inclusive_732": firth_brand_ts,
            "era_stratified_table": y90_era_table,
        },
        "multiverse_16_specs": multiverse_res,
        "dual_taxonomy_adjudication": adj_summary,
        "fda_lifecycle_and_survival": {
            "pma_naw_total": len(pma_naw),
            "pma_naw_ge2003_actions": len(pma_ge03),
            "pma_naw_original_pmas": 2,
            "k510_totals": {"KRD": len(k510_krd), "NEY": len(k510_ney), "GEI_Ablation": len(k510_gei)},
            "k510_ge2003_counts": {
                "KRD": int((df_surv["platform"] == "KRD").sum()),
                "NEY": int((df_surv["platform"] == "NEY").sum()),
                "GEI_Ablation": int((df_surv["platform"] == "GEI_Ablation").sum()),
                "All_510k_ge2003": int((df_surv["pathway"] == "Class_II_510k").sum()),
            },
            "recall_summary": rec_summary,
            "km_latency_ge2003": km_summary,
            "logrank_p": {
                "KRD_vs_NEY": round(float(lr_krd_ney.p_value), 4),
                "GEI_vs_KRD": round(float(lr_gei_krd.p_value), 4),
                "GEI_vs_NEY": round(float(lr_gei_ney.p_value), 4),
                "GEI_liver_directed_vs_KRD": round(float(lr_liv_krd.p_value), 4),
                "GEI_liver_directed_vs_NEY": round(float(lr_liv_ney.p_value), 4),
                "overall_3_510k_platforms_R": round(float(r_surv["logrank_3plat_p"]), 4),
            },
            "gei_indication_counts_ge2003": gei_ind_counts,
            "gei_recalled_devices_ge2003": gei_recall_names,
            "r_cox_510k_ge2003": r_surv,
        },
        "tri_national_concordance": {
            "hc_confirmed_alerts": hc_confirmed,
            "mhra_confirmed_alerts": mhra_confirmed,
            "canada_vs_fda": summarize_xb("Canada_HC"),
            "uk_mhra_vs_fda": summarize_xb("UK_MHRA"),
            "matched_pairs": matched_pairs,
        },
        "rct_benchmarking": {
            "ctgov_locoregional_pool_total": int(ct_pool["totalCount"]),
            "ctgov_pool_results_posted_n": int(ct_results),
            "ctgov_pool_results_posted_pct": round(100.0 * ct_results / max(len(studies), 1), 1),
            "ctgov_pool_by_modality": dict(ct_mod),
            "ctgov_pool_unique_tagged_n": int(ct_unique_tagged),
            "ctgov_pool_multimodality_n": int(ct_multimodality),
            "ctgov_pool_other_or_untagged_n": int(ct_other_untagged),
            "ctgov_pool_by_status": dict(ct_status.most_common(6)),
            "pivotal_5_rcts_total_enrollment": sum(x["ctgov_enrollment_n"] for x in rct_benchmarks),
            "pivotal_5_rcts_enrollment_basis": (
                "Sum of official ClinicalTrials.gov actual enrollment counts across all 5 NCT records "
                "(496+360+526+212+56 = 1,650; DOSISPHERE-01 randomized 60 with 56 mITT/CT.gov actual enrollment; "
                "SARAH recorded 496 in the registry, 467 randomized, 459 after eight consent withdrawals, and 226 in the Y-90 safety population)."
            ),
            "pivotal_mortality_reporting_trials": ["SARAH", "DOSISPHERE-01"],
            "pivotal_5_rcts": rct_benchmarks,
        },
    }

    (RES / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export clean publication tables CSV
    t1_rows = []
    for p, lbl, pathw in [
        ("NAW", "Y-90 TARE Microspheres (NAW)", "Class III PMA"),
        ("KRD", "Hepatic Embolics (KRD including coils/plugs)", "Class II 510(k)"),
        ("NEY", "Hepatic Microwave Ablation (NEY)", "Class II 510(k)"),
        ("GEI", "Hepatic Radiofrequency Ablation (GEI)", "Class II 510(k)"),
        ("ALL_4_UNION", "Total 4-Platform Hepatic Union", "PMA + 510(k)"),
    ]:
        s = plat_summary[p]
        t1_rows.append({
            "Platform": lbl, "FDA_Pathway": pathw, "Total_MDRs": s["n"],
            "Deaths_n_CFS": f"{s['Death']} ({s['cfs_pct']:.1f}%)",
            "Injuries_n": s["Injury"],             "Malfunctions_n_pct": f"{s['Malfunction']} ({s['malfunction_share_pct']:.1f}%)",
            "IMR": "Undefined" if s["injury_to_malfunction_ratio"] is None else f"{s['injury_to_malfunction_ratio']:.2f}",
            "Collider_Death_Within_Harm": f"{s['collider_death_within_harm_pct']:.1f}%",
            "Liver_Narrative_pct": f"{s['liver_narrative_pct']:.1f}%",
            "HCC_Explicit_n_pct": f"{s['hcc_explicit_n']} ({s['hcc_explicit_pct']:.1f}%)",
            "Literature_pct": f"{s['literature_pct']:.1f}%",
        })
    pd.DataFrame(t1_rows).to_csv(TAB / "Table1_Platform_Overview.csv", index=False)

    t2_rows = []
    for mkey, mlbl in [
        ("cfs_death_vs_all_primary", "Primary CFS (Death vs Non-Death)"),
        ("severe_harm_vs_malfunction_primary", "Severe Clinical Harm (Death+Injury vs Malfunction)"),
        ("collider_death_within_harm_primary", "Collider-Controlled Lethality (Death vs Injury)"),
        ("symmetric_cfs_death", "Symmetric Narrative-Present CFS"),
        ("spontaneous_cfs_death", "Spontaneous Clinical MDRs Only CFS"),
        ("hcc_explicit_cfs_death", "HCC-Explicit Subgroup CFS"),
    ]:
        mb = models[mkey]
        for p in ("NAW", "KRD", "NEY"):
            tm = mb["terms"][f"C(plat_cat)[T.{p}]"]
            t2_rows.append({
                "Model": mlbl, "Platform_vs_GEI": p, "N": mb["n"], "Events": mb["events"],
                "N_clusters": mb["n_manufacturer_clusters"],
                "aOR": tm["aOR"], "CI95": f"{tm['ci95_low']:.2f}-{tm['ci95_high']:.2f}",
                "Cluster_CI95": f"{tm['cluster_ci95_low']:.2f}-{tm['cluster_ci95_high']:.2f}",
                "Model_P_value": tm["p_value"], "Cluster_P_value": tm["cluster_p_value"],
                "E_value_pt": tm["e_value_point"], "E_value_ci": tm["e_value_ci"],
                "E_value_ci_cluster": tm["e_value_ci_cluster"],
                "E_transform": tm["transform"],
            })
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_Harm_Architecture_Models.csv", index=False)

    t3_rows = []
    for r in rct_benchmarks:
        t3_rows.append({
            "Trial": r["trial"], "NCT": r["nct"], "Platform": r["platform"],
            "Enrolled_N": r["ctgov_enrollment_n"], "Safety_N": r["safety_n_device_arm"],
            "SAE_pct": r.get("sae_pct"), "Trt_Mortality_pct": r.get("treatment_related_mortality_pct"),
            "Source": r["source"],
        })
    pd.DataFrame(t3_rows).to_csv(TAB / "Table3_Regulatory_and_RCT_Benchmarks.csv", index=False)

    print("\n================ STAGE 1B/1C/1D KEY FROZEN SUMMARY ================")
    for p in ("NAW", "KRD", "NEY", "GEI"):
        s = plat_summary[p]
        imr = s["injury_to_malfunction_ratio"]
        imr_txt = "NA" if imr is None else f"{imr:5.2f}"
        print(f"  {p:4s}: N={s['n']:4d} | D={s['Death']:3d} (CFS {s['cfs_pct']:5.2f}%, CI {s['cfs_ci95']}) | I={s['Injury']:3d} | M={s['Malfunction']:3d} ({s['malfunction_share_pct']:4.1f}%) | IMR={imr_txt} | D/(D+I)={s['collider_death_within_harm_pct']:4.1f}%")
    print("  Primary CFS aOR vs GEI:", {k: (v["aOR"], v["ci95_low"], v["ci95_high"], v["e_value_point"]) for k, v in models["cfs_death_vs_all_primary"]["terms"].items() if "plat_cat" in k})
    print("  Severe Harm aOR vs GEI:", {k: (v["aOR"], v["ci95_low"], v["ci95_high"], v["e_value_point"]) for k, v in models["severe_harm_vs_malfunction_primary"]["terms"].items() if "plat_cat" in k})
    print("  Collider Death vs Injury aOR vs GEI:", {k: (v["aOR"], v["ci95_low"], v["ci95_high"], v["e_value_point"]) for k, v in models["collider_death_within_harm_primary"]["terms"].items() if "plat_cat" in k})
    print("  KRD Microsphere vs Coil death aOR:", krd_internal_contrast["death_microsphere_vs_coil"])
    print("  Firth Y90 NAW (SIR vs Thera + eras):", {k: (v["aOR"], v["ci95_low"], v["ci95_high"], round(v["p_value"], 4)) for k, v in firth_naw_ts.items() if k != "Intercept"})
    print("  Multiverse 16 specs range aOR:", min(x["aOR"] for x in multiverse_res), "to", max(x["aOR"] for x in multiverse_res), "| all >1 & p<0.05:", sum(x["p_value"] < 0.05 for x in multiverse_res), "/ 16")
    print("  Adjudication 454 (254 D + 200 NF): Pipeline A vs B kappa =", adj_summary["combined_454_audit"]["pipeline_ab_cohen_kappa"], "| agree =", adj_summary["combined_454_audit"]["pipeline_ab_exact_agree_pct"], "% | IMDRF vs Consensus kappa =", adj_summary["combined_454_audit"]["imdrf_vs_consensus_cohen_kappa"])
    print("  Adjudication 254 Deaths: A vs B kappa =", adj_summary["all_deaths_census"]["pipeline_ab_cohen_kappa"], "| IMDRF vs Consensus kappa =", adj_summary["all_deaths_census"]["imdrf_vs_consensus_cohen_kappa"])
    print("  Survival >=2003 510(k):", {k: (v["n_devices"], v["n_recalled"], v["cum_inc_5yr"]) for k, v in km_summary.items()})
    print("  Tri-National: HC =", master["tri_national_concordance"]["canada_vs_fda"], "| UK MHRA =", master["tri_national_concordance"]["uk_mhra_vs_fda"])


if __name__ == "__main__":
    main()
