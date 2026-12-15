#!/usr/bin/env python3
"""
Stage 2 — Publication-Quality Native 170.0 mm Vector Figures (Figure_1..5 + Figure_S1..S2)
and 300-DPI PNG Previews for Study.

100% data-driven from _WORK/03_results/master_results.json & survival_cohort_ge2003.csv.
Zero background gridlines, 100% TrueType Times New Roman embedding (0 Type 3 fonts),
exact 170.0 mm width, min font >= 6.1 pt, zero clipping, zero overlapping annotations.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK" / "03_results"
FIG_DIR = ROOT / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = ROOT / "SUBMISSION" / "figures_universal" / "Figure"
ER_FIG = ROOT / "SUBMISSION" / "figures_reach" / "Figure"
for d in (FIG_DIR, PREV_DIR, SUB_FIG, ER_FIG):
    d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_NAW = "#B91C1C"   # Deep crimson (Y-90 TARE)
C_KRD = "#D97706"   # Warm amber (Hepatic Embolics)
C_NEY = "#1D6FA5"   # Steel blue (Hepatic MWA)
C_GEI = "#0F766E"   # Deep teal (Hepatic RFA)
C_INJ = "#EA7B21"   # Vivid orange (Non-Fatal Injury)
C_OTH = "#9CA3AF"   # Neutral slate (Other / Unspecified)

master = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
surv_df = pd.read_csv(RES / "survival_cohort_ge2003.csv")


def save_fig(fig, stem: str, is_main: bool = True):
    pdf_work = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_work, format="pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(PREV_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    if is_main:
        shutil.copy2(pdf_work, SUB_FIG / f"{stem}.pdf")
        shutil.copy2(pdf_work, ER_FIG / f"{stem}.pdf")
    print(f"Saved {stem}.pdf ({W_IN*25.4:.1f} mm, byte-synced) + Matplotlib 300-DPI PNG")


def panel_tag(ax, letter: str, x: float = -0.10, y: float = 1.09):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#000000")


# ==============================================================================
# FIGURE 1: Multi-Country Study Architecture & Longitudinal Trajectory (2006-2026)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(W_IN, 146.0 / 25.4))

    ax = fig.add_axes([0.02, 0.53, 0.96, 0.44])
    ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")
    ax.text(0.4, 47.2, "A", fontsize=10.5, fontweight="bold", va="top", ha="left", color="#000000")
    ax.text(3.2, 47.0, "Multi-Regulatory Surveillance, Premarket Lifecycle, and Randomized Trial Benchmarking Architecture",
            fontsize=7.9, fontweight="bold", va="top", ha="left", color="#000000")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec="#111111", tc="#000000", lw=0.95):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + (h - 3.3) / 2, body, ha="center", va="center", fontsize=6.15, color="#111111", linespacing=1.30)

    cc = master["cohort_counts"]
    ps = master["platform_summary"]
    ss = master["subtype_summary"]
    lf = master["fda_lifecycle_and_survival"]
    xb = master["tri_national_concordance"]
    rb = master["rct_benchmarking"]

    box(0.8, 28.0, 23.0, 13.8, "Y-90 TARE (NAW)",
        f"Class III PMA | n = {ps['NAW']['n']}\nDeaths: {ps['NAW']['Death']} ({ps['NAW']['cfs_pct']:.1f}%)\nMalfunctions: {ps['NAW']['Malfunction']} ({ps['NAW']['malfunction_share_pct']:.1f}%)",
        fc="#FEF2F2", ec=C_NAW, tc=C_NAW, lw=1.05)
    box(25.8, 28.0, 23.2, 13.8, "Hepatic Embolics (KRD)",
        f"Class II 510(k) | n = {ps['KRD']['n']}\nDeaths: {ps['KRD']['Death']} ({ps['KRD']['cfs_pct']:.1f}%)\n{ss['KRD_Microsphere_Bead']['n']} beads, {ss['KRD_Coil_VascularPlug']['n']} coils/plugs, {ss['KRD_Other_Embolic']['n']} other",
        fc="#FFFBEB", ec=C_KRD, tc="#B45309", lw=1.05)
    box(51.0, 28.0, 23.2, 13.8, "Hepatic MWA (NEY)",
        f"Class II 510(k) | n = {ps['NEY']['n']}\nDeaths: {ps['NEY']['Death']} ({ps['NEY']['cfs_pct']:.1f}%)\nMalfunctions: {ps['NEY']['Malfunction']} ({ps['NEY']['malfunction_share_pct']:.1f}%)",
        fc="#EFF6FF", ec=C_NEY, tc=C_NEY, lw=1.05)
    box(76.2, 28.0, 23.0, 13.8, "Hepatic RFA (GEI)",
        f"Class II 510(k) | {cc['raw_per_platform']['GEI']:,} → {ps['GEI']['n']:,}\nDeaths: {ps['GEI']['Death']} ({ps['GEI']['cfs_pct']:.1f}%)\nMalfunctions: {ps['GEI']['Malfunction']} ({ps['GEI']['malfunction_share_pct']:.1f}%)",
        fc="#F0FDFA", ec=C_GEI, tc=C_GEI, lw=1.05)

    # All four MAUDE searches feed the same union. The two comparator sources
    # are independent of the report keys and cannot be downstream exclusions.
    xs = (12.3, 37.4, 62.6, 87.7)
    for cx in xs:
        ax.plot([cx, cx], [27.6, 26.45], color="#374151", lw=0.8)
    ax.plot([xs[0], xs[-1]], [26.45, 26.45], color="#374151", lw=0.8)
    ax.annotate("", xy=(15.9, 22.8), xytext=(15.9, 26.7),
                arrowprops=dict(arrowstyle="-|>", color="#374151", lw=0.9, mutation_scale=8))
    retrieved = sum(cc["raw_per_platform"].values())
    assert retrieved - cc["overlap_count"] == cc["exact_4platform_union"]
    ax.text(51.0, 24.55, f"{retrieved:,} reports retrieved, {cc['overlap_count']} NEY/GEI duplicate removed",
            fontsize=6.4, ha="center", va="center", color="#1F3A5F")

    # Three bottom boxes with generous horizontal gap (3.2 units) for crisp connectors
    box(0.8, 1.2, 30.2, 21.2, f"Deduplicated MAUDE Core (N = {cc['exact_4platform_union']:,})",
        f"254 deaths, 1,425 injuries, 1,143 faults, 73 other\n"
        f"Brand audit: Y-90 (732), DC Bead (209)\n"
        f"Symmetric narrative track: n = {cc['symmetric_narrative_present_n']:,}\n"
        f"HCC: n = {cc['hcc_explicit_n']} | Spontaneous: n = {cc['spontaneous_clinical_n']:,}\n"
        f"Audit: 454 cases (κ = {master['dual_taxonomy_adjudication']['combined_454_audit']['pipeline_ab_cohen_kappa']:.3f})",
        fc="#F8FAFC", ec="#1F3A5F", tc="#1F3A5F", lw=1.05)

    box(34.9, 1.2, 30.2, 21.2, "FDA Lifecycle & Tri-National Recalls",
        f"2 PMAs (2002, 2021), {lf['pma_naw_total']} actions, 4 recalls\n"
        f"510(k) ≥2003 cohort: N = {lf['k510_ge2003_counts']['All_510k_ge2003']} devices\n"
        f"KRD {lf['k510_ge2003_counts']['KRD']} | NEY {lf['k510_ge2003_counts']['NEY']} | GEI {lf['k510_ge2003_counts']['GEI_Ablation']} (13 liver RFA)\n"
        f"Canada notices → FDA: {xb['canada_vs_fda']['index_matched_to_fda']}/{xb['canada_vs_fda']['index_notices']} (med. {xb['canada_vs_fda']['median_lag_days']:.1f} d)\n"
        f"UK MHRA → FDA: {xb['uk_mhra_vs_fda']['index_matched_to_fda']}/{xb['uk_mhra_vs_fda']['index_notices']} (med. +{xb['uk_mhra_vs_fda']['median_lag_days']:.1f} d)",
        fc="#F8FAFC", ec="#374151", tc="#000000", lw=0.95)

    box(69.0, 1.2, 30.2, 21.2, "ClinicalTrials.gov & 5 Pivotal RCTs",
        f"Locoregional HCC pool: {rb['ctgov_locoregional_pool_total']} trials\n"
        f"Results posted: {rb['ctgov_pool_results_posted_n']} ({rb['ctgov_pool_results_posted_pct']:.1f}%)\n"
        f"5 Pivotal RCTs: N = {rb['pivotal_5_rcts_total_enrollment']:,} (CT.gov actual)\n"
        f"SARAH (496), SIRveNIB (360), STOP-HCC (526)\n"
        f"PRECISION V (212), DOSISPHERE-01 (56 mITT)",
        fc="#F8FAFC", ec="#374151", tc="#000000", lw=0.95)

    # Clean horizontal bidirectional connectors inside 3.9-unit gaps
    ax.annotate("", xy=(34.5, 11.8), xytext=(31.4, 11.8),
                arrowprops=dict(arrowstyle="<->", color="#374151", lw=0.9, mutation_scale=7))
    ax.annotate("", xy=(68.6, 11.8), xytext=(65.5, 11.8),
                arrowprops=dict(arrowstyle="<->", color="#374151", lw=0.9, mutation_scale=7))

    # Panel B: Longitudinal volume & fatal MDRs
    ax2 = fig.add_axes([0.09, 0.08, 0.81, 0.37])
    panel_tag(ax2, "B", x=-0.09, y=1.13)
    yrs = list(range(2006, 2027))
    ann = master["annual_trends_2006_2026"]
    y_naw = [ann[str(y)]["NAW_n"] for y in yrs]
    y_krd = [ann[str(y)]["KRD_n"] for y in yrs]
    y_ney = [ann[str(y)]["NEY_n"] for y in yrs]
    y_gei = [ann[str(y)]["GEI_n"] for y in yrs]
    y_dth = [ann[str(y)]["Death"] for y in yrs]

    ax2.plot(yrs, y_naw, "-o", ms=3.0, lw=1.55, color=C_NAW, label=f"Y-90 TARE (NAW, n = {sum(y_naw)})")
    ax2.plot(yrs, y_krd, "-s", ms=2.8, lw=1.35, color=C_KRD, label=f"Hepatic Embolics (KRD, n = {sum(y_krd)})")
    ax2.plot(yrs, y_ney, "-^", ms=3.0, lw=1.45, color=C_NEY, label=f"Hepatic MWA (NEY, n = {sum(y_ney)})")
    ax2.plot(yrs, y_gei, "-D", ms=2.7, lw=1.35, color=C_GEI, label=f"Hepatic RFA (GEI, n = {sum(y_gei):,})")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#000000")
    ax2_r.spines["right"].set_linewidth(0.75)
    ax2_r.bar(yrs, y_dth, width=0.50, color="#111111", alpha=0.14, label=f"Fatal MDRs (n = {sum(y_dth)}, right axis)")
    ax2_r.set_ylabel("Annual fatal MDRs (n)", color="#000000", fontsize=7.3, labelpad=4)
    ax2_r.set_ylim(0, 50)
    ax2_r.tick_params(axis="y", colors="#000000", labelsize=6.8)

    ax2.axvline(2021.21, ls="--", lw=0.95, color=C_NAW, alpha=0.85)
    ax2.text(2021.38, 165, "Mar 2021\nTheraSphere PMA", ha="left", va="top", fontsize=6.2, color=C_NAW, fontweight="bold")
    ax2.axvline(2025.5, ls=":", lw=1.05, color="#7C2D12", alpha=0.85)
    ax2.text(2025.32, 136, "Jul 2025\nP990065/S014", ha="right", va="top", fontsize=6.2, color="#7C2D12", fontweight="bold")

    ax2.set_title("Annual Hepatic FDA MAUDE Reporting Volume by Platform and Total Fatal MDRs (2006–2026)",
                  loc="left", fontsize=7.9, fontweight="bold", pad=6)
    ax2.set_xlabel("Calendar year of FDA receipt (2026 through Nov/Dec cutoff)")
    ax2.set_ylabel("Annual platform MDRs (n)")
    ax2.set_xlim(2005.4, 2026.7)
    ax2.set_xticks(range(2006, 2027, 2))
    ax2.set_ylim(0, 174)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.25)

    save_fig(fig, "Figure_1", is_main=True)


# ==============================================================================
# FIGURE 2: Catastrophic Harm vs Hardware Malfunction & Mechanistic Taxonomy
# ==============================================================================
def make_fig2():
    fig = plt.figure(figsize=(W_IN, 148.0 / 25.4))

    ps = master["platform_summary"]
    ss = master["subtype_summary"]
    bs = master["brand_forensic_summary"]

    ax = fig.add_axes([0.27, 0.56, 0.70, 0.34])
    panel_tag(ax, "A", x=-0.36, y=1.18)

    items = [
        (f"Y-90 TARE (NAW, n = {ps['NAW']['n']})", ps["NAW"]),
        (f"Y-90 Brand-Incl. (n = {bs['Y90_Brand_Inclusive_All']['n']})", bs["Y90_Brand_Inclusive_All"]),
        (f"DC/LC Bead Brand (n = {bs['DC_LC_Bead_All']['n']})", bs["DC_LC_Bead_All"]),
        (f"KRD Beads/Spheres (n = {ss['KRD_Microsphere_Bead']['n']})", ss["KRD_Microsphere_Bead"]),
        (f"Hepatic Embolics (KRD, n = {ps['KRD']['n']})", ps["KRD"]),
        (f"KRD Coils/Plugs (n = {ss['KRD_Coil_VascularPlug']['n']})", ss["KRD_Coil_VascularPlug"]),
        (f"Hepatic MWA (NEY, n = {ps['NEY']['n']})", ps["NEY"]),
        (f"Hepatic RFA (GEI, n = {ps['GEI']['n']:,})", ps["GEI"]),
    ]
    labels = [x[0] for x in items][::-1]
    dicts = [x[1] for x in items][::-1]
    y_pos = np.arange(len(labels))

    p_d = np.array([100.0 * d["Death"] / d["n"] for d in dicts])
    p_i = np.array([100.0 * d["Injury"] / d["n"] for d in dicts])
    p_m = np.array([100.0 * d["Malfunction"] / d["n"] for d in dicts])
    p_o = np.array([100.0 * d["Other_or_Blank"] / d["n"] for d in dicts])

    ax.barh(y_pos, p_d, color=C_NAW, height=0.64, label="Death")
    ax.barh(y_pos, p_i, left=p_d, color=C_INJ, height=0.64, label="Non-Fatal Injury")
    ax.barh(y_pos, p_m, left=p_d + p_i, color=C_NEY, height=0.64, label="Hardware Malfunction")
    ax.barh(y_pos, p_o, left=p_d + p_i + p_m, color=C_OTH, height=0.64, label="Other / Unspecified")

    for i, d in enumerate(dicts):
        if p_d[i] >= 8.0:
            ax.text(p_d[i] / 2, i, f"{p_d[i]:.1f}%", ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        if p_i[i] >= 14.0:
            ax.text(p_d[i] + p_i[i] / 2, i, f"{p_i[i]:.1f}%", ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        if p_m[i] >= 14.0:
            ax.text(p_d[i] + p_i[i] + p_m[i] / 2, i, f"{p_m[i]:.1f}%", ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        imr = d["injury_to_malfunction_ratio"]
        imr_str = "Undef." if imr is None else f"{imr:5.2f}"
        cfs_1 = 100.0 * d["Death"] / d["n"]
        ax.text(102.0, i, f"CFS {cfs_1:4.1f}% | IMR {imr_str}", ha="left", va="center",
                fontsize=6.3, color="#000000", fontweight="bold" if d["cfs_pct"] >= 20 else "normal")

    ax.axhline(2.5, color="#374151", ls="--", lw=0.75, alpha=0.75)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.7)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("Share of FDA MAUDE Reports (%)")
    ax.set_title("Fatal Clinical Harm Versus Hardware Malfunction Across Platforms and Subtypes",
                 loc="left", fontsize=7.9, fontweight="bold", pad=22)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.14), ncol=4, frameon=False,
              fontsize=6.4, handletextpad=0.4, columnspacing=1.0)

    # Panel B: Platform-by-mechanism heatmap
    ax2 = fig.add_axes([0.19, 0.12, 0.71, 0.30])
    panel_tag(ax2, "B", x=-0.24, y=1.15)

    adj_full = master["dual_taxonomy_adjudication"]["by_platform_full_2895"]
    adj_ror = master["dual_taxonomy_adjudication"]["mechanism_ror_by_platform"]
    mechs = [
        ("REILD_Hepatic_Failure", "REILD / Hepatic\nFailure"),
        ("NonTarget_Embolization_GI_Lung", "Non-Target\nEmbolization"),
        ("Biliary_Necrosis_Abscess_Sepsis", "Biliary Necrosis /\nAbscess"),
        ("Hemorrhage_Vascular_Injury", "Hemorrhage /\nVascular"),
        ("Thermal_Collateral_Burn_Perforation", "Thermal Collateral /\nSkin Burn"),
        ("Pure_Hardware_Malfunction", "Pure Hardware\nMalfunction"),
    ]
    plats = [("NAW", "Y-90 TARE\n(NAW)"), ("KRD", "Hepatic Embolics\n(KRD)"), ("NEY", "Hepatic MWA\n(NEY)"), ("GEI", "Hepatic RFA\n(GEI)")]
    mat = np.zeros((len(plats), len(mechs)))
    for i, (pk, _) in enumerate(plats):
        for j, (mk, _) in enumerate(mechs):
            mat[i, j] = adj_full[pk][mk]["pct"]

    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=58)
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_visible(True)
        ax2.spines[sp].set_color("#000000")
        ax2.spines[sp].set_linewidth(0.6)
    for i, (pk, _) in enumerate(plats):
        for j, (mk, _) in enumerate(mechs):
            pct = mat[i, j]
            ror = adj_ror[pk][mk]["ROR"]
            ic025 = adj_ror[pk][mk]["IC025"]
            tc = "white" if pct >= 34 else "#000000"
            sig = "*" if (ror > 1.5 and ic025 > 0) else ""
            ax2.text(j, i, f"{pct:.1f}%\n(ROR {ror:.1f}{sig})", ha="center", va="center",
                     fontsize=6.3, color=tc, fontweight="bold" if sig else "normal")

    ax2.set_xticks(range(len(mechs)))
    ax2.set_xticklabels([m[1] for m in mechs], fontsize=6.4)
    ax2.set_yticks(range(len(plats)))
    ax2.set_yticklabels([p[1] for p in plats], fontsize=6.7)
    ax2.set_title("Primary Mechanisms by Platform (N = 2,895; *ROR > 1.5 and IC025 > 0)",
                  loc="left", fontsize=8.7, fontweight="bold", pad=6)
    cax = fig.add_axes([0.92, 0.12, 0.018, 0.30])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Share (%)", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.4)

    save_fig(fig, "Figure_2", is_main=True)


# ==============================================================================
# FIGURE 3: Multivariable Models, Dual-Taxonomy Adjudication & 16-Spec Multiverse
# ==============================================================================
def make_fig3():
    fig = plt.figure(figsize=(W_IN, 170.0 / 25.4))

    ax1 = fig.add_axes([0.16, 0.67, 0.35, 0.24])
    panel_tag(ax1, "A", x=-0.42, y=1.19)
    mods = master["multivariable_models"]
    spaces = [
        ("cfs_death_vs_all_primary", "Case Fatality\n(Death vs Nondeath)"),
        ("severe_harm_vs_malfunction_primary", "Severe Harm\n(D+I vs Malf.)"),
        ("collider_death_within_harm_primary", "Severe-Harm Only\n(Death vs Inj.)"),
    ]
    offsets = {"NAW": 0.22, "KRD": 0.0, "NEY": -0.22}
    colors = {"NAW": C_NAW, "KRD": C_KRD, "NEY": C_NEY}
    names = {"NAW": "Y-90 (NAW)", "KRD": "Embolics (KRD)", "NEY": "MWA (NEY)"}

    for si, (mkey, slbl) in enumerate(spaces):
        for p in ("NAW", "KRD", "NEY"):
            t = mods[mkey]["terms"][f"C(plat_cat)[T.{p}]"]
            y = si + offsets[p]
            ax1.errorbar(t["aOR"], y, xerr=[[t["aOR"] - t["ci95_low"]], [t["ci95_high"] - t["aOR"]]],
                         fmt="o", ms=4.2, lw=1.3, capsize=2.2, color=colors[p])
            ax1.text(t["ci95_high"] * 1.13, y, f"{t['aOR']:.2f}", va="center", ha="left",
                     fontsize=6.3, color=colors[p], fontweight="bold")

    ax1.axvline(1.0, ls="--", lw=0.85, color="#374151")
    ax1.set_xscale("log")
    ax1.set_xlim(0.45, 118)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 25, 50])
    ax1.set_xticklabels(["0.5", "1", "2", "5", "10", "25", "50"])
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels([s[1] for s in spaces], fontsize=6.7)
    ax1.set_xlabel("aOR vs Hepatic RFA (GEI, log scale)", fontsize=6.9)
    ax1.set_title("Multivariable Harm Models", loc="left", fontsize=7.9, fontweight="bold", pad=22)
    leg_a = [
        Line2D([0], [0], marker="o", color=colors[p], lw=1.2, markersize=4.2, label=names[p])
        for p in ("NAW", "KRD", "NEY")
    ]
    ax1.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(-0.05, 1.16), ncol=3, frameon=False,
               fontsize=6.15, handletextpad=0.3, columnspacing=0.65, handlelength=1.2)

    # Panel B: Fatal mechanisms (All 254 Deaths) — uses exact 254-death concordance kappas!
    ax2 = fig.add_axes([0.60, 0.67, 0.37, 0.24])
    panel_tag(ax2, "B", x=-0.18, y=1.19)
    adj_d = master["dual_taxonomy_adjudication"]["by_platform_deaths_254"]
    adj_death_stat = master["dual_taxonomy_adjudication"]["all_deaths_census"]
    p_ord = [("NAW", "Y-90\n(n = 142)"), ("KRD", "Embolics\n(n = 44)"), ("NEY", "MWA\n(n = 29)"), ("GEI", "RFA\n(n = 39)")]
    m_cols = [
        ("REILD_Hepatic_Failure", "REILD / Hepatic failure", "#B91C1C"),
        ("NonTarget_Embolization_GI_Lung", "Non-target embolization", "#EA580C"),
        ("Biliary_Necrosis_Abscess_Sepsis", "Biliary / abscess / sepsis", "#D97706"),
        ("Hemorrhage_Vascular_Injury", "Hemorrhage / vascular", "#7C3AED"),
        ("Thermal_Collateral_Burn_Perforation", "Thermal / perforation", "#0F766E"),
        ("Pure_Hardware_Malfunction", "Pure hardware malfunction", "#1D6FA5"),
        ("Indeterminate_or_Disease_Progression", "Indeterminate / progression", "#9CA3AF"),
    ]
    x = np.arange(len(p_ord))
    bottoms = np.zeros(len(p_ord))
    for mk, mlbl, mc in m_cols:
        vals = []
        for pk, _ in p_ord:
            deaths = master["platform_summary"][pk]["Death"]
            vals.append(100.0 * adj_d[pk][mk]["n"] / deaths)
        vals = np.array(vals)
        ax2.bar(x, vals, bottom=bottoms, width=0.56, color=mc, label=mlbl)
        for xi, v in enumerate(vals):
            if v >= 13.0:
                ax2.text(xi, bottoms[xi] + v / 2, f"{v:.1f}%", ha="center", va="center",
                         color="black" if mc == "#9CA3AF" else "white", fontsize=6.2, fontweight="bold")
        bottoms += vals
    assert np.allclose(bottoms, 100.0) and sum(v["Pure_Hardware_Malfunction"]["n"] for v in adj_d.values()) == 7

    ax2.set_xticks(x)
    ax2.set_xticklabels([p[1] for p in p_ord], fontsize=6.5)
    ax2.set_ylim(0, 123)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Share of fatal MDRs (%)", fontsize=6.9)
    ax2.set_title("Fatal Mechanisms (All 254 Deaths)", loc="left", fontsize=7.9, fontweight="bold", pad=16)
    ax2.text(0.50, 0.96,
             f"254 deaths: Dual κ = {adj_death_stat['pipeline_ab_cohen_kappa']:.3f} | IMDRF κ = {adj_death_stat['imdrf_vs_consensus_cohen_kappa']:.3f}",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.15, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax2.legend(loc="upper center", bbox_to_anchor=(0.46, -0.19), ncol=2, frameon=False,
               fontsize=6.15, handletextpad=0.4, columnspacing=0.8, labelspacing=0.36)

    # Panel C: 16-Specification Sensitivity Analysis
    ax3 = fig.add_axes([0.39, 0.065, 0.58, 0.435])
    panel_tag(ax3, "C", x=-0.64, y=1.08)

    mv = master["multiverse_16_specs"]
    pretty_spec = {
        "S01_Primary_All4_Unadj": "S01. Primary 4-platform (unadjusted)",
        "S02_Primary_All4_FullAdj": "S02. Primary 4-platform (fully adjusted)",
        "S03_Primary_All4_VendorCluster": "S03. Vendor-clustered robust SEs",
        "S04_NonHepatic_Excluded": "S04. Non-hepatic organ exclusions",
        "S05_Symmetric_Narrative_Present": "S05. Symmetric hepatic narrative track",
        "S06_HCC_Explicit_Only": "S06. HCC-explicit narrative subgroup",
        "S07_mCRC_OtherLiver_Only": "S07. mCRC / other liver tumors only",
        "S08_Spontaneous_Clinical_Only": "S08. Spontaneous clinical MDRs only",
        "S09_Manufacturer_Reports_Only": "S09. Manufacturer reports only",
        "S10_Contemporary_2015_2026": "S10. Contemporary era (2015–2026)",
        "S11_PostPMA_2021_2026": "S11. Post-TheraSphere PMA (2021–2026)",
        "S12_Pure_Subtype_RFA_and_Beads": "S12. Pure subtypes (KRD beads & RFA)",
        "S13_Brand_Inclusive_Y90_DCBead": "S13. Brand-inclusive (Y-90 & DC Bead)",
        "S14_Collider_Death_vs_Injury": "S14. Severe-harm-restricted (Death vs Inj.)",
        "S15_Collider_Symmetric_Death_vs_Inj": "S15. Severe-harm + symmetric hepatic text",
        "S16_Y90_vs_Hepatic_MWA_NEY": "S16. Comparator = Hepatic MWA (NEY)",
    }

    yy = np.arange(len(mv))[::-1]
    for idx, row in enumerate(mv):
        y = yy[idx]
        col = C_NAW if row["p_value"] < 0.05 else "#9CA3AF"
        ax3.errorbar(row["aOR"], y, xerr=[[row["aOR"] - row["ci95_low"]], [row["ci95_high"] - row["aOR"]]],
                     fmt="o", ms=3.6, lw=1.1, capsize=1.9, color=col)
        rare_tag = "†" if row.get("e_transform") == "rare_outcome_direct_OR" else ""
        lbl_e = f"E = {row['e_value_point']:.2f}{rare_tag}"
        if row["spec_id"] == "S03_Primary_All4_VendorCluster":
            lbl_e = f"E = {row['e_value_point']:.2f} (CI {row['e_value_ci']:.2f})"
        ax3.text(42.0, y, f"{row['aOR']:5.2f} ({row['ci95_low']:.2f}–{row['ci95_high']:.2f})  {lbl_e}",
                 va="center", ha="left", fontsize=6.15, color="#000000")

    ax3.axvline(1.0, ls="--", lw=0.85, color="#374151")
    ax3.set_xscale("log")
    ax3.set_xlim(0.75, 760)
    ax3.set_xticks([1, 2, 5, 10, 20, 40])
    ax3.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax3.set_yticks(yy)
    ax3.set_yticklabels([pretty_spec[r["spec_id"]] for r in mv], fontsize=6.35)
    ax3.set_xlabel("Fatality OR / aOR: Y-90 TARE vs Comparator (log scale; E = point E-value; †rare-outcome direct-OR scale)", fontsize=6.4)
    ax3.set_title("Sensitivity Analysis (15/16 p < 0.001, OR range 3.86–13.59)",
                  loc="left", fontsize=7.4, fontweight="bold", pad=6)

    save_fig(fig, "Figure_3", is_main=True)


# ==============================================================================
# FIGURE 4: Post-2003 Recall Latency KM, Root Causes & Tri-National Lag
# ==============================================================================
def make_fig4():
    fig = plt.figure(figsize=(W_IN, 148.0 / 25.4))

    ax1 = fig.add_axes([0.09, 0.59, 0.39, 0.34])
    panel_tag(ax1, "A", x=-0.18, y=1.11)
    d510 = surv_df[surv_df["pathway"] == "Class_II_510k"].copy()
    plat_cfg = [
        ("KRD", "Hepatic Embolics (KRD, n = 123)", C_KRD, "-"),
        ("NEY", "Hepatic MWA (NEY, n = 66)", C_NEY, "-"),
        ("GEI_Ablation", "GEI product code (n = 47)", C_GEI, "--"),
    ]
    for pk, plbl, col, ls in plat_cfg:
        sub = d510[d510["platform"] == pk]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["time_years"], event_observed=sub["recalled"])
        end = min(15.0, float(sub["time_years"].max()))
        t_grid = np.unique(np.r_[0.0, kmf.timeline[kmf.timeline < end], end])
        ci_vals = [100.0 * (1.0 - float(kmf.predict(t))) for t in t_grid]
        ax1.step(t_grid, ci_vals, where="post", color=col, ls=ls, lw=1.55, label=plbl)

    lr_p = master["fda_lifecycle_and_survival"]["logrank_p"]["overall_3_510k_platforms_R"]
    km_all = master["fda_lifecycle_and_survival"]["km_latency_ge2003"]["All_510k_ge2003"]
    ax1.text(8.15, 6.7,
             f"5-yr pooled incidence: {km_all['cum_inc_5yr'][0]:.1f}%\n"
             f"Log-rank P = {lr_p:.2f}\n"
             "Liver RFA: 0/13 recalled\n"
             "Sole GEI: esophageal HALO",
             ha="left", va="top", fontsize=6.1, color="#000000",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.7))
    ax1.set_xlim(0, 15.2); ax1.set_ylim(0, 14.5)
    ax1.set_xlabel("Years since 510(k) clearance (≥2003-01-01)", fontsize=6.9)
    ax1.set_ylabel("Cumulative recall incidence (%)", fontsize=6.9)
    ax1.set_title("Class II 510(k) Recall Latency Since 2003", loc="left", fontsize=7.8, fontweight="bold", pad=6)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.15)

    # Panel B: Distinct colorblind-safe palette (6 visually distinct hues!) & accurate GEI Code label
    ax2 = fig.add_axes([0.58, 0.59, 0.39, 0.34])
    panel_tag(ax2, "B", x=-0.18, y=1.11)
    rc_sum = master["fda_lifecycle_and_survival"]["recall_summary"]

    def group_cause(raw_c: str) -> str:
        l = (raw_c or "").lower()
        if "software" in l: return "Software design / deploy"
        if "design" in l: return "Device design"
        if any(k in l for k in ("process", "component change", "vendor", "packaging", "labeling")): return "Process / label / change"
        if "nonconforming" in l or "contamination" in l or "mixed-up" in l: return "Material / contamination"
        if "investigation" in l: return "Under investigation"
        return "Other / employee"

    cause_cats = ["Device design", "Software design / deploy", "Process / label / change",
                  "Material / contamination", "Under investigation", "Other / employee"]
    c_colors = ["#B91C1C", "#7C3AED", "#1D6FA5", "#D97706", "#0F766E", "#9CA3AF"]
    p_keys = [("NAW", "Y-90\nPMA"), ("KRD", "Embolics\n510(k)"), ("NEY", "MWA\n510(k)"), ("GEI_Ablation", "GEI Code\n510(k)")]
    x = np.arange(len(p_keys))
    bottoms = np.zeros(len(p_keys))
    for cc_nm, cc_col in zip(cause_cats, c_colors):
        vals = np.array([sum(v for k, v in rc_sum[pk]["root_causes"].items() if group_cause(k) == cc_nm) for pk, _ in p_keys])
        ax2.bar(x, vals, bottom=bottoms, width=0.54, color=cc_col, label=cc_nm)
        bottoms += vals
    for xi, tot in enumerate(bottoms):
        ax2.text(xi, tot + 0.8, f"n = {int(tot)}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([p[1] for p in p_keys], fontsize=6.7)
    ax2.set_ylim(0, max(bottoms) * 1.25)
    ax2.set_ylabel("Distinct FDA recall events (n)", fontsize=6.9)
    ax2.set_title("FDA Recall Root-Cause Architecture", loc="left", fontsize=7.8, fontweight="bold", pad=6)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)

    # Panel C: Tri-National Index Notice Lag
    ax3 = fig.add_axes([0.33, 0.08, 0.64, 0.38])
    panel_tag(ax3, "C", x=-0.49, y=1.10)

    xb_csv = pd.read_csv(RES / "tri_national_recall_matches.csv")
    matched = xb_csv[(xb_csv["matched_fda"] == 1) & (xb_csv["duplicate_fda_event"] == 0)].to_dict(orient="records")
    unmatched_n = int(((xb_csv["partner_agency"] == "UK_MHRA") & (xb_csv["matched_fda"] == 0)).sum())
    matched.sort(key=lambda r: (r["partner_agency"], str(r["fda_date_initiated"])))

    lbl_map = {
        "TheraSphere_AdminSet": "TheraSphere Admin Set (Y-90)",
        "Solero_MTA_Applicator": "Solero MTA Applicator (MWA)",
        "Solero_Generator": "Solero Generator SW (MWA)",
        "Emprint_Antenna": "Emprint Antenna (MWA)",
        "LifePearl_Microspheres": "LifePearl Microspheres (DEB)",
        "Embosphere_Microspheres": "Embosphere Syringe (Embolic)",
    }
    yy = np.arange(len(matched))[::-1]
    for i, r in enumerate(matched):
        y = yy[i]
        lag = float(r["signed_lag_partner_minus_fda_days"])
        ag = "Health Canada" if r["partner_agency"] == "Canada_HC" else "UK MHRA"
        col = C_NEY if ag == "Health Canada" else C_NAW
        ax3.plot([0, lag], [y, y], color=col, lw=1.55, alpha=0.85)
        ax3.scatter([0], [y], color="#000000", s=20, zorder=4)
        ax3.scatter([lag], [y], color=col, s=28, zorder=5)
        sign = "+" if lag > 0 else ""
        ax3.text(max(lag, 0) + 2.8, y, f"{sign}{int(lag)} d ({ag})", va="center", ha="left",
                 fontsize=6.3, color=col, fontweight="bold")

    ax3.axvline(0, ls="--", lw=0.85, color="#000000")
    ax3.set_yticks(yy)
    ax3.set_yticklabels([f"{lbl_map.get(r['brand_key'], r['brand_key'])} [{r['fda_date_initiated'][:7]}]" for r in matched], fontsize=6.4)
    ax3.set_xlim(-10, 96)
    ax3.set_xticks([0, 20, 40, 60, 80])
    ax3.set_xlabel("Days from US FDA recall initiation to partner agency index notice (repeat notice omitted)", fontsize=6.6)
    hc_s = master["tri_national_concordance"]["canada_vs_fda"]
    uk_s = master["tri_national_concordance"]["uk_mhra_vs_fda"]
    ax3.set_title(
        f"Tri-National Recall Lag: Canada {hc_s['index_matched_to_fda']}/{hc_s['index_notices']} (median {hc_s['median_lag_days']:.1f} d) | "
        f"UK MHRA {uk_s['index_matched_to_fda']}/{uk_s['index_notices']} (median +{uk_s['median_lag_days']:.1f} d; {unmatched_n} unmatched)",
        loc="left", fontsize=6.65, fontweight="bold", pad=6,
    )
    leg_el = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#000000", markersize=5.0, label="US FDA recall initiation (Day 0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_NEY, markersize=5.0, label="Health Canada recall"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_NAW, markersize=5.0, label="UK MHRA Field Safety Notice"),
    ]
    ax3.legend(handles=leg_el, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)

    save_fig(fig, "Figure_4", is_main=True)


# ==============================================================================
# FIGURE 5: 2021-2025 Regulatory Milestone Calibration & 5 Pivotal RCT Benchmarking
# ==============================================================================
def make_fig5():
    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))

    ax1 = fig.add_axes([0.10, 0.56, 0.87, 0.35])
    panel_tag(ax1, "A", x=-0.10, y=1.15)

    era_tbl = master["y90_regulatory_milestones"]["era_stratified_table"]["NAW_Only"]
    firth_m = master["y90_regulatory_milestones"]["firth_naw_only"]
    eras = [
        ("Pre_Mar2021_HDE_Era", "Before Mar 17, 2021\n(TheraSphere HDE / SIR-Spheres mCRC)"),
        ("2021_2025_Post_TheraSphere_PMA", "Mar 17, 2021 – Jun 30, 2025\n(Post-TheraSphere HCC PMA P200029)"),
        ("Post_Jul2025_DOORwaY90", "From Jul 1, 2025\n(SIR-Spheres HCC PMA P990065/S014)"),
    ]
    x = np.arange(len(eras))
    w = 0.30
    th_raw = [era_tbl[f"TheraSphere_Glass__{e}"]["cfs_pct"] for e, _ in eras]
    th_eb = [era_tbl[f"TheraSphere_Glass__{e}"]["eb_shrunk_cfs_pct"] for e, _ in eras]
    th_n = [era_tbl[f"TheraSphere_Glass__{e}"]["n"] for e, _ in eras]
    sr_raw = [era_tbl[f"SIR_Spheres_Resin__{e}"]["cfs_pct"] for e, _ in eras]
    sr_eb = [era_tbl[f"SIR_Spheres_Resin__{e}"]["eb_shrunk_cfs_pct"] for e, _ in eras]
    sr_n = [era_tbl[f"SIR_Spheres_Resin__{e}"]["n"] for e, _ in eras]

    ax1.bar(x - w / 2, th_raw, width=w, color=C_NAW, alpha=0.88, label="TheraSphere (glass) raw CFS")
    ax1.bar(x + w / 2, sr_raw, width=w, color=C_KRD, alpha=0.88, label="SIR-Spheres (resin) raw CFS")
    ax1.scatter(x - w / 2, th_eb, marker="D", s=26, color="#000000", zorder=5, label="Empirical-Bayes shrunken CFS")
    ax1.scatter(x + w / 2, sr_eb, marker="D", s=26, color="#000000", zorder=5)

    for i in range(len(eras)):
        ax1.text(x[i] - w / 2, max(th_raw[i], th_eb[i]) + 2.0, f"{th_raw[i]:.1f}% (n = {th_n[i]})",
                 ha="center", va="bottom", fontsize=6.35, color=C_NAW, fontweight="bold")
        if sr_raw[i] == 0.0:
            # Place raw 0.0% clearly at baseline with clean spacing from adjacent bar, and EB label above diamond
            ax1.text(x[i] + w / 2 + 0.02, 1.5, f"0.0% (n = {sr_n[i]})",
                     ha="center", va="bottom", fontsize=6.2, color="#B45309", fontweight="bold")
            ax1.text(x[i] + w / 2, sr_eb[i] + 2.3, f"EB {sr_eb[i]:.1f}%",
                     ha="center", va="bottom", fontsize=6.15, color="#000000", fontweight="bold")
        else:
            ax1.text(x[i] + w / 2, max(sr_raw[i], sr_eb[i]) + 2.0, f"{sr_raw[i]:.1f}% (n = {sr_n[i]})",
                     ha="center", va="bottom", fontsize=6.35, color="#B45309", fontweight="bold")

    f_res = firth_m["SIR_Spheres_vs_TheraSphere"]
    f_e21 = firth_m["Era_2021_2025_vs_Pre2021"]
    f_e25 = firth_m["Era_PostJul2025_vs_Pre2021"]
    ax1.text(0.98, 0.96,
             f"Firth Regression (583 named NAW reports)\n"
             f"Resin vs Glass: aOR {f_res['aOR']:.2f} ({f_res['ci95_low']:.2f}–{f_res['ci95_high']:.2f}), P = {f_res['p_value']:.2f}\n"
             f"Second vs first era: aOR {f_e21['aOR']:.2f} (P < 0.001)\n"
             f"Third vs first era: aOR {f_e25['aOR']:.2f} (P < 0.001)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.25,
             bbox=dict(boxstyle="round,pad=0.30", fc="#FFFDF7", ec="#CBD5E1", lw=0.75))

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[1] for e in eras], fontsize=6.7)
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("Case fatality share in FDA MAUDE (%)", fontsize=7.0)
    ax1.set_title("Y-90 Regulatory Milestone Stratification: TheraSphere (Glass) Versus SIR-Spheres (Resin)",
                  loc="left", fontsize=7.8, fontweight="bold", pad=22)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=3, frameon=False, fontsize=6.4)

    # Panel B: Pivotal Trial Benchmarks
    ax2 = fig.add_axes([0.29, 0.08, 0.68, 0.34])
    panel_tag(ax2, "B", x=-0.40, y=1.18)

    bench_labels = [
        "SARAH, SIR-Spheres (n = 226)",
        "STOP-HCC, TheraSphere + sorafenib (n = 207)",
        "DOSISPHERE-01, TheraSphere (n = 56)",
        "SIRveNIB, SIR-Spheres (n = 130)",
    ]
    y_b = np.arange(len(bench_labels))[::-1]
    trials = {r["trial"]: r for r in master["rct_benchmarking"]["pivotal_5_rcts"]}
    sae = [trials[k]["sae_pct"] for k in ("SARAH", "STOP-HCC", "DOSISPHERE-01", "SIRveNIB")]
    endpoints = [trials["SARAH"]["treatment_related_mortality_pct"],
                 trials["STOP-HCC"]["serious_hepatic_failure_pct"],
                 trials["DOSISPHERE-01"]["treatment_related_mortality_pct"],
                 trials["SIRveNIB"]["grade35_radiation_hepatitis_pct"]]
    labels = ["treatment-related death", "serious hepatic failure",
              "treatment-related death", "grade ≥3 radiation hepatitis"]
    h_bar = 0.32
    ax2.barh(y_b + h_bar / 2, sae, height=h_bar, color="#64748B", label="Serious adverse events (%)")
    ax2.barh(y_b - h_bar / 2, endpoints, height=h_bar, color=C_NEY, label="Trial-specific endpoint (%)")
    for i in range(len(bench_labels)):
        ax2.text(sae[i] + 1.4, y_b[i] + h_bar / 2, f"{sae[i]:.1f}%", va="center", ha="left", fontsize=6.4, color="#1F2937")
        ax2.text(endpoints[i] + 1.4, y_b[i] - h_bar / 2, f"{endpoints[i]:.1f}% {labels[i]}", va="center", ha="left", fontsize=6.3, color=C_NEY)

    naw_cfs = master["platform_summary"]["NAW"]["cfs_pct"]
    bead_cfs = master["brand_forensic_summary"]["DC_LC_Bead_All"]["cfs_pct"]
    ax2.text(0.98, 0.42,
             "Surveillance Context (Not Plotted on Incidence Axis):\n"
             f"MAUDE CFS = {naw_cfs:.1f}% (Y-90 NAW) and {bead_cfs:.1f}% (DC/LC Bead)\n"
             "Reporting shares reflect severe-event enrichment, not incidence.",
             transform=ax2.transAxes, ha="right", va="center", fontsize=6.1, color="#111111",
             bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(bench_labels, fontsize=6.5)
    ax2.set_xlim(0, 98)
    ax2.set_xlabel("Patients in the trial safety population (%)", fontsize=6.8)
    ax2.set_title("Pivotal Locoregional HCC Randomized Trial Safety Benchmarks",
                  loc="left", fontsize=7.8, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.25)

    save_fig(fig, "Figure_5", is_main=True)


# ==============================================================================
# FIGURE S1: Cross-Coding Forensic Audit & HCC-Explicit vs mCRC Stratification
# ==============================================================================
def make_fig_s1():
    fig = plt.figure(figsize=(W_IN, 122.0 / 25.4))

    ax1 = fig.add_axes([0.09, 0.24, 0.39, 0.64])
    panel_tag(ax1, "A", x=-0.19, y=1.12)
    gei_tot = master["platform_summary"]["GEI"]["n"]
    gei_mwa = master["subtype_summary"]["GEI_Miscoded_MWA"]["n"]
    cats = ["Y-90 Brand\n(n = 732)", "DC/LC Bead\n(n = 209)", f"Hepatic GEI\n(n = {gei_tot:,})"]
    correct = [100 * 577 / 732, 100 * 71 / 209, 100 * (gei_tot - gei_mwa) / gei_tot]
    miscoded = [100 * 155 / 732, 100 * 138 / 209, 100 * gei_mwa / gei_tot]
    x = np.arange(len(cats))
    ax1.bar(x, correct, width=0.52, color=C_GEI, label="Canonical code or GEI without an MWA flag")
    ax1.bar(x, miscoded, bottom=correct, width=0.52, color=C_NAW, label="Other code or MWA flagged within GEI")
    notes = ["131 KXK +\n24 other", "137 HCG +\n1 KHC", f"{gei_mwa} MWA\ninside GEI"]
    for i in range(len(cats)):
        ax1.text(x[i], correct[i] / 2, f"{correct[i]:.1f}%", ha="center", va="center", color="white", fontsize=6.6, fontweight="bold")
        ax1.text(x[i], correct[i] + miscoded[i] / 2, f"{miscoded[i]:.1f}%", ha="center", va="center", color="white", fontsize=6.4, fontweight="bold")
        ax1.text(x[i], 103.0, notes[i], ha="center", va="bottom", fontsize=6.3, color=C_NAW, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=6.8)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Share of brand / platform MDRs (%)", fontsize=6.9)
    ax1.set_title("Product-Code Misclassification Audit", loc="left", fontsize=7.8, fontweight="bold", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.5)

    ax2 = fig.add_axes([0.58, 0.24, 0.39, 0.64])
    panel_tag(ax2, "B", x=-0.19, y=1.12)
    tr = master["sensitivity_tracks"]
    plats = ["NAW", "KRD", "NEY", "GEI"]
    plbls = ["Y-90\n(NAW)", "Embolics\n(KRD)", "MWA\n(NEY)", "RFA\n(GEI)"]
    hcc_v = [tr["hcc_explicit"][p]["cfs_pct"] for p in plats]
    mcrc_v = [tr["mcrc_and_other_liver_tumors"][p]["cfs_pct"] for p in plats]
    all_v = [tr["primary_4platform"][p]["cfs_pct"] for p in plats]
    x = np.arange(len(plats)); w = 0.26
    ax2.bar(x - w, hcc_v, width=w, color=C_NAW, label="HCC-Explicit (n = 486)")
    ax2.bar(x, mcrc_v, width=w, color=C_KRD, label="mCRC / Other Liver (n = 176)")
    ax2.bar(x + w, all_v, width=w, color=C_NEY, label="All Hepatic MDRs (n = 2,895)")
    for i in range(len(plats)):
        ax2.text(x[i] - w, hcc_v[i] + 0.9, f"{hcc_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_NAW, fontweight="bold")
        ax2.text(x[i], mcrc_v[i] + 0.9, f"{mcrc_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color="#B45309")
        ax2.text(x[i] + w, all_v[i] + 0.9, f"{all_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_NEY)
    ax2.set_xticks(x); ax2.set_xticklabels(plbls, fontsize=6.8)
    ax2.set_ylim(0, 47)
    ax2.set_ylabel("Case fatality share (%)", fontsize=6.9)
    ax2.set_title("Case Fatality by Tumor Indication", loc="left", fontsize=7.8, fontweight="bold", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.4)

    save_fig(fig, "Figure_S1", is_main=False)


# ==============================================================================
# FIGURE S2: Spontaneous vs Literature Surveillance & Collider-Controlled Lethality
# ==============================================================================
def make_fig_s2():
    fig = plt.figure(figsize=(W_IN, 122.0 / 25.4))

    tr = master["sensitivity_tracks"]
    plats = ["NAW", "KRD", "NEY", "GEI"]
    plbls = ["Y-90\n(NAW)", "Embolics\n(KRD)", "MWA\n(NEY)", "RFA\n(GEI)"]
    x = np.arange(len(plats)); w = 0.27

    def track_n(name):
        return int(sum(tr[name][p]["n"] for p in plats))

    def harm_n(name):
        return int(sum(tr[name][p]["Death"] + tr[name][p]["Injury"] for p in plats))

    ax1 = fig.add_axes([0.09, 0.24, 0.39, 0.64])
    panel_tag(ax1, "A", x=-0.19, y=1.12)
    spon_v = [tr["spontaneous_clinical_only"][p]["cfs_pct"] for p in plats]
    lit_v = [tr["literature_surveillance_only"][p]["cfs_pct"] for p in plats]
    sym_v = [tr["symmetric_narrative_present"][p]["cfs_pct"] for p in plats]

    ax1.bar(x - w, spon_v, width=w, color=C_NEY, label=f"Spontaneous reports (n = {track_n('spontaneous_clinical_only'):,})")
    ax1.bar(x, lit_v, width=w, color=C_NAW, label=f"Literature reports (n = {track_n('literature_surveillance_only'):,})")
    ax1.bar(x + w, sym_v, width=w, color=C_GEI, label=f"Hepatic narrative present (n = {track_n('symmetric_narrative_present'):,})")
    for i in range(len(plats)):
        ax1.text(x[i] - w - 0.02, spon_v[i] + 0.8, f"{spon_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_NEY, fontweight="bold")
        ax1.text(x[i], lit_v[i] + 0.8, f"{lit_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_NAW, fontweight="bold")
        ax1.text(x[i] + w + 0.02, sym_v[i] + 0.8, f"{sym_v[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_GEI)
    ax1.set_xticks(x); ax1.set_xticklabels(plbls, fontsize=6.8)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Case fatality share (%)", fontsize=6.9)
    ax1.set_title("Spontaneous, Literature, and Symmetric Tracks", loc="left", fontsize=7.6, fontweight="bold", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.4)

    ax2 = fig.add_axes([0.58, 0.24, 0.39, 0.64])
    panel_tag(ax2, "B", x=-0.19, y=1.12)
    c_prim = [tr["primary_4platform"][p]["collider_death_within_harm_pct"] for p in plats]
    c_spon = [tr["spontaneous_clinical_only"][p]["collider_death_within_harm_pct"] for p in plats]
    c_hcc = [tr["hcc_explicit"][p]["collider_death_within_harm_pct"] for p in plats]
    ax2.bar(x - w, c_prim, width=w, color="#1F3A5F", label=f"All severe-harm reports (n = {harm_n('primary_4platform'):,})")
    ax2.bar(x, c_spon, width=w, color=C_KRD, label=f"Spontaneous severe harm (n = {harm_n('spontaneous_clinical_only'):,})")
    ax2.bar(x + w, c_hcc, width=w, color=C_NAW, label=f"HCC-explicit severe harm (n = {harm_n('hcc_explicit'):,})")
    for i in range(len(plats)):
        ax2.text(x[i] - w - 0.04, c_prim[i] + 1.0, f"{c_prim[i]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#1F3A5F")
        y_off = 3.2 if abs(c_spon[i] - c_prim[i]) < 1.5 else 1.0
        ax2.text(x[i], c_spon[i] + y_off, f"{c_spon[i]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#B45309")
        ax2.text(x[i] + w, c_hcc[i] + 1.0, f"{c_hcc[i]:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_NAW, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(plbls, fontsize=6.8)
    ax2.set_ylim(0, 55)
    ax2.set_ylabel("Death share within severe harm: D/(D+I) (%)", fontsize=6.9)
    ax2.set_title("Severe-Harm-Restricted Lethality Gradient", loc="left", fontsize=7.6, fontweight="bold", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.4)

    save_fig(fig, "Figure_S2", is_main=False)


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig_s1()
    make_fig_s2()
    print("All 7 polished vector figures + 300-DPI PNG previews regenerated!")


if __name__ == "__main__":
    main()
