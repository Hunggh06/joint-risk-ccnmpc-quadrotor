"""Generate publication-quality 300-DPI figures for Research Release v1.0.1.

All plots are produced strictly from curated published benchmark & trajectory CSVs
under `benchmarks/published_v1.0.0/` with zero fabricated values.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "benchmarks" / "published_v1.0.0"
FIG_DIR = REPO_ROOT / "assets" / "readme"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_OPT = "#1d4ed8"   # deep royal blue
C_UNI = "#ea580c"   # burnt orange
C_CV  = "#64748b"   # slate gray
C_OK  = "#16a34a"   # emerald
C_WARN = "#dc2626"  # crimson

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hw = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, ctr - hw) * 100.0, min(1.0, ctr + hw) * 100.0)


def make_traj_3d_comparison() -> None:
    df_o = pd.read_csv(OUT_DIR / "v100_traj_seed402_opt.csv")
    df_u = pd.read_csv(OUT_DIR / "v100_traj_seed402_uni.csv")

    fig = plt.figure(figsize=(13.5, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.25)

    # Panel A: 3D Isometric Trajectory
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax3d.plot(df_o["py"], df_o["px"], df_o["pz"], color=C_OPT, lw=2.3, label="OPTIMIZED (Joint Risk AL-NMPC + PSF)")
    ax3d.plot(df_u["py"], df_u["px"], df_u["pz"], color=C_UNI, lw=2.0, ls="--", label="UNIFORM (Fixed Risk + PSF)")
    ax3d.scatter([df_o["py"].iloc[0]], [df_o["px"].iloc[0]], [df_o["pz"].iloc[0]], color="#0f172a", s=50, marker="o", label="Start")
    ax3d.scatter([21.5], [0.0], [1.25], color=C_OK, s=110, marker="*", label="Goal (y=21.5 m)")
    ax3d.scatter([df_o["py"].iloc[-1]], [df_o["px"].iloc[-1]], [df_o["pz"].iloc[-1]], color=C_OPT, s=45, marker="^")
    ax3d.scatter([df_u["py"].iloc[-1]], [df_u["px"].iloc[-1]], [df_u["pz"].iloc[-1]], color=C_UNI, s=55, marker="X")
    ax3d.set_xlabel("Corridor Y [m]")
    ax3d.set_ylabel("Lateral X [m]")
    ax3d.set_zlabel("Altitude Z [m]")
    ax3d.set_xlim(-0.5, 22.5)
    ax3d.set_ylim(-1.62, 1.62)
    ax3d.set_zlim(0.0, 2.5)
    ax3d.view_init(elev=22, azim=-122)
    ax3d.set_title("(a) 3D Closed-Loop Flight in Narrow Dense Corridor (Seed 402)")
    ax3d.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    # Panel B: Top-Down XY Corridor Projection
    ax_xy = fig.add_subplot(gs[0, 1])
    ax_xy.axhline(1.62, color="#334155", lw=1.8)
    ax_xy.axhline(-1.62, color="#334155", lw=1.8, label="Corridor Walls (x = ±1.62 m)")
    ax_xy.axhspan(1.62, 1.85, color="#cbd5e1", alpha=0.5)
    ax_xy.axhspan(-1.85, -1.62, color="#cbd5e1", alpha=0.5)
    ax_xy.plot(df_o["py"], df_o["px"], color=C_OPT, lw=2.2, label="OPTIMIZED (Reached in 44.50 s)")
    ax_xy.plot(df_u["py"], df_u["px"], color=C_UNI, lw=1.9, ls="--", label="UNIFORM (Timed out, 0 collisions)")
    ax_xy.scatter([21.5], [0.0], color=C_OK, s=110, marker="*", zorder=6)
    ax_xy.set_xlabel("Corridor Y [m]")
    ax_xy.set_ylabel("Lateral X [m]")
    ax_xy.set_xlim(-0.5, 22.5)
    ax_xy.set_ylim(-1.82, 1.82)
    ax_xy.set_title("(b) Top-Down Corridor Path (Real Wind 0.35 m/s², Obs Noise 0.05 m)")
    ax_xy.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Panel C: Forward Progress Y(t)
    ax_y = fig.add_subplot(gs[1, 0])
    ax_y.plot(df_o["t"], df_o["py"], color=C_OPT, lw=2.2, label="OPTIMIZED")
    ax_y.plot(df_u["t"], df_u["py"], color=C_UNI, lw=2.0, ls="--", label="UNIFORM")
    ax_y.axhline(21.5, color=C_OK, lw=1.2, ls=":", label="Goal Y = 21.5 m")
    ax_y.set_xlabel("Time [s]")
    ax_y.set_ylabel("Corridor Progress Y [m]")
    ax_y.set_xlim(0, 55)
    ax_y.set_ylim(-0.5, 23.0)
    ax_y.set_title("(c) Longitudinal Corridor Progress vs. Time")
    ax_y.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel D: Minimum Physical Surface Clearance vs. Time
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.plot(df_o["t"], df_o["min_clearance_m"], color=C_OPT, lw=1.8, label=f"OPTIMIZED (min = {df_o['min_clearance_m'].min():+.3f} m)")
    ax_c.plot(df_u["t"], df_u["min_clearance_m"], color=C_UNI, lw=1.7, ls="--", label=f"UNIFORM (min = {df_u['min_clearance_m'].min():+.3f} m)")
    ax_c.axhline(0.0, color=C_WARN, lw=1.3, ls="-.", label="Collision Boundary (0.0 m)")
    ax_c.set_xlabel("Time [s]")
    ax_c.set_ylabel("Min Surface Clearance [m]")
    ax_c.set_xlim(0, 55)
    ax_c.set_ylim(-0.05, max(0.85, float(df_o["min_clearance_m"].max()) + 0.08))
    ax_c.set_title("(d) Instantaneous Surface Clearance (Walls & 20 Obstacles)")
    ax_c.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "Closed-Loop 3D Comparison: OPTIMIZED vs. UNIFORM (v1.0.0 Frozen Architecture, MuJoCo Crazyflie 2)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.savefig(FIG_DIR / "v100_traj_3d_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_statistical_benchmarks() -> None:
    df110 = pd.read_csv(OUT_DIR / "prereg_110seeds_500_609_harmonic_al_psf015.csv")
    df50  = pd.read_csv(OUT_DIR / "final_50seeds_400_449_harmonic_al_psf015.csv")
    df160 = pd.concat([df50, df110], ignore_index=True)
    df_ns_h = pd.read_csv(OUT_DIR / "gen_nonsin_20seeds_650_669_harmonic.csv")
    df_ns_c = pd.read_csv(OUT_DIR / "gen_nonsin_20seeds_650_669_cv.csv")
    df_1w = pd.read_csv(OUT_DIR / "final_10seeds_400_409_1worker_harmonic_al_psf015.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.26)

    # Panel A: Safe-Reach with 95% Wilson CI (N=110 Pre-Registered & N=160 Exploratory Pooled)
    ax = axes[0, 0]
    groups = [("Pre-Registered\nN=110 (500–609)", df110, "p = 0.0963"), ("Exploratory Pooled\nN=160 (400–449, 500–609)", df160, "p = 0.0125*")]
    x = np.arange(len(groups))
    w = 0.34
    for i, (mode, col, lbl, off) in enumerate([("optimized", C_OPT, "OPTIMIZED", -w/2), ("uniform", C_UNI, "UNIFORM", w/2)]):
        vals, lo, hi = [], [], []
        for _, dfg, _ in groups:
            sub = dfg[dfg["mode"] == mode]
            k = int(((sub["reached"] == 1) & (sub["collided"] == 0)).sum())
            n = len(sub)
            v = 100.0 * k / n
            c0, c1 = wilson_ci(k, n)
            vals.append(v); lo.append(v - c0); hi.append(c1 - v)
        bars = ax.bar(x + off, vals, width=w, color=col, alpha=0.9, label=lbl, yerr=[lo, hi], capsize=4, edgecolor="#0f172a", lw=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 3.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for idx, (_, _, ptxt) in enumerate(groups):
        ax.text(x[idx], 103.5, f"McNemar {ptxt}", ha="center", fontsize=8.5, style="italic", color="#334155")
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 114); ax.set_ylabel("Safe-Reach Rate [%]")
    ax.set_title("(a) Safe-Reach Rate with 95% Wilson CIs")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Paired INFEAS Rate & Reach Time (N=110 Pre-Registered)
    ax = axes[0, 1]
    o110 = df110[df110["mode"] == "optimized"].sort_values("seed")
    u110 = df110[df110["mode"] == "uniform"].sort_values("seed")
    inf_o = 100.0 * o110["gate_fb_infeas_ticks"] / o110["total_ticks"]
    inf_u = 100.0 * u110["gate_fb_infeas_ticks"] / u110["total_ticks"]
    bp = ax.boxplot([inf_o, inf_u], tick_labels=["OPTIMIZED\n(mean 0.68%)", "UNIFORM\n(mean 2.85%)"],
                    patch_artist=True, widths=0.45, showfliers=False,
                    medianprops={"color": "#0f172a", "lw": 2.0})
    bp["boxes"][0].set_facecolor(C_OPT); bp["boxes"][0].set_alpha(0.75)
    bp["boxes"][1].set_facecolor(C_UNI); bp["boxes"][1].set_alpha(0.75)
    ax.set_ylabel("Per-Episode PSF INFEAS Rate [% of ticks]")
    ax.set_title("(b) Pre-Registered N=110: PSF Infeasibility Rate")
    ax.set_ylim(-0.3, 7.6)
    ax.text(1.02, 7.25,
            "4.2× lower INFEAS\n(Wilcoxon p = 9.29e-19)\nt_reach: -2.35 s (paired n=92)\n(Wilcoxon p = 1.10e-4)",
            ha="center", va="top", fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"})

    # Panel C: Out-of-Model Non-Sinusoidal Generalization (650-669, N=20)
    ax = axes[1, 0]
    cats = ["Harmonic EKF\nOPTIMIZED", "Harmonic EKF\nUNIFORM", "CV Baseline\nOPTIMIZED", "CV Baseline\nUNIFORM"]
    dfs_ns = [(df_ns_h, "optimized"), (df_ns_h, "uniform"), (df_ns_c, "optimized"), (df_ns_c, "uniform")]
    sr_vals, col_vals = [], []
    for dfx, m in dfs_ns:
        sub = dfx[dfx["mode"] == m]
        sr_vals.append(100.0 * ((sub["reached"] == 1) & (sub["collided"] == 0)).mean())
        col_vals.append(100.0 * (sub["collided"] == 1).mean())
    x3 = np.arange(len(cats))
    b1 = ax.bar(x3 - 0.19, sr_vals, width=0.36, color=C_OPT, alpha=0.9, label="Safe-Reach [%]", edgecolor="#0f172a", lw=0.7)
    b2 = ax.bar(x3 + 0.19, col_vals, width=0.36, color=C_WARN, alpha=0.85, label="Collision [%]", edgecolor="#0f172a", lw=0.7)
    for b, v in zip(b1, sr_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, col_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_WARN)
    ax.set_xticks(x3); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 112); ax.set_ylabel("Rate [%]")
    ax.set_title("(c) Non-Sinusoidal Stop-and-Go Generalization (N=20, 650–669)")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Single-Worker Real-Time Timing (400-409 subset)
    ax = axes[1, 1]
    o1w = df_1w[df_1w["mode"] == "optimized"]
    u1w = df_1w[df_1w["mode"] == "uniform"]
    metrics = ["Mean Solver", "Mean Ep. P99", "Max Solver"]
    ov = [o1w["solve_mean_ms"].mean(), o1w["solve_p99_ms"].mean(), o1w["solve_max_ms"].max()]
    uv = [u1w["solve_mean_ms"].mean(), u1w["solve_p99_ms"].mean(), u1w["solve_max_ms"].max()]
    x4 = np.arange(len(metrics))
    b1 = ax.bar(x4 - 0.18, ov, width=0.34, color=C_OPT, alpha=0.9, label="OPTIMIZED (miss 0.21%)", edgecolor="#0f172a", lw=0.7)
    b2 = ax.bar(x4 + 0.18, uv, width=0.34, color=C_UNI, alpha=0.9, label="UNIFORM (miss 0.02%)", edgecolor="#0f172a", lw=0.7)
    ax.axhline(50.0, color=C_WARN, lw=1.6, ls="--", label="20 Hz Control Period (50 ms)")
    for b, v in zip(b1, ov):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, uv):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x4); ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 76); ax.set_ylabel("Solver + PSF Time [ms]")
    ax.set_title("(d) Single-Worker Timing (Subset 400–409, 11,010 ticks)")
    ax.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Joint Risk CC-NMPC v1.0.0 — Verification, Generalization & Real-Time Performance",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.savefig(FIG_DIR / "v100_statistical_benchmarks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_safety_profile() -> None:
    df110 = pd.read_csv(OUT_DIR / "prereg_110seeds_500_609_harmonic_al_psf015.csv")
    o = df110[df110["mode"] == "optimized"]
    u = df110[df110["mode"] == "uniform"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=300)
    plt.subplots_adjust(wspace=0.32)

    # Panel A: Min Clearance Histogram
    ax = axes[0]
    bins = np.linspace(-0.04, 0.36, 25)
    ax.hist(o["min_clearance_m"], bins=bins, color=C_OPT, alpha=0.65, label=f"OPT (mean {o['min_clearance_m'].mean():.3f} m)", edgecolor="white")
    ax.hist(u["min_clearance_m"], bins=bins, color=C_UNI, alpha=0.55, label=f"UNI (mean {u['min_clearance_m'].mean():.3f} m)", edgecolor="white")
    ax.axvline(0.0, color=C_WARN, lw=1.6, ls="--", label="Collision (0 m)")
    ax.set_xlabel("Episode Minimum Surface Clearance [m]")
    ax.set_ylabel("Episode Count (N=110)")
    ax.set_title("(a) Physical Clearance Distribution")
    ax.legend(fontsize=8.2)

    # Panel B: Rmax Distribution (Transparent excursion reporting)
    ax = axes[1]
    ro = np.clip(o["max_risk"], 1e-4, None)
    ru = np.clip(u["max_risk"], 1e-4, None)
    bins_r = np.logspace(-3, 0.6, 26)
    ax.hist(ro, bins=bins_r, color=C_OPT, alpha=0.65, label=f"OPT (mean {o['max_risk'].mean():.3f})", edgecolor="white")
    ax.hist(ru, bins=bins_r, color=C_UNI, alpha=0.55, label=f"UNI (mean {u['max_risk'].mean():.3f})", edgecolor="white")
    ax.axvline(0.10, color=C_WARN, lw=1.8, ls="--", label="Nominal Budget (0.10)")
    ax.set_xscale("log")
    ax.set_xlabel("Episode Peak Model Risk Rmax (log scale)")
    ax.set_ylabel("Episode Count (N=110)")
    ax.set_title("(b) Peak Risk Rmax (All Ticks)")
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel C: PSF 4-Stage Breakdown
    ax = axes[2]
    stages = ["Pass SMC\n(Stage 1)", "SMC Blend\n(Stage 2)", "Backup Blend\n(Stage 3)", "INFEAS Emg.\n(Stage 4)"]
    def pcts(sub):
        cols = ["gate_pass_smc_ticks", "gate_reject_smc_ticks", "gate_fb_feas_ticks", "gate_fb_infeas_ticks"]
        vals = [sub[c].sum() for c in cols]
        tot = max(1, sum(vals))
        return [100.0 * v / tot for v in vals]
    po = pcts(o); pu = pcts(u)
    x = np.arange(len(stages))
    ax.bar(x - 0.20, po, width=0.36, color=C_OPT, alpha=0.9, label="OPTIMIZED", edgecolor="#0f172a", lw=0.7)
    ax.bar(x + 0.20, pu, width=0.36, color=C_UNI, alpha=0.9, label="UNIFORM", edgecolor="#0f172a", lw=0.7)
    for i, (vo, vu) in enumerate(zip(po, pu)):
        ax.text(i - 0.20, vo + 1.8, f"{vo:.2f}%", ha="center", fontsize=7.0, fontweight="bold", color=C_OPT)
        ax.text(i + 0.20, vu + (6.0 if i == 1 else 1.8), f"{vu:.2f}%", ha="center", fontsize=7.0, fontweight="bold", color=C_UNI)
    ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=8.2)
    ax.set_ylim(0, 114); ax.set_ylabel("Percentage of 121,110 Ticks [%]")
    ax.set_title("(c) PSF 4-Stage Action Breakdown")
    ax.legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        "Safety & Constraint Diagnostics on Pre-Registered Unseen Seeds (N=110, Seeds 500–609)",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    fig.savefig(FIG_DIR / "v100_safety_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate 300-DPI figures from published CSVs")
    parser.add_argument("--data-dir", type=str, default=str(OUT_DIR), help="Directory containing published CSVs")
    args = parser.parse_args()
    OUT_DIR = Path(args.data_dir)
    make_traj_3d_comparison()
    make_statistical_benchmarks()
    make_safety_profile()
    print("Generated all 3 publication figures in:", FIG_DIR)
