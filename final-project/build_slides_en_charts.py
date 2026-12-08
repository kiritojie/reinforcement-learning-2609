#!/usr/bin/env python3
"""Generate 100% English, white-base + light-blue palette charts for docs/PRESENTATION.pptx.

Reads strictly from verified CSVs in output/analysis/, output/evaluation/,
output/failure_analysis/, docs/, and output/dqn/*/evaluation.csv.
Writes 11 high-DPI PNGs to output/slides_en_charts/.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "slides_en_charts"

# Unified light-blue & analogous cool palette
SKY = "#38BDF8"
CERULEAN = "#0284C7"
ROYAL = "#2563EB"
NAVY = "#1E3A5F"
TEAL = "#0891B2"
INDIGO = "#4F46E5"
PALE_BLUE = "#BAE6FD"
SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
CORAL = "#E11D48"
SOFT_CORAL = "#FB7185"
AMBER = "#D97706"

plt.rcParams.update(
    {
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": NAVY,
        "font.size": 10.5,
    }
)

STITCHED_LINEAGE = {
    1: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed1",
        "dqn_v15_resume_2500k_seed1",
    ],
    2: ["dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed2"],
    3: ["dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3"],
    4: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed4",
        "dqn_v15_resume_2500k_seed4",
        "dqn_v16_resume_3m_seed4",
    ],
    5: ["dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed5"],
    6: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed6",
        "dqn_v15_resume_2500k_seed6",
    ],
    7: ["dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed7"],
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def savefig(name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close()


def _clean_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45, color="#CBD5E1")


def chart_01_hyperparam_sweeps() -> None:
    rows = read_csv(ROOT / "output" / "analysis" / "table_hyperparam_sweeps.csv")
    specs = [
        ("V7", "V7: Early ε Decay End (1M)", "ε Decay End (frames)", ["250000", "500000"], ["250k", "500k"]),
        ("V10", "V10: Replay Capacity (1M)", "Replay Buffer (decisions)", ["25000", "100000"], ["25k", "100k"]),
        ("V11", "V11: Replay Capacity (1.5M)", "Replay Buffer (decisions)", ["50000", "100000"], ["50k", "100k"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), sharey=True)
    for ax, (ver, title, xlabel, levels, xlabels) in zip(axes, specs):
        sub = [r for r in rows if r["experiment_version"] == ver]
        means, stds = [], []
        for lv in levels:
            hit = next(r for r in sub if r["level"] == lv)
            means.append(float(hit["mean_best_distance"]))
            stds.append(float(hit["std_best_distance"]))
        colors = [SKY, ROYAL] if ver != "V7" else [CERULEAN, ROYAL]
        x = np.arange(len(levels))
        bars = ax.bar(x, means, width=0.52, yerr=stds, capsize=5, color=colors, edgecolor=NAVY, linewidth=0.6)
        ax.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.2, alpha=0.8)
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + 2.2,
                f"{m:.1f}m",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color=NAVY,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_ylim(0, 122)
        _clean_ax(ax)
    axes[0].set_ylabel("Mean Best Eval Distance (m)", fontsize=11)
    savefig("en_hyperparam_sweeps.png")


def chart_02_v4_algo_reward() -> None:
    rows = read_csv(ROOT / "output" / "analysis" / "table_v4_algo_reward.csv")
    budgets = sorted({int(r["budget_frames"]) for r in rows})
    series = [
        ("baseline", "False", "Vanilla + baseline", LIGHT_SLATE),
        ("baseline", "True", "DDQN + baseline", SKY),
        ("v3a_f10", "False", "Vanilla + v3a_f10", ROYAL),
        ("v3a_f10", "True", "DDQN + v3a_f10", TEAL),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    x = np.arange(len(budgets))
    w = 0.19
    for idx, (rew, ddqn, label, col) in enumerate(series):
        means, stds = [], []
        for b in budgets:
            hit = next((r for r in rows if int(r["budget_frames"]) == b and r["reward_mode"] == rew and r["double_dqn"] == ddqn), None)
            if hit:
                means.append(float(hit["mean_best_distance"]))
                stds.append(float(hit["std_best_distance"]))
            else:
                means.append(np.nan)
                stds.append(0.0)
        bars = ax.bar(x + (idx - 1.5) * w, means, w, yerr=stds, capsize=3, label=label, color=col, edgecolor=NAVY, linewidth=0.4)
        for bar, val, sd in zip(bars, means, stds):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.8, label="100m Finish")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b // 1000}k" if b < 1_000_000 else f"{b // 1_000_000}M" for b in budgets], fontsize=11)
    ax.set_xlabel("Fixed Training Budget (Physics Frames)", fontsize=11)
    ax.set_ylabel("Mean Best Eval Distance (m)", fontsize=11)
    ax.set_title("V4 Controlled Grid (Seeds 1–3, AR=8)", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.legend(ncol=2, fontsize=9, loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    _clean_ax(ax)
    savefig("en_v4_algo_reward.png")


def chart_03_speed_splits_all7() -> None:
    rows = read_csv(ROOT / "output" / "evaluation" / "splits_10m_all7.csv")
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x_centers = [s + 5 for s in range(0, 100, 10)]
    x_labels = [f"{s}-{s+10}" for s in range(0, 100, 10)]
    other_cols = {1: SKY, 2: LIGHT_SLATE, 3: "#60A5FA", 5: INDIGO, 7: "#7DD3FC"}

    for s in sorted(by_seed):
        pts = sorted(by_seed[s], key=lambda r: int(r["start_m"]))
        speeds = [float(p["mean_speed_mps"]) for p in pts]
        if s == 4:
            ax.plot(x_centers, speeds, marker="o", linewidth=2.8, color=ROYAL, label="Seed 4 (Demo: 70.30s)", zorder=5)
        elif s == 6:
            ax.plot(x_centers, speeds, marker="s", linewidth=2.6, color=TEAL, label="Seed 6 (Demo: 70.43s)", zorder=4)
        else:
            ax.plot(x_centers, speeds, marker=".", linewidth=1.35, alpha=0.82, color=other_cols[s], label=f"Seed {s}")

    ax.axvline(50, color=NAVY, linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(50.8, 0.42, "50m Hurdle", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(x_labels, rotation=22, fontsize=9.5)
    ax.set_ylim(0.3, 2.16)
    ax.set_xlabel("Track Segment (m)", fontsize=11)
    ax.set_ylabel("Segment Mean Speed (m/s)", fontsize=11)
    ax.set_title("10m Pacing Profile Across All 7 Winning Models", fontsize=12.5, fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5, loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    _clean_ax(ax)
    savefig("en_speed_splits_all7.png")


def chart_04_policy_comparison() -> None:
    rows = read_csv(ROOT / "output" / "evaluation" / "policy_group_summary.csv")
    order = [
        ("winning_greedy_all7", "Winning Greedy\n(7 Seeds)", ROYAL),
        ("winning_eps_0.01", "Perturbed ε=0.01\n(70 Eps)", CERULEAN),
        ("archived_budget_end_all7", "Budget-End Weights\n(7 Seeds, Failed)", SOFT_CORAL),
        ("smoke68_early", "Early Smoke68\n(10k Steps)", SKY),
        ("random_ar1", "Random AR=1\n(20 Eps)", LIGHT_SLATE),
        ("random_ar8", "Random AR=8\n(20 Eps)", "#CBD5E1"),
    ]
    by_name = {r["policy_group"]: r for r in rows}
    labels, vals, cols = [], [], []
    for k, lbl, c in order:
        if k in by_name:
            labels.append(lbl)
            vals.append(float(by_name[k]["mean_distance_m"]))
            cols.append(c)

    fig, ax = plt.subplots(figsize=(6.0, 4.1))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.58, color=cols, edgecolor=NAVY, linewidth=0.5)
    ax.axvline(100.0, color=TEAL, linestyle="--", linewidth=1.2, alpha=0.85, label="100m Finish")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel("Mean Forward Distance (m)", fontsize=10.5)
    ax.set_title("Policy Benchmark Comparison (DLL Verified)", fontsize=12, fontweight="bold")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f} m", va="center", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45, color="#CBD5E1")
    savefig("en_policy_comparison.png")


def chart_05_action_heatmap() -> None:
    rows = read_csv(ROOT / "output" / "evaluation" / "action_profile_all7.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    masks = sorted({int(r["action_mask"]) for r in rows})
    labels_x = [next(r["action_label"] for r in rows if int(r["action_mask"]) == m) for m in masks]

    mat = np.zeros((len(seeds), len(masks)), dtype=float)
    lookup = {(int(r["seed"]), int(r["action_mask"])): float(r["share_pct"]) for r in rows}
    for i, s in enumerate(seeds):
        for j, m in enumerate(masks):
            mat[i, j] = lookup[(s, m)]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.0, vmax=32.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Action Share (%)", fontsize=9.5)
    ax.set_xticks(range(len(masks)))
    ax.set_xticklabels(labels_x, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"Seed {s}" for s in seeds], fontsize=9.5)
    ax.set_xlabel("Key Mask (Q=1, W=2, O=4, P=8)", fontsize=10)
    ax.set_title("Emergent Gait Action Distribution (16 Masks)", fontsize=12, fontweight="bold")
    for i in range(len(seeds)):
        for j in range(len(masks)):
            v = mat[i, j]
            if v >= 5.0:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 18 else NAVY, fontsize=8, fontweight="bold")
    savefig("en_action_heatmap.png")


def chart_06_seed2_curves() -> None:
    runs = [
        ("Vanilla + v3a_f10", "dqn_v4_vanilla_v3af10_ar8_2m_seed2", ROYAL, 2.0),
        ("DDQN + v3a_f10", "dqn_v4_ddqn_v3af10_ar8_2m_seed2", TEAL, 1.6),
        ("Vanilla + baseline", "dqn_v4_vanilla_baseline_ar8_2m_seed2", SKY, 1.4),
        ("DDQN + baseline", "dqn_v4_ddqn_baseline_ar8_2m_seed2", LIGHT_SLATE, 1.3),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    for lbl, rname, col, lw in runs:
        rows = read_csv(ROOT / "output" / "dqn" / rname / "evaluation.csv")
        xs = [float(r["environment_steps"]) / 1e6 for r in rows]
        ys = [float(r["distance"]) for r in rows]
        ax.plot(xs, ys, label=lbl, color=col, linewidth=lw, alpha=0.92)
    ax.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_xlabel("Training Physics Frames (Millions)", fontsize=10.5)
    ax.set_ylabel("Greedy Eval Distance (m)", fontsize=10.5)
    ax.set_title("Controlled Comparison on Seed 2 (2M Budget)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=9, loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    _clean_ax(ax)
    savefig("en_seed2_curves.png")


def chart_07_v14_multiseed() -> None:
    rows = read_csv(ROOT / "output" / "analysis" / "table_v14_multiseed.csv")
    seeds = [r["seed"] for r in rows]
    best = [float(r["best_distance"]) for r in rows]
    final = [float(r["final_distance"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    x = np.arange(len(seeds))
    w = 0.36
    b1 = ax.bar(x - w / 2, best, w, label="Best Eval Distance", color=ROYAL, edgecolor=NAVY, linewidth=0.5)
    b2 = ax.bar(x + w / 2, final, w, label="Budget-End Eval (All Failed)", color=SOFT_CORAL, edgecolor=NAVY, linewidth=0.5)
    ax.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.2, alpha=0.85, label="100m Finish")
    for bar, val in zip(b1, best):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=10)
    ax.set_ylabel("Eval Distance (m)", fontsize=10.5)
    ax.set_title("V14 Multi-Seed (2M): Peak vs Budget-End", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    _clean_ax(ax)
    savefig("en_v14_multiseed.png")


def chart_08_failure_distribution() -> None:
    index_rows = read_csv(ROOT / "docs" / "experiment_index.csv")
    failed_dists, timeout_dists = [], []
    for idx_row in index_rows:
        ec = idx_row.get("evaluation_csv") or ""
        ej = idx_row.get("evaluation_json") or ""
        if ec and (ROOT / ec).exists():
            for r in read_csv(ROOT / ec):
                if r.get("success") == "True":
                    continue
                d = float(r["distance"])
                if r.get("end_reason") == "timeout":
                    timeout_dists.append(d)
                else:
                    failed_dists.append(d)
        elif ej and (ROOT / ej).exists():
            d_obj = json.loads((ROOT / ej).read_text(encoding="utf-8-sig"))
            if not d_obj.get("success"):
                dist = float(d_obj["distance"])
                if d_obj.get("end_reason") == "timeout":
                    timeout_dists.append(dist)
                else:
                    failed_dists.append(dist)

    summary = read_csv(ROOT / "output" / "failure_analysis" / "failure_eval_modes_summary.csv")
    cat_en = {
        "early_start_fall": "Start Fall (<5m)",
        "short_range_fall": "Short-Range (5–25m)",
        "mid_course_fall": "Mid-Course (25–50m)",
        "hurdle_zone_fall": "Hurdle Zone (50–60m)",
        "late_course_fall": "Late Stage (60–95m)",
        "finish_zone_fall": "Finish Zone (≥95m)",
        "timeout": "Timeout (120s)",
        "success": "Success (100m)",
    }
    cat_cols = {
        "early_start_fall": CORAL,
        "short_range_fall": ROYAL,
        "mid_course_fall": CERULEAN,
        "hurdle_zone_fall": INDIGO,
        "late_course_fall": SKY,
        "finish_zone_fall": PALE_BLUE,
        "timeout": LIGHT_SLATE,
        "success": TEAL,
    }
    ordered = [r for r in summary if int(r["count"]) > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.9))
    bins = np.arange(0, 110, 5)
    ax1.hist(
        [failed_dists, timeout_dists],
        bins=bins,
        stacked=True,
        color=[SKY, NAVY],
        label=[f"Fall (n={len(failed_dists):,})", f"Timeout (n={len(timeout_dists):,})"],
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.axvline(50.0, color=INDIGO, linestyle="--", linewidth=1.2, label="50m Hurdle")
    ax1.axvline(100.0, color=TEAL, linestyle="--", linewidth=1.2, label="100m Finish")
    ax1.set_xlabel("Episode End Distance (m)", fontsize=10)
    ax1.set_ylabel("Archived Evaluations", fontsize=10)
    ax1.set_title("Non-Passing Distance Histogram", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper right", frameon=True, facecolor="#F8FAFC")
    _clean_ax(ax1)

    y = np.arange(len(ordered))
    shares = [float(r["share_pct"]) for r in ordered]
    cols = [cat_cols[r["category"]] for r in ordered]
    bars = ax2.barh(y, shares, color=cols, edgecolor=NAVY, linewidth=0.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels([cat_en[r["category"]] for r in ordered], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 64)
    ax2.set_xlabel("Share of All 11,720 Evals (%)", fontsize=10)
    ax2.set_title("Outcome & Failure Mode Share", fontsize=11.5, fontweight="bold")
    for bar, r in zip(bars, ordered):
        ax2.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{float(r['share_pct']):.1f}%", va="center", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45, color="#CBD5E1")
    savefig("en_failure_distribution.png")


def chart_09_failure_by_reward() -> None:
    rows = read_csv(ROOT / "output" / "failure_analysis" / "failure_by_reward_and_stage.csv")
    by_name = {r["group_name"]: r for r in rows if r["group_axis"] == "reward_family"}
    fams = [
        ("baseline", "baseline"),
        ("improved", "improved"),
        ("gait_v2", "gait_v2"),
        ("gait_v3", "gait_v3"),
        ("no_posture", "no_posture"),
        ("v3a_f10", "v3a_f10\n(Winner)"),
    ]
    cats = [
        ("early_start_fall_pct", "Start Fall (<5m)", CORAL),
        ("short_range_fall_pct", "Short-Range (5–25m)", ROYAL),
        ("mid_course_fall_pct", "Mid-Course (25–50m)", CERULEAN),
        ("hurdle_zone_fall_pct", "Hurdle (50–60m)", INDIGO),
        ("late_course_fall_pct", "Late (60–95m)", SKY),
        ("finish_zone_fall_pct", "Finish (≥95m)", PALE_BLUE),
        ("timeout_pct", "Timeout (120s)", LIGHT_SLATE),
        ("success_pct", "Success (100m)", TEAL),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    x = np.arange(len(fams))
    bottoms = np.zeros(len(fams))
    for col_key, lbl, color in cats:
        vals = [float(by_name[k][col_key]) for k, _ in fams]
        if max(vals) <= 0:
            continue
        ax.bar(x, vals, bottom=bottoms, width=0.56, color=color, label=lbl, edgecolor="white", linewidth=0.4)
        bottoms += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n={by_name[k]['eval_episodes']})" for k, lbl in fams], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Share of Evaluations (%)", fontsize=10)
    ax.set_title("Failure Modes Across Reward Designs", fontsize=11.5, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8, frameon=True, facecolor="#F8FAFC")
    _clean_ax(ax)
    savefig("en_failure_by_reward.png")


def chart_10_degradation_timeline() -> None:
    deg_rows = {int(r["seed"]): r for r in read_csv(ROOT / "output" / "failure_analysis" / "degradation_seed1_to_7.csv")}
    fig, axes = plt.subplots(2, 4, figsize=(7.8, 4.3), sharey=True)
    axes_flat = list(axes.flat)
    for idx, seed in enumerate(sorted(STITCHED_LINEAGE)):
        ax = axes_flat[idx]
        by_step: dict[int, dict] = {}
        for rname in STITCHED_LINEAGE[seed]:
            for r in read_csv(ROOT / "output" / "dqn" / rname / "evaluation.csv"):
                st = int(float(r["environment_steps"]))
                by_step[st] = {
                    "step": st,
                    "dist": float(r["distance"]),
                    "succ": r["success"] == "True",
                }
        pts = [by_step[k] for k in sorted(by_step)]
        xs = [p["step"] / 1e6 for p in pts]
        ys = [p["dist"] for p in pts]
        ax.plot(xs, ys, color=CERULEAN, linewidth=0.95, alpha=0.88, label="Greedy Eval")
        succ_pts = [p for p in pts if p["succ"]]
        ax.scatter([p["step"] / 1e6 for p in succ_pts], [p["dist"] for p in succ_pts], color=TEAL, marker="*", s=42, zorder=4, label="Clearance")
        ax.scatter([xs[-1]], [ys[-1]], color=CORAL, marker="X", s=42, zorder=5, label="Budget End (Fail)")
        ax.axhline(100.0, color=TEAL, linestyle="--", linewidth=0.8, alpha=0.7)
        d = deg_rows[seed]
        ax.set_title(f"Seed {seed} (End: {float(d['budget_end_distance_m']):.1f}m)", fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.tick_params(labelsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.35, color="#CBD5E1")
        if idx >= 4:
            ax.set_xlabel("Frames (M)", fontsize=8)
        if idx % 4 == 0:
            ax.set_ylabel("Dist (m)", fontsize=8)

    ax_leg = axes_flat[7]
    ax_leg.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper center", fontsize=8.2, frameon=True, facecolor="#F0F7FF", edgecolor="#BAE6FD")
    ax_leg.text(
        0.04,
        0.44,
        "Catastrophic Forgetting:\n• 7/7 seeds failed at\n  budget end (avg 36.1m)\n• Seed 7 dropped 100.2m\n  → 13.5m in 10k frames\n• Must save best_model",
        fontsize=7.8,
        va="top",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    fig.suptitle("Stitched Training Timelines: Clearance vs Budget-End Collapse", fontsize=11.5, fontweight="bold")
    savefig("en_degradation_timeline.png")


def chart_11_robustness_curve() -> None:
    rows = read_csv(ROOT / "output" / "evaluation" / "evaluation_episodes.csv")
    eps_levels = [0.0, 0.01, 0.02, 0.05]
    srs, mean_d, std_d = [], [], []
    for eps in eps_levels:
        if eps == 0.0:
            sub = [r for r in rows if r["group"] == "winning_greedy"]
        else:
            sub = [r for r in rows if r["group"] == "winning_perturbed" and abs(float(r["epsilon"]) - eps) < 1e-9]
        srs.append(100.0 * sum(1 for r in sub if r["success"] == "True") / len(sub))
        ds = [float(r["distance"]) for r in sub]
        mean_d.append(statistics.mean(ds))
        std_d.append(statistics.stdev(ds))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.8))
    ax1.plot(eps_levels, srs, marker="o", linewidth=2.5, color=ROYAL, markersize=7)
    ax1.fill_between(eps_levels, 0, srs, color=SKY, alpha=0.18)
    for x_v, y_v in zip(eps_levels, srs):
        ax1.text(x_v, y_v + 4.0, f"{y_v:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.set_xticks(eps_levels)
    ax1.set_ylim(0, 114)
    ax1.set_xlabel("Action Noise ε", fontsize=10)
    ax1.set_ylabel("Pass Rate (%)", fontsize=10)
    ax1.set_title("Success Rate Drop Under Noise", fontsize=11, fontweight="bold")
    _clean_ax(ax1)

    ax2.errorbar(eps_levels, mean_d, yerr=std_d, marker="s", linewidth=2.3, capsize=4, color=CERULEAN, ecolor=SKY, markersize=6, label="Mean ± SD")
    ax2.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.1, label="100m Finish")
    ax2.axhline(50.0, color=INDIGO, linestyle=":", linewidth=1.1, label="50m Hurdle")
    ax2.set_xticks(eps_levels)
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("Action Noise ε", fontsize=10)
    ax2.set_ylabel("Distance (m)", fontsize=10)
    ax2.set_title("Mean Distance (210 Perturbed Eps)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower left", frameon=True, facecolor="#F8FAFC")
    _clean_ax(ax2)
    savefig("en_robustness_curve.png")


def chart_12_demo_poster() -> None:
    """Render a crisp 16:9 white + light-blue poster frame for the embedded Demo MP4."""
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    fig.patch.set_facecolor("#F0F7FF")
    ax.set_facecolor("#F0F7FF")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Outer soft border card
    card = FancyBboxPatch(
        (0.35, 0.35), 15.3, 8.3,
        boxstyle="round,pad=0.15,rounding_size=0.35",
        facecolor="#FFFFFF", edgecolor="#38BDF8", linewidth=2.2,
    )
    ax.add_patch(card)

    # Top pill badge
    pill = FancyBboxPatch(
        (3.1, 7.22), 9.8, 0.78,
        boxstyle="round,pad=0.05,rounding_size=0.35",
        facecolor="#E0F2FE", edgecolor="#0284C7", linewidth=1.3,
    )
    ax.add_patch(pill)
    ax.text(8.0, 7.61, "SEED 4 · NATIVE 100m REPLAY DEMO", ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)

    # Center play circle + triangle
    ring = Circle((8.0, 4.65), 1.45, facecolor="#E0F2FE", edgecolor="#38BDF8", linewidth=2.5)
    ax.add_patch(ring)
    btn = Circle((8.0, 4.65), 1.12, facecolor=ROYAL, edgecolor="#FFFFFF", linewidth=2.0)
    ax.add_patch(btn)
    tri = Polygon([[7.62, 4.05], [7.62, 5.25], [8.68, 4.65]], closed=True, facecolor="#FFFFFF")
    ax.add_patch(tri)

    # Bottom captions
    ax.text(
        8.0, 2.35,
        "1.5× Playback Speed (48 s)   |   Real Simulation Time: 70.30 s",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color=CERULEAN,
    )
    ax.text(
        8.0, 1.35,
        "Distance: 100.50 m · 2,109 Physics Frames · Click Video to Play (Muted)",
        ha="center", va="center", fontsize=11.5, color=SLATE,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_DIR / "en_demo_poster.png", dpi=160, bbox_inches="tight", pad_inches=0.04, facecolor="#F0F7FF")
    plt.close()


def main() -> None:
    chart_01_hyperparam_sweeps()
    chart_02_v4_algo_reward()
    chart_03_speed_splits_all7()
    chart_04_policy_comparison()
    chart_05_action_heatmap()
    chart_06_seed2_curves()
    chart_07_v14_multiseed()
    chart_08_failure_distribution()
    chart_09_failure_by_reward()
    chart_10_degradation_timeline()
    chart_11_robustness_curve()
    chart_12_demo_poster()
    print(f"Generated 12 English visuals in {OUT_DIR}")


if __name__ == "__main__":
    main()
