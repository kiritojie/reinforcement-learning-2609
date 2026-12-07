#!/usr/bin/env python3
"""Role-4 offline experiment analysis.

Reads docs/experiment_index.csv and per-run evaluation/metrics under output/dqn/.
Writes regenerated tables and figures to output/analysis/.

Does not import the game DLL, torch training loop, or Windows-only runtime.
Requires: Python 3.12+, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
INDEX_PATH = ROOT / "docs" / "experiment_index.csv"
SUCCESS_PATH = ROOT / "docs" / "success_models.csv"
OUT_DIR = ROOT / "output" / "analysis"


def _f(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _i(value: str | None) -> int | None:
    num = _f(value)
    return None if num is None else int(num)


def _b(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    if value in {"True", "true", "1"}:
        return True
    if value in {"False", "false", "0"}:
        return False
    return None


def configure_fonts() -> str:
    from matplotlib import font_manager

    preferred = [
        "Songti SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Arial Unicode MS",
        "PingFang HK",
        "Heiti TC",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "default"


def load_index() -> list[dict]:
    with INDEX_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_seed"] = _i(row.get("seed"))
        row["_budget"] = _i(row.get("total_steps"))
        row["_best_distance"] = _f(row.get("best_distance"))
        row["_final_distance"] = _f(row.get("final_distance"))
        row["_best_success"] = _b(row.get("best_success"))
        row["_final_success"] = _b(row.get("final_success"))
        row["_best_steps"] = _i(row.get("best_environment_steps"))
        row["_action_repeat"] = _i(row.get("action_repeat"))
        row["_double_dqn"] = _b(row.get("double_dqn"))
        row["_replay"] = _i(row.get("replay_capacity"))
        row["_eps_decay_end"] = _i(row.get("epsilon_decay_end"))
        row["_target"] = _i(row.get("target_interval"))
        row["_lr"] = _f(row.get("learning_rate"))
        row["_state_dim"] = _i(row.get("state_dim"))
    return rows


def load_success() -> list[dict]:
    with SUCCESS_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_csv_rows(rel_path: str | None) -> list[dict]:
    if not rel_path:
        return []
    path = ROOT / rel_path
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def mean_std(values: list[float | None]) -> tuple[float | None, float | None, int]:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None, None, 0
    if len(clean) == 1:
        return clean[0], 0.0, 1
    return statistics.mean(clean), statistics.stdev(clean), len(clean)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def infer_reward_label(row: dict) -> str:
    mode = (row.get("reward_mode") or "").strip()
    run = row.get("run") or ""
    version = row.get("experiment_version") or ""

    if mode == "v3a_f10":
        return "v3a_f10"
    if mode == "baseline":
        return "baseline"
    if "v3a_f10" in run or "v3af10" in run:
        return "v3a_f10_proto"
    if "v3b_f10" in run:
        return "v3b_f10_proto"
    if "v3a_" in run and "v3a_f10" not in run:
        return "v3a_proto"
    if "gait_v3" in run:
        return "gait_v3_proto"
    if "gait_v2" in run:
        return "gait_v2_proto"
    if "no_posture" in run:
        return "no_posture_proto"
    if "no_time" in run:
        return "no_time_ablation"
    if "ablation_progress" in run:
        return "progress_ablation"
    if "reward_v2_time" in run:
        return "improved_time_variant"
    if mode == "improved":
        if version in {"early_unversioned", "V2", "V3"}:
            return "improved_or_prototype"
        return "improved"
    return mode or "unknown"


def table_protocol(rows: list[dict]) -> None:
    out = []
    for row in rows:
        out.append(
            {
                "experiment_version": row["experiment_version"],
                "run": row["run"],
                "seed": row["seed"],
                "budget_frames": row["total_steps"],
                "state_dim": row["state_dim"],
                "state_encoding": row["state_encoding"],
                "reward_mode_config": row["reward_mode"],
                "reward_label_inferred": infer_reward_label(row),
                "action_repeat": row["action_repeat"],
                "double_dqn": row["double_dqn"],
                "replay_capacity": row["replay_capacity"],
                "epsilon_decay_end": row["epsilon_decay_end"],
                "learning_rate": row["learning_rate"],
                "target_interval": row["target_interval"],
                "best_distance": row["best_distance"],
                "best_success": row["best_success"],
                "final_distance": row["final_distance"],
                "final_success": row["final_success"],
                "evaluation_csv": row["evaluation_csv"],
            }
        )
    write_csv(OUT_DIR / "protocol_all_runs.csv", list(out[0].keys()), out)


def comparison_v4_algo_reward(rows: list[dict]) -> list[dict]:
    selected = []
    for row in rows:
        if row["experiment_version"] != "V4":
            continue
        if row["_budget"] not in {500_000, 1_000_000, 2_000_000}:
            continue
        if row["reward_mode"] not in {"baseline", "v3a_f10"}:
            continue
        if row["_double_dqn"] is None:
            continue
        if not (
            ("vanilla" in row["run"] or "ddqn" in row["run"])
            and ("baseline" in row["run"] or "v3af10" in row["run"])
        ):
            continue
        if any(tag in row["run"] for tag in ("ui16", "ui32", "nstep", "clip", "control")):
            continue
        selected.append(row)

    summary = []
    groups: dict[tuple, list] = defaultdict(list)
    for row in selected:
        key = (row["_budget"], row["reward_mode"], bool(row["_double_dqn"]))
        groups[key].append(row)

    for (budget, reward, ddqn), group in sorted(groups.items()):
        distances = [r["_best_distance"] for r in group]
        finals = [r["_final_distance"] for r in group]
        mean_b, std_b, n_b = mean_std(distances)
        mean_f, std_f, _ = mean_std(finals)
        summary.append(
            {
                "budget_frames": budget,
                "reward_mode": reward,
                "double_dqn": ddqn,
                "algo": "Double DQN" if ddqn else "Vanilla DQN",
                "seeds": ",".join(str(r["_seed"]) for r in sorted(group, key=lambda x: x["_seed"] or 0)),
                "n": n_b,
                "mean_best_distance": None if mean_b is None else round(mean_b, 3),
                "std_best_distance": None if std_b is None else round(std_b, 3),
                "mean_final_distance": None if mean_f is None else round(mean_f, 3),
                "std_final_distance": None if std_f is None else round(std_f, 3),
                "any_best_success": any(r["_best_success"] for r in group),
                "runs": ";".join(r["run"] for r in group),
            }
        )

    write_csv(
        OUT_DIR / "table_v4_algo_reward.csv",
        [
            "budget_frames",
            "reward_mode",
            "double_dqn",
            "algo",
            "seeds",
            "n",
            "mean_best_distance",
            "std_best_distance",
            "mean_final_distance",
            "std_final_distance",
            "any_best_success",
            "runs",
        ],
        summary,
    )
    return summary


def plot_v4_algo_reward(summary: list[dict]) -> None:
    if not summary:
        return
    budgets = sorted({row["budget_frames"] for row in summary})
    series = [
        ("baseline", False, "Vanilla+baseline"),
        ("baseline", True, "DDQN+baseline"),
        ("v3a_f10", False, "Vanilla+v3a_f10"),
        ("v3a_f10", True, "DDQN+v3a_f10"),
    ]
    x = np.arange(len(budgets))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, (reward, ddqn, label) in enumerate(series):
        means, stds = [], []
        for budget in budgets:
            hit = next(
                (
                    row
                    for row in summary
                    if row["budget_frames"] == budget
                    and row["reward_mode"] == reward
                    and row["double_dqn"] == ddqn
                ),
                None,
            )
            means.append(hit["mean_best_distance"] if hit and hit["mean_best_distance"] is not None else np.nan)
            stds.append(hit["std_best_distance"] if hit and hit["std_best_distance"] is not None else 0.0)
        ax.bar(x + (idx - 1.5) * width, means, width, yerr=stds, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b // 1000}k" for b in budgets])
    ax.set_xlabel("Fixed training budget (physics frames)")
    ax.set_ylabel("Mean best eval distance (m)")
    ax.set_title("V4 control: algo x reward (Seed 1-3, action-repeat=8)")
    ax.legend(fontsize=8, ncol=2)
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 110)
    savefig(OUT_DIR / "fig_v4_algo_reward_best_distance.png")


def comparison_hyperparams(rows: list[dict]) -> None:
    specs = [
        ("V5", "learning_rate_schedule", lambda r: "lrdecay030" if "lrdecay030" in r["run"] else ("lrdecay100" if "lrdecay100" in r["run"] else r["run"])),
        ("V6", "epsilon_end", lambda r: "0.005" if "eps005" in r["run"] else ("0.020" if "eps020" in r["run"] else "")),
        ("V7", "epsilon_decay_end", lambda r: "250000" if "early250k" in r["run"] else ("500000" if "early500k" in r["run"] else "")),
        ("V9", "target_interval", lambda r: str(r["_target"] or "")),
        ("V10", "replay_capacity", lambda r: str(r["_replay"] or "")),
        ("V11", "replay_capacity", lambda r: str(r["_replay"] or "")),
    ]
    out = []
    for version, factor, labeler in specs:
        group_rows = [r for r in rows if r["experiment_version"] == version]
        buckets: dict[str, list] = defaultdict(list)
        for row in group_rows:
            buckets[labeler(row)].append(row)
        for label, group in sorted(buckets.items()):
            if not label:
                continue
            mean_b, std_b, n_b = mean_std([r["_best_distance"] for r in group])
            successes = sum(1 for r in group if r["_best_success"])
            out.append(
                {
                    "experiment_version": version,
                    "factor": factor,
                    "level": label,
                    "budget_frames": group[0]["total_steps"] if group else "",
                    "reward_mode": group[0]["reward_mode"] if group else "",
                    "seeds": ",".join(str(r["_seed"]) for r in sorted(group, key=lambda x: x["_seed"] or 0)),
                    "n": n_b,
                    "mean_best_distance": None if mean_b is None else round(mean_b, 3),
                    "std_best_distance": None if std_b is None else round(std_b, 3),
                    "n_best_success": successes,
                    "runs": ";".join(r["run"] for r in group),
                }
            )
    write_csv(
        OUT_DIR / "table_hyperparam_sweeps.csv",
        [
            "experiment_version",
            "factor",
            "level",
            "budget_frames",
            "reward_mode",
            "seeds",
            "n",
            "mean_best_distance",
            "std_best_distance",
            "n_best_success",
            "runs",
        ],
        out,
    )

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    chart_specs = [
        (axes[0], "V7", "epsilon decay end", "V7 epsilon schedule"),
        (axes[1], "V10", "replay capacity", "V10 replay (1M)"),
        (axes[2], "V11", "replay capacity", "V11 replay (1.5M)"),
    ]
    for ax, version, xlabel, title in chart_specs:
        subset = [r for r in out if r["experiment_version"] == version]
        labels = [r["level"] for r in subset]
        means = [r["mean_best_distance"] if r["mean_best_distance"] is not None else np.nan for r in subset]
        stds = [r["std_best_distance"] or 0 for r in subset]
        ax.bar(range(len(labels)), means, yerr=stds, capsize=3, color="#4C78A8")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Mean best distance (m)")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(0, 110)
        ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    savefig(OUT_DIR / "fig_hyperparam_sweeps.png")


def metrics_max_distance(row: dict) -> float | None:
    if row.get("_best_distance") is not None:
        return row["_best_distance"]
    metric_rows = read_csv_rows(row.get("metrics_csv"))
    dists = [_f(r.get("distance")) for r in metric_rows]
    dists = [d for d in dists if d is not None]
    return max(dists) if dists else None


def comparison_early_reward(rows: list[dict]) -> None:
    wanted = {
        "baseline68_100k_seed1",
        "baseline68_100k_seed2",
        "baseline68_100k_seed3",
        "improved68_100k_seed1",
        "improved68_100k_seed2",
        "improved68_100k_seed3",
    }
    selected = [r for r in rows if r["run"] in wanted]
    out = []
    buckets: dict[str, list] = defaultdict(list)
    for row in selected:
        buckets[row["reward_mode"]].append(row)
    for mode, group in sorted(buckets.items()):
        values = [metrics_max_distance(r) for r in group]
        mean_b, std_b, n_b = mean_std(values)
        out.append(
            {
                "comparison": "early_baseline_vs_improved_100k",
                "reward_mode": mode,
                "budget_frames": 100000,
                "state_dim": 68,
                "metric_source": "metrics_csv_max_train_distance",
                "note": "No evaluation.csv for these early runs; using max training-episode distance.",
                "seeds": ",".join(str(r["_seed"]) for r in sorted(group, key=lambda x: x["_seed"] or 0)),
                "n": n_b,
                "mean_best_distance": None if mean_b is None else round(mean_b, 3),
                "std_best_distance": None if std_b is None else round(std_b, 3),
                "runs": ";".join(r["run"] for r in group),
            }
        )

    v3 = [
        r
        for r in rows
        if r["experiment_version"] == "V3"
        and r["_budget"] == 100000
        and (r["_action_repeat"] == 8 or "ar8" in r["run"])
    ]
    v3_groups: dict[str, list] = defaultdict(list)
    for row in v3:
        label = infer_reward_label(row)
        if label in {
            "baseline",
            "gait_v3_proto",
            "no_posture_proto",
            "v3a_proto",
            "v3a_f10_proto",
            "v3b_f10_proto",
        }:
            v3_groups[label].append(row)
    v3_out = []
    for label, group in sorted(v3_groups.items()):
        mean_b, std_b, n_b = mean_std([r["_best_distance"] for r in group])
        v3_out.append(
            {
                "comparison": "v3_ar8_100k_reward_prototypes",
                "reward_label": label,
                "budget_frames": 100000,
                "action_repeat": 8,
                "metric_source": "experiment_index_best_distance",
                "seeds": ",".join(str(r["_seed"]) for r in sorted(group, key=lambda x: x["_seed"] or 0)),
                "n": n_b,
                "mean_best_distance": None if mean_b is None else round(mean_b, 3),
                "std_best_distance": None if std_b is None else round(std_b, 3),
                "runs": ";".join(r["run"] for r in group),
            }
        )

    write_csv(
        OUT_DIR / "table_early_reward_100k.csv",
        [
            "comparison",
            "reward_mode",
            "budget_frames",
            "state_dim",
            "metric_source",
            "note",
            "seeds",
            "n",
            "mean_best_distance",
            "std_best_distance",
            "runs",
        ],
        out,
    )
    write_csv(
        OUT_DIR / "table_v3_reward_prototypes_100k.csv",
        [
            "comparison",
            "reward_label",
            "budget_frames",
            "action_repeat",
            "metric_source",
            "seeds",
            "n",
            "mean_best_distance",
            "std_best_distance",
            "runs",
        ],
        v3_out,
    )

    plot_rows = [r for r in out if r["mean_best_distance"] is not None]
    if plot_rows:
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        labels = [r["reward_mode"] for r in plot_rows]
        means = [r["mean_best_distance"] for r in plot_rows]
        stds = [r["std_best_distance"] or 0 for r in plot_rows]
        ax.bar(labels, means, yerr=stds, capsize=4, color=["#72B7B2", "#F58518"][: len(labels)])
        ax.set_ylabel("Mean max train distance (m)")
        ax.set_title("Early reward pair (100k, Seed 1-3; no greedy eval table)")
        ax.set_ylim(0, max(30.0, max(means) * 1.3))
        savefig(OUT_DIR / "fig_early_reward_100k.png")

    if v3_out:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        labels = [r["reward_label"] for r in v3_out]
        means = [r["mean_best_distance"] if r["mean_best_distance"] is not None else np.nan for r in v3_out]
        stds = [r["std_best_distance"] or 0 for r in v3_out]
        ax.bar(range(len(labels)), means, yerr=stds, capsize=3, color="#4C78A8")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel("Mean best eval distance (m)")
        ax.set_title("V3 reward prototypes (100k, AR=8, Seed 1-3)")
        finite = [m for m in means if not np.isnan(m)]
        ax.set_ylim(0, max(40.0, max(finite) * 1.25 if finite else 40.0))
        savefig(OUT_DIR / "fig_v3_reward_prototypes_100k.png")


def comparison_v14_seeds(rows: list[dict]) -> None:
    selected = [r for r in rows if r["experiment_version"] == "V14"]
    out = []
    for row in sorted(selected, key=lambda r: r["_seed"] or 0):
        out.append(
            {
                "seed": row["seed"],
                "run": row["run"],
                "budget_frames": row["total_steps"],
                "reward_mode": row["reward_mode"],
                "replay_capacity": row["replay_capacity"],
                "epsilon_decay_end": row["epsilon_decay_end"],
                "best_distance": row["best_distance"],
                "best_success": row["best_success"],
                "best_environment_steps": row["best_environment_steps"],
                "final_distance": row["final_distance"],
                "final_success": row["final_success"],
            }
        )
    write_csv(
        OUT_DIR / "table_v14_multiseed.csv",
        [
            "seed",
            "run",
            "budget_frames",
            "reward_mode",
            "replay_capacity",
            "epsilon_decay_end",
            "best_distance",
            "best_success",
            "best_environment_steps",
            "final_distance",
            "final_success",
        ],
        out,
    )
    if not out:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    seeds = [r["seed"] for r in out]
    best = [float(r["best_distance"]) if r["best_distance"] else np.nan for r in out]
    final = [float(r["final_distance"]) if r["final_distance"] else np.nan for r in out]
    x = np.arange(len(seeds))
    ax.bar(x - 0.18, best, 0.36, label="Best eval distance", color="#4C78A8")
    ax.bar(x + 0.18, final, 0.36, label="Budget-end eval distance", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Distance (m)")
    ax.set_title("V14 fixed config multi-seed (2M, v3a_f10, replay=100k)")
    ax.legend()
    ax.set_ylim(0, 110)
    savefig(OUT_DIR / "fig_v14_multiseed.png")


def plot_learning_curves(rows: list[dict], success_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    plotted = 0
    for item in success_rows:
        run = item["run"]
        match = next((r for r in rows if r["run"] == run), None)
        if not match:
            continue
        eval_rows = read_csv_rows(match.get("evaluation_csv"))
        pairs = [(_i(r.get("environment_steps")), _f(r.get("distance"))) for r in eval_rows]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        xs, ys = zip(*pairs)
        ax.plot(xs, ys, linewidth=1.2, label=f"Seed {item['seed']}")
        plotted += 1
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training physics frames")
    ax.set_ylabel("Greedy eval distance (m)")
    ax.set_title("Learning curves of delivered successful runs")
    ax.legend(fontsize=8, ncol=2)
    if plotted:
        savefig(OUT_DIR / "fig_success_learning_curves.png")
    else:
        plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    targets = [
        "dqn_v4_vanilla_v3af10_ar8_2m_seed1",
        "dqn_v4_vanilla_v3af10_ar8_2m_seed2",
        "dqn_v4_vanilla_v3af10_ar8_2m_seed3",
    ]
    for run_name in targets:
        match = next((r for r in rows if r["run"] == run_name), None)
        if not match:
            continue
        eval_rows = read_csv_rows(match.get("evaluation_csv"))
        pairs = [(_i(r.get("environment_steps")), _f(r.get("distance"))) for r in eval_rows]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        xs, ys = zip(*pairs)
        ax.plot(xs, ys, linewidth=1.2, label=run_name.split("_")[-1])
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training physics frames")
    ax.set_ylabel("Greedy eval distance (m)")
    ax.set_title("V4 Vanilla + v3a_f10, 2M frames, Seed 1-3")
    ax.legend()
    savefig(OUT_DIR / "fig_v4_vanilla_v3af10_2m_curves.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    pair_runs = [
        ("Vanilla v3a_f10", "dqn_v4_vanilla_v3af10_ar8_2m_seed2"),
        ("DDQN v3a_f10", "dqn_v4_ddqn_v3af10_ar8_2m_seed2"),
        ("Vanilla baseline", "dqn_v4_vanilla_baseline_ar8_2m_seed2"),
        ("DDQN baseline", "dqn_v4_ddqn_baseline_ar8_2m_seed2"),
    ]
    for label, run_name in pair_runs:
        match = next((r for r in rows if r["run"] == run_name), None)
        if not match:
            continue
        eval_rows = read_csv_rows(match.get("evaluation_csv"))
        pairs = [(_i(r.get("environment_steps")), _f(r.get("distance"))) for r in eval_rows]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        xs, ys = zip(*pairs)
        ax.plot(xs, ys, linewidth=1.2, label=label)
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training physics frames")
    ax.set_ylabel("Greedy eval distance (m)")
    ax.set_title("Same Seed=2, 2M budget: algo/reward curves")
    ax.legend(fontsize=8)
    savefig(OUT_DIR / "fig_seed2_2m_algo_reward_curves.png")


def table_success_summary(success_rows: list[dict]) -> None:
    out = []
    for row in success_rows:
        out.append(
            {
                "seed": row["seed"],
                "run": row["run"],
                "budget_frames": row["budget_frames"],
                "best_training_frame": row["best_training_frame"],
                "distance_m": row["distance_m"],
                "sim_time_s": row["sim_time_s"],
                "physics_frames": row["physics_frames"],
                "decisions": row["decisions"],
                "budget_end_success": row["budget_end_success"],
                "budget_end_distance_m": row["budget_end_distance_m"],
                "delivery_model": row["delivery_model"],
                "replay": row["replay"],
            }
        )
    write_csv(OUT_DIR / "table_success_models.csv", list(out[0].keys()), out)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    seeds = [r["seed"] for r in out]
    times = [float(r["sim_time_s"]) for r in out]
    ends = [float(r["budget_end_distance_m"]) for r in out]
    axes[0].bar(seeds, times, color="#54A24B")
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Clearance sim time (s)")
    axes[0].set_title("Seven successful checkpoints")
    axes[1].bar(seeds, ends, color="#E45756")
    axes[1].axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("Seed")
    axes[1].set_ylabel("Budget-end eval distance (m)")
    axes[1].set_title("Same runs failed at budget end")
    axes[1].set_ylim(0, 110)
    savefig(OUT_DIR / "fig_success_vs_budget_end.png")


def write_data_gaps(rows: list[dict]) -> None:
    state_dims = sorted({r["state_dim"] for r in rows})
    lines = [
        "# Data gaps (honest)",
        "",
        "Generated by `analyze_experiments.py` from the archived experiment index.",
        "",
        f"- Indexed runs: {len(rows)}",
        f"- Observed state_dim values: {', '.join(state_dims) if state_dims else '(none)'}",
        "- **68 vs 80 training comparison: missing.** Every training run in `experiment_index.csv` uses `state_dim=68` / `classic68_v1`. The 80-d interface exists, but there is no matched-budget/seed/reward 80-d training series.",
        "- **PPO comparison: not run.** The team method is classroom DQN.",
        "- Early V3/prototype configs often store `reward_mode=improved` while `reward_parameters.json` / run names distinguish prototypes. Tables keep both the config field and an inferred label.",
        "- All seven successful checkpoints come from runs whose **budget-end evaluations failed**. Delivery uses `best_model.pt` selected by success-then-distance, not the final budget-end weights.",
        "- This Mac-side analysis only regenerates plots/tables from CSV/JSON. It does not retrain and does not call the game DLL.",
        "- V4 factorial at 1M frames contains v3a_f10 vanilla/DDQN only; baseline 1M counterparts are not in the archive.",
        "",
    ]
    (OUT_DIR / "DATA_GAPS.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme() -> None:
    text = """# Experiment analysis outputs

Regenerated by `analyze_experiments.py` from `docs/experiment_index.csv`, `docs/success_models.csv`, and `output/dqn/*/evaluation.csv` (or `metrics.csv` when evaluation is absent).

## Regenerate

From `final-project/`:

```bash
python3 analyze_experiments.py
```

Optional output directory:

```bash
python3 analyze_experiments.py --out output/analysis
```

No game DLL and no Windows training runtime are required. Needs `numpy` and `matplotlib`.
On the Windows training machine, prefer `uv add matplotlib` then `uv run python analyze_experiments.py` (do not `pip install` project deps).

## Artifacts

| File | Content |
| --- | --- |
| `protocol_all_runs.csv` | Budgets, seeds, rewards, outcomes for all indexed runs |
| `table_early_reward_100k.csv` / `fig_early_reward_100k.png` | Early baseline vs improved (100k; train-max distance) |
| `table_v3_reward_prototypes_100k.csv` / `fig_v3_reward_prototypes_100k.png` | V3 reward prototypes at 100k AR=8 |
| `table_v4_algo_reward.csv` / `fig_v4_algo_reward_best_distance.png` | V4 algo x reward x budget |
| `fig_v4_vanilla_v3af10_2m_curves.png` | V4 Vanilla+v3a_f10 2M curves |
| `fig_seed2_2m_algo_reward_curves.png` | Same-seed algo/reward curves |
| `table_hyperparam_sweeps.csv` / `fig_hyperparam_sweeps.png` | V5-V11 sweeps |
| `table_v14_multiseed.csv` / `fig_v14_multiseed.png` | V14 fixed-config multi-seed |
| `table_success_models.csv` / `fig_success_vs_budget_end.png` | Clearance vs budget-end |
| `fig_success_learning_curves.png` | Successful-run eval curves |
| `DATA_GAPS.md` | Comparisons the archive cannot support |
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Offline DQN experiment analysis (no game DLL).")
    parser.add_argument("--out", default="output/analysis", help="Output directory relative or absolute.")
    args = parser.parse_args()

    out = Path(args.out)
    OUT_DIR = out if out.is_absolute() else (ROOT / out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    font = configure_fonts()
    rows = load_index()
    success_rows = load_success()

    table_protocol(rows)
    summary = comparison_v4_algo_reward(rows)
    plot_v4_algo_reward(summary)
    comparison_hyperparams(rows)
    comparison_early_reward(rows)
    comparison_v14_seeds(rows)
    plot_learning_curves(rows, success_rows)
    table_success_summary(success_rows)
    write_data_gaps(rows)
    write_readme()

    manifest = {
        "font": font,
        "n_index_runs": len(rows),
        "n_success_models": len(success_rows),
        "output_dir": str(OUT_DIR.relative_to(ROOT)),
        "source_index": "docs/experiment_index.csv",
        "source_success": "docs/success_models.csv",
        "retrained": False,
        "used_game_dll": False,
    }
    (OUT_DIR / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote analysis artifacts to {OUT_DIR}")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
