#!/usr/bin/env python3
"""Role-5 model evaluation, verification, per-episode logging, and replay trace export.

Evaluates all 7 delivered winning checkpoints on the local Windows physics DLL,
runs deterministic random baselines and epsilon-perturbation stress tests,
completes 7-seed replay traces (frame_trace.csv & splits_10m.csv), and writes
tables/figures to output/evaluation/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from environment import RunningEnv
from export_replay import verify_replay
from project_setup import ARCHIVE_SHA256, SOURCE_COMMIT, prepare_game
from reward import get_reward_function
from state_encoder import STATE_ENCODING, get_state_encoder
from train_dqn import ENCODINGS, HIDDEN_SIZE, SCALING_OPTIONS, build_q_network

ROOT = Path(__file__).resolve().parent
SUCCESS_CSV = ROOT / "docs" / "success_models.csv"
SMOKE_CKPT = ROOT / "output" / "dqn" / "smoke68_seed1" / "model.pt"
STATE80_COMP_CSV = ROOT / "output" / "state80" / "comparison_2m.csv"
STATE80_DELIVERIES = [
    {
        "model_id": "dqn80_seed1_success",
        "seed_label": "seed1_80d",
        "training_note": "80-d Seed 1 resume (2.03M frames)",
        "checkpoint": "models/dqn80_seed1_success.pt",
        "replay": "replays/80dim_seed1_success.bin",
    },
    {
        "model_id": "dqn80_seed3_speed",
        "seed_label": "seed3_80d_speed",
        "training_note": "80-d Seed 3 warm-start speed opt (390k frames)",
        "checkpoint": "models/dqn80_seed3_speed.pt",
        "replay": "replays/80dim_speed_success.bin",
    },
]
REPLAYS_DIR = ROOT / "replays"
OUT_DIR = ROOT / "output" / "evaluation"

ACTION_COUNT = 16

# Bit mapping from game_connection.py: Q=1, W=2, O=4, P=8.
KEY_BITS = ((1, "Q"), (2, "W"), (4, "O"), (8, "P"))


def configure_fonts() -> str:
    """Configure CJK-capable matplotlib fonts with graceful fallback."""
    from matplotlib import font_manager

    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "PingFang HK",
        "Songti SC",
        "Hiragino Sans GB",
        "Heiti TC",
        "Arial Unicode MS",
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_to_label(mask: int) -> str:
    """Convert 4-bit key mask (0..15) into readable Q/W/O/P label."""
    if mask == 0:
        return "0:None"
    keys = "".join(ch for bit, ch in KEY_BITS if mask & bit)
    return f"{mask}:{keys}"


def validate_checkpoint_metadata(checkpoint: dict) -> dict:
    """Strictly validate checkpoint config & tensor shapes without defaulting state_dim."""
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model" not in checkpoint:
        raise ValueError("Checkpoint missing required 'config' or 'model' dictionary.")

    config = checkpoint["config"]
    required_keys = ["state_dim", "state_encoding", "action_dim", "hidden_sizes", "reward_mode", "time_limit"]
    missing = [k for k in required_keys if k not in config or config[k] is None]
    if missing:
        raise ValueError(f"Checkpoint config missing required metadata keys: {missing}")

    state_dim = config["state_dim"]
    if type(state_dim) is not int or state_dim not in ENCODINGS:
        raise ValueError(f"Invalid state_dim={state_dim!r}; expected 68 or 80.")
    if config["state_encoding"] != ENCODINGS[state_dim]:
        raise ValueError(
            f"state_encoding={config['state_encoding']!r} does not match state_dim={state_dim}."
        )
    if config["action_dim"] != ACTION_COUNT:
        raise ValueError(f"Expected action_dim={ACTION_COUNT}, got {config['action_dim']!r}.")
    if config["hidden_sizes"] != [HIDDEN_SIZE, HIDDEN_SIZE]:
        raise ValueError(f"Expected hidden_sizes={[HIDDEN_SIZE, HIDDEN_SIZE]}, got {config['hidden_sizes']!r}.")

    weight_tensors = [v for k, v in checkpoint["model"].items() if k.endswith(".weight") and v.ndim == 2]
    if len(weight_tensors) != 3:
        raise ValueError(f"Expected 3 linear weight matrices in Q-network, found {len(weight_tensors)}.")
    if tuple(weight_tensors[0].shape) != (HIDDEN_SIZE, state_dim):
        raise ValueError(
            f"Input layer shape {tuple(weight_tensors[0].shape)} mismatches state_dim={state_dim}."
        )
    if tuple(weight_tensors[1].shape) != (HIDDEN_SIZE, HIDDEN_SIZE):
        raise ValueError(
            f"Hidden layer shape {tuple(weight_tensors[1].shape)} mismatches {[HIDDEN_SIZE, HIDDEN_SIZE]}."
        )
    if tuple(weight_tensors[2].shape) != (ACTION_COUNT, HIDDEN_SIZE):
        raise ValueError(
            f"Output layer shape {tuple(weight_tensors[2].shape)} mismatches action_dim={ACTION_COUNT}."
        )
    return config


def load_network_from_checkpoint(checkpoint_path: Path) -> tuple[torch.nn.Module, dict, dict]:
    """Load, validate, and instantiate Q-network from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = validate_checkpoint_metadata(checkpoint)
    scaling = {key: bool(config.get(key, False)) for key in SCALING_OPTIONS}
    network = build_q_network(config["state_dim"], config["action_dim"], **scaling).eval()
    network.load_state_dict(checkpoint["model"])
    return network, config, checkpoint


def shannon_entropy(counts: Counter, total: int) -> float:
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def run_episode(
    env: RunningEnv,
    *,
    network: torch.nn.Module | None,
    action_repeat: int,
    epsilon: float = 0.0,
    action_seed: int | None = None,
    record_frames: bool = False,
) -> dict:
    """Execute one episode with a Q-network (greedy/epsilon-perturbed) or uniform random policy."""
    rng = random.Random(action_seed) if action_seed is not None else None
    state, info = env.reset()

    frame_rows = []
    if record_frames:
        frame_rows.append(
            {
                "physics_frame": 0,
                "sim_time_s": info["time"],
                "distance_m": info["distance"],
                "action_mask": "",
            }
        )

    episode_return = 0.0
    decisions = 0
    perturbed_decisions = 0
    frames_left = 0
    action = 0
    action_counts: Counter[int] = Counter()
    max_qs: list[float] = []
    q_margins: list[float] = []

    while True:
        if frames_left == 0:
            if network is None:
                assert rng is not None
                action = rng.randrange(ACTION_COUNT)
            else:
                with torch.inference_mode():
                    q_vals = network(torch.from_numpy(state))
                top2 = torch.topk(q_vals, 2).values
                max_qs.append(float(top2[0].item()))
                q_margins.append(float((top2[0] - top2[1]).item()))
                greedy = int(q_vals.argmax().item())
                if epsilon > 0.0:
                    assert rng is not None
                    if rng.random() < epsilon:
                        action = rng.randrange(ACTION_COUNT)
                        if action != greedy:
                            perturbed_decisions += 1
                    else:
                        action = greedy
                else:
                    action = greedy
            action_counts[action] += 1
            decisions += 1
            frames_left = action_repeat

        state, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        frames_left -= 1

        if record_frames:
            frame_rows.append(
                {
                    "physics_frame": info["steps"],
                    "sim_time_s": info["time"],
                    "distance_m": info["distance"],
                    "action_mask": action,
                }
            )

        if terminated or truncated:
            break

    steps = info["steps"]
    sim_time = info["time"]
    distance = info["distance"]
    mean_speed = (distance / sim_time) if sim_time > 0 else 0.0

    return {
        "episode_record": {
            "action_seed": action_seed,
            "steps": steps,
            "distance": distance,
            "sim_time": sim_time,
            "mean_speed_mps": mean_speed,
            "episode_return": episode_return,
            "success": info["success"],
            "failed": info["failed"],
            "terminated": terminated,
            "truncated": truncated,
            "completed": info["completed"],
            "end_reason": info["end_reason"],
            "decisions": decisions,
            "perturbed_decisions": perturbed_decisions,
            "mean_max_q": statistics.mean(max_qs) if max_qs else None,
            "mean_q_margin": statistics.mean(q_margins) if q_margins else None,
            "action_entropy_bits": shannon_entropy(action_counts, decisions),
            "unique_actions": len(action_counts),
        },
        "action_counts": action_counts,
        "frame_rows": frame_rows,
    }


def compute_10m_splits(seed: int, frame_rows: list[dict]) -> list[dict]:
    """Compute 10m split metrics (0-10m ... 90-100m) matching replays/splits_10m.csv."""
    milestones = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    crossings: dict[int, tuple[int, float]] = {0: (0, float(frame_rows[0]["sim_time_s"]))}
    idx = 0
    for m in milestones:
        while idx < len(frame_rows) and float(frame_rows[idx]["distance_m"]) < float(m):
            idx += 1
        if idx >= len(frame_rows):
            raise RuntimeError(f"Seed {seed} frame trace did not reach {m}m.")
        crossings[m] = (int(frame_rows[idx]["physics_frame"]), float(frame_rows[idx]["sim_time_s"]))

    splits = []
    for start_m in range(0, 100, 10):
        end_m = start_m + 10
        start_frame, start_time = crossings[start_m]
        end_frame, end_time = crossings[end_m]
        elapsed = end_time - start_time
        splits.append(
            {
                "seed": seed,
                "start_m": start_m,
                "end_m": end_m,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_time_s": start_time,
                "end_time_s": end_time,
                "elapsed_s": elapsed,
                "mean_speed_mps": (10.0 / elapsed) if elapsed > 0 else 0.0,
            }
        )
    return splits


def verify_existing_replay_consistency(new_frames: dict[int, list[dict]], new_splits: dict[int, list[dict]]) -> None:
    """Ensure regenerated traces for existing seeds (2,3,5,7) match existing replay CSVs."""
    existing_ft_path = REPLAYS_DIR / "frame_trace.csv"
    existing_sp_path = REPLAYS_DIR / "splits_10m.csv"

    if existing_ft_path.exists():
        old_ft: dict[int, list[dict]] = {}
        with existing_ft_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                old_ft.setdefault(int(row["seed"]), []).append(row)
        for seed, old_rows in old_ft.items():
            if seed not in new_frames:
                continue
            cand = new_frames[seed]
            if len(old_rows) != len(cand):
                raise RuntimeError(f"Frame trace length mismatch for Seed {seed}: {len(old_rows)} vs {len(cand)}")
            for a, b in zip(old_rows, cand):
                if int(a["physics_frame"]) != int(b["physics_frame"]) or str(a["action_mask"]) != str(b["action_mask"]):
                    raise RuntimeError(f"Frame trace action mismatch at Seed {seed} frame {a['physics_frame']}.")
                if abs(float(a["distance_m"]) - float(b["distance_m"])) > 1e-5:
                    raise RuntimeError(f"Frame trace distance mismatch at Seed {seed} frame {a['physics_frame']}.")

    if existing_sp_path.exists():
        old_sp: dict[int, list[dict]] = {}
        with existing_sp_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                old_sp.setdefault(int(row["seed"]), []).append(row)
        for seed, old_rows in old_sp.items():
            if seed not in new_splits:
                continue
            cand = new_splits[seed]
            if len(old_rows) != len(cand):
                raise RuntimeError(f"Splits length mismatch for Seed {seed}")
            for a, b in zip(old_rows, cand):
                if int(a["start_frame"]) != int(b["start_frame"]) or int(a["end_frame"]) != int(b["end_frame"]):
                    raise RuntimeError(f"Splits frame mismatch for Seed {seed} {a['start_m']}-{a['end_m']}m.")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=170, bbox_inches="tight")
    plt.close()


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def plot_speed_splits(splits_by_seed: dict[int, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x_centers = [s + 5 for s in range(0, 100, 10)]
    x_labels = [f"{s}-{s+10}" for s in range(0, 100, 10)]

    for seed in sorted(splits_by_seed):
        speeds = [r["mean_speed_mps"] for r in splits_by_seed[seed]]
        if seed in (4, 6):
            lw = 2.6
            alpha = 0.98
            marker = "o"
            label = f"Seed {seed}（推荐 Demo）"
        else:
            lw = 1.5
            alpha = 0.72
            marker = "."
            label = f"Seed {seed}"
        ax.plot(x_centers, speeds, marker=marker, linewidth=lw, alpha=alpha, label=label)

    ax.axvline(50, color="#666666", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_ylim(0.3, 2.02)
    ax.text(50.8, 0.42, "50m 跨栏区", fontsize=9, color="#444444")
    ax.set_xticks(x_centers)
    ax.set_xticklabels(x_labels, rotation=25)
    ax.set_xlabel("赛道分段（米）")
    ax.set_ylabel("分段平均速度（m/s）")
    ax.set_title("7 份通关模型各 10 米分段速度剖面（贪心评估，Action Repeat = 8）")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(ncol=4, fontsize=8.5, loc="upper right")
    savefig(OUT_DIR / "fig_eval_speed_splits_all7.png")


def plot_action_distribution(action_profiles: dict[int, Counter[int]], decisions_by_seed: dict[int, int]) -> None:
    seeds = sorted(action_profiles)
    masks = list(range(ACTION_COUNT))
    mat = np.zeros((len(seeds), len(masks)), dtype=float)
    for i, s in enumerate(seeds):
        total = decisions_by_seed[s]
        for j, m in enumerate(masks):
            mat[i, j] = 100.0 * action_profiles[s][m] / total if total > 0 else 0.0

    fig, ax = plt.subplots(figsize=(12.0, 4.6))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(50.0, float(mat.max())))
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("动作占比（%）")

    ax.set_xticks(range(len(masks)))
    ax.set_xticklabels([mask_to_label(m) for m in masks], rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"Seed {s}" for s in seeds], fontsize=9.5)
    ax.set_xlabel("游戏按键掩码（Q=1, W=2, O=4, P=8）")
    ax.set_title("通关策略的 16 动作掩码使用分布热力图（百分比）")

    for i in range(len(seeds)):
        for j in range(len(masks)):
            val = mat[i, j]
            if val >= 2.0:
                color = "white" if val > mat.max() * 0.55 else "#111111"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=7.5)

    savefig(OUT_DIR / "fig_eval_action_distribution.png")


def plot_robustness_perturbation(all_episodes: list[dict], epsilons: list[float]) -> None:
    seeds = sorted({int(r["seed_label"].replace("seed", "")) for r in all_episodes if r["group"] == "winning_greedy"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    eps_levels = [0.0] + epsilons
    mean_sr_curve = []
    mean_dist_curve = []
    std_dist_curve = []

    for eps in eps_levels:
        if eps == 0.0:
            rows = [r for r in all_episodes if r["group"] == "winning_greedy"]
        else:
            rows = [r for r in all_episodes if r["group"] == "winning_perturbed" and abs(r["epsilon"] - eps) < 1e-9]
        mean_sr_curve.append(100.0 * sum(1 for r in rows if r["success"]) / len(rows))
        m_d, s_d = mean_std([float(r["distance"]) for r in rows])
        mean_dist_curve.append(m_d)
        std_dist_curve.append(s_d)

    for s in seeds:
        srs = []
        for eps in eps_levels:
            if eps == 0.0:
                rows = [r for r in all_episodes if r["group"] == "winning_greedy" and r["seed_label"] == f"seed{s}"]
            else:
                rows = [
                    r
                    for r in all_episodes
                    if r["group"] == "winning_perturbed"
                    and r["seed_label"] == f"seed{s}"
                    and abs(r["epsilon"] - eps) < 1e-9
                ]
            srs.append(100.0 * sum(1 for r in rows if r["success"]) / len(rows))
        lw = 1.6 if s in (4, 6) else 1.1
        alpha = 0.85 if s in (4, 6) else 0.45
        ax1.plot(eps_levels, srs, marker=".", linewidth=lw, alpha=alpha, label=f"Seed {s}")

    ax1.plot(eps_levels, mean_sr_curve, color="#111111", marker="o", linewidth=2.6, label="7 种子均值")
    ax1.set_xticks(eps_levels)
    ax1.set_ylim(-5, 108)
    ax1.set_xlabel("决策扰动率 ε")
    ax1.set_ylabel("通关率（%）")
    ax1.set_title("动作噪声扰动下的策略通关率变化")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(ncol=2, fontsize=8)

    ax2.errorbar(
        eps_levels,
        mean_dist_curve,
        yerr=std_dist_curve,
        color="#1f77b4",
        marker="s",
        linewidth=2.2,
        capsize=4,
        label="平均前进距离 ± 标准差",
    )
    ax2.axhline(100.0, color="#2ca02c", linestyle="--", linewidth=1.2, label="100m 终点线")
    ax2.axhline(50.0, color="#ff7f0e", linestyle=":", linewidth=1.2, label="50m 跨栏位置")
    ax2.set_xticks(eps_levels)
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("决策扰动率 ε")
    ax2.set_ylabel("前进距离（m）")
    ax2.set_title("动作噪声扰动下的平均前进距离（7 模型汇总）")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="lower left")

    savefig(OUT_DIR / "fig_eval_robustness_perturbation.png")


def plot_68d_vs_80d_comparison(
    all_episodes: list[dict],
    epsilons: tuple[float, ...],
) -> None:
    """Plot 68-d vs 80-d matched 2M comparison and noise-robustness comparison."""
    if not STATE80_COMP_CSV.exists():
        return
    with STATE80_COMP_CSV.open(newline="", encoding="utf-8-sig") as f:
        comp_rows = list(csv.DictReader(f))

    seeds_comp = sorted({int(r["seed"]) for r in comp_rows})
    d68 = [next(float(r["best_distance_m"]) for r in comp_rows if int(r["seed"]) == s and int(r["state_dim"]) == 68) for s in seeds_comp]
    d80 = [next(float(r["best_distance_m"]) for r in comp_rows if int(r["seed"]) == s and int(r["state_dim"]) == 80) for s in seeds_comp]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    x = np.arange(len(seeds_comp))
    w = 0.34
    b1 = ax1.bar(x - w / 2, d68, w, label="68-d (V14 Archive)", color="#0284C7", edgecolor="#0F2942", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, d80, w, label="80-d sin/cos (2M From Scratch)", color="#94A3B8", edgecolor="#0F2942", linewidth=0.6)
    ax1.axhline(100.0, color="#0F2942", linestyle="--", linewidth=1.1, label="100m Finish")
    for bar, val in zip(b1, d68):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}m", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0284C7")
    for bar, val in zip(b2, d80):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}m", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F2942")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seed {s}\n(2M Budget)" for s in seeds_comp], fontsize=10.0)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("最佳评估距离 (m)")
    ax1.set_title("同预算 2M 从零训练对照：68-d vs 80-d")
    ax1.legend(fontsize=8.5, loc="lower right")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    eps_all = [0.0, *epsilons]
    sr68, sr80 = [], []
    for eps in eps_all:
        if eps == 0.0:
            s68 = [r for r in all_episodes if r["group"] == "winning_greedy"]
            s80 = [r for r in all_episodes if r["group"] == "state80_greedy"]
        else:
            s68 = [r for r in all_episodes if r["group"] == "winning_perturbed" and abs(r["epsilon"] - eps) < 1e-9]
            s80 = [r for r in all_episodes if r["group"] == "state80_perturbed" and abs(r["epsilon"] - eps) < 1e-9]
        sr68.append(100.0 * sum(1 for r in s68 if r["success"]) / len(s68) if s68 else 0.0)
        sr80.append(100.0 * sum(1 for r in s80 if r["success"]) / len(s80) if s80 else 0.0)

    ax2.plot(eps_all, sr68, marker="o", linewidth=2.4, color="#0284C7", label="68-d Winning (7 Seeds)")
    ax2.plot(eps_all, sr80, marker="s", linewidth=2.4, linestyle="--", color="#0F2942", label="80-d Delivered (2 Models)")
    for xv, y68, y80 in zip(eps_all, sr68, sr80):
        ax2.text(xv, y68 + 3.2, f"{y68:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#0284C7")
        if abs(y80 - y68) > 4.0 or xv > 0:
            ax2.text(xv, max(y80 - 6.5, 1.5), f"{y80:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#0F2942")
    ax2.set_xticks(eps_all)
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("动作扰动概率 ε")
    ax2.set_ylabel("通关率 (%)")
    ax2.set_title("噪声鲁棒性对比：68-d vs 80-d")
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.4)

    savefig(OUT_DIR / "fig_eval_68d_vs_80d_comparison.png")


def evaluate_all(perturb_episodes: int = 10, update_replays: bool = True) -> dict:
    """Run all Role-5 evaluation suites and save deliverables."""
    configure_fonts()
    torch.set_num_threads(1)
    dll_path = prepare_game()

    with SUCCESS_CSV.open(newline="", encoding="utf-8-sig") as f:
        success_manifest = list(csv.DictReader(f))

    all_episodes: list[dict] = []
    model_summary_rows: list[dict] = []
    frames_by_seed: dict[int, list[dict]] = {}
    splits_by_seed: dict[int, list[dict]] = {}
    action_profiles: dict[int, Counter[int]] = {}
    decisions_by_seed: dict[int, int] = {}
    verification_records: list[dict] = []

    epsilons = [0.01, 0.02, 0.05]
    episode_counter = 0

    # Shared environment cache keyed by (state_dim, reward_mode, time_limit).
    envs: dict[tuple[int, str, float], RunningEnv] = {}

    def get_env(state_dim: int, reward_mode: str, time_limit: float) -> RunningEnv:
        key = (state_dim, reward_mode, float(time_limit))
        if key not in envs:
            envs[key] = RunningEnv(
                dll_path,
                encode_state=get_state_encoder(state_dim),
                reward_fn=get_reward_function(reward_mode),
                time_limit=float(time_limit),
            )
            envs[key].check_training_ready()
        return envs[key]

    try:
        # Group A & D: Evaluate all 7 winning checkpoints (greedy + perturbation).
        for row in success_manifest:
            seed = int(row["seed"])
            delivery_rel = row["delivery_model"]
            delivery_path = ROOT / delivery_rel
            expected_sha = row["delivery_sha256"]
            actual_sha = sha256_file(delivery_path)
            sha_ok = actual_sha == expected_sha
            if not sha_ok:
                raise RuntimeError(f"SHA-256 mismatch for {delivery_rel}: {actual_sha} != {expected_sha}")

            replay_path = ROOT / row["replay"]
            replay_sha_ok = sha256_file(replay_path) == row["replay_sha256"]
            replay_info = verify_replay(replay_path)
            replay_dll_ok = bool(
                replay_sha_ok
                and replay_info["success"]
                and replay_info["crc32"] == row["replay_crc32"]
                and int(replay_info["steps"]) == int(row["physics_frames"])
            )
            if not replay_dll_ok:
                raise RuntimeError(f"Replay verification mismatch for {row['replay']}")

            network, config, ckpt = load_network_from_checkpoint(delivery_path)
            state_dim = config["state_dim"]
            reward_mode = config["reward_mode"]
            time_limit = float(config["time_limit"])
            action_repeat = int(config.get("action_repeat", 1))
            env = get_env(state_dim, reward_mode, time_limit)

            # Greedy rollout with full frame recording.
            res = run_episode(
                env,
                network=network,
                action_repeat=action_repeat,
                epsilon=0.0,
                action_seed=None,
                record_frames=True,
            )
            rec = res["episode_record"]
            if (
                not rec["success"]
                or rec["steps"] != int(row["physics_frames"])
                or abs(rec["distance"] - float(row["distance_m"])) > 1e-4
            ):
                raise RuntimeError(f"Greedy evaluation mismatch for Seed {seed}: {rec}")

            episode_counter += 1
            all_episodes.append(
                {
                    "episode": episode_counter,
                    "group": "winning_greedy",
                    "model_id": f"seed{seed}_best",
                    "seed_label": f"seed{seed}",
                    "run_name": config["run_name"],
                    "checkpoint_path": delivery_rel,
                    "state_dim": state_dim,
                    "state_encoding": config["state_encoding"],
                    "reward_mode": reward_mode,
                    "action_repeat": action_repeat,
                    "epsilon": 0.0,
                    **rec,
                }
            )

            frames_by_seed[seed] = res["frame_rows"]
            splits_by_seed[seed] = compute_10m_splits(seed, res["frame_rows"])
            action_profiles[seed] = res["action_counts"]
            decisions_by_seed[seed] = rec["decisions"]

            # Group D: Perturbation tests for this model.
            robust_stats: dict[float, list[dict]] = {}
            for eps in epsilons:
                eps_recs = []
                for p_seed in range(perturb_episodes):
                    p_res = run_episode(
                        env,
                        network=network,
                        action_repeat=action_repeat,
                        epsilon=eps,
                        action_seed=p_seed,
                        record_frames=False,
                    )
                    p_rec = p_res["episode_record"]
                    eps_recs.append(p_rec)
                    episode_counter += 1
                    all_episodes.append(
                        {
                            "episode": episode_counter,
                            "group": "winning_perturbed",
                            "model_id": f"seed{seed}_best",
                            "seed_label": f"seed{seed}",
                            "run_name": config["run_name"],
                            "checkpoint_path": delivery_rel,
                            "state_dim": state_dim,
                            "state_encoding": config["state_encoding"],
                            "reward_mode": reward_mode,
                            "action_repeat": action_repeat,
                            "epsilon": eps,
                            **p_rec,
                        }
                    )
                robust_stats[eps] = eps_recs

            fastest_split = max(splits_by_seed[seed], key=lambda s: s["mean_speed_mps"])
            slowest_split = min(splits_by_seed[seed], key=lambda s: s["mean_speed_mps"])
            model_summary_rows.append(
                {
                    "seed": seed,
                    "run": row["run"],
                    "budget_frames": int(row["budget_frames"]),
                    "best_training_frame": int(row["best_training_frame"]),
                    "distance_m": round(rec["distance"], 4),
                    "sim_time_s": round(rec["sim_time"], 4),
                    "steps": rec["steps"],
                    "decisions": rec["decisions"],
                    "mean_speed_mps": round(rec["mean_speed_mps"], 4),
                    "fastest_10m_split": f"{fastest_split['start_m']}-{fastest_split['end_m']}m ({fastest_split['mean_speed_mps']:.3f} m/s)",
                    "slowest_10m_split": f"{slowest_split['start_m']}-{slowest_split['end_m']}m ({slowest_split['mean_speed_mps']:.3f} m/s)",
                    "episode_return": round(rec["episode_return"], 4),
                    "mean_max_q": round(rec["mean_max_q"], 4),
                    "mean_q_margin": round(rec["mean_q_margin"], 4),
                    "action_entropy_bits": round(rec["action_entropy_bits"], 4),
                    "unique_actions": rec["unique_actions"],
                    "budget_end_distance_m": round(float(row["budget_end_distance_m"]), 4),
                    "budget_end_success": row["budget_end_success"],
                    "sha256_ok": sha_ok,
                    "replay_dll_ok": replay_dll_ok,
                    "robust_sr_eps001": round(sum(1 for x in robust_stats[0.01] if x["success"]) / perturb_episodes, 4),
                    "robust_sr_eps002": round(sum(1 for x in robust_stats[0.02] if x["success"]) / perturb_episodes, 4),
                    "robust_sr_eps005": round(sum(1 for x in robust_stats[0.05] if x["success"]) / perturb_episodes, 4),
                    "robust_mean_dist_eps005": round(statistics.mean(x["distance"] for x in robust_stats[0.05]), 4),
                }
            )
            verification_records.append(
                {
                    "seed": seed,
                    "delivery_model": delivery_rel,
                    "sha256_ok": sha_ok,
                    "replay_dll_ok": replay_dll_ok,
                    "replay_crc32": replay_info["crc32"],
                }
            )
            print(
                f"[Model Seed {seed}] distance={rec['distance']:.2f}m, time={rec['sim_time']:.2f}s, "
                f"steps={rec['steps']}, eps0.01_sr={model_summary_rows[-1]['robust_sr_eps001']:.2f}, "
                f"eps0.05_sr={model_summary_rows[-1]['robust_sr_eps005']:.2f}"
            )

        # Group B: Random baselines (20 episodes each for AR=1 and AR=8 on v3a_f10).
        env_rand = get_env(68, "v3a_f10", 120.0)
        for ar in (1, 8):
            for r_seed in range(20):
                res = run_episode(
                    env_rand,
                    network=None,
                    action_repeat=ar,
                    epsilon=1.0,
                    action_seed=r_seed,
                    record_frames=False,
                )
                rec = res["episode_record"]
                episode_counter += 1
                all_episodes.append(
                    {
                        "episode": episode_counter,
                        "group": f"random_ar{ar}",
                        "model_id": f"random_ar{ar}",
                        "seed_label": f"rand_{r_seed}",
                        "run_name": f"random_baseline_ar{ar}",
                        "checkpoint_path": "",
                        "state_dim": 68,
                        "state_encoding": STATE_ENCODING,
                        "reward_mode": "v3a_f10",
                        "action_repeat": ar,
                        "epsilon": 1.0,
                        **rec,
                    }
                )

        # Group C: Early smoke checkpoint (strict metadata validation).
        smoke_status: dict = {"checkpoint": "output/dqn/smoke68_seed1/model.pt", "evaluated": False}
        if SMOKE_CKPT.exists():
            try:
                smoke_net, smoke_cfg, _ = load_network_from_checkpoint(SMOKE_CKPT)
                smoke_ar = int(smoke_cfg.get("action_repeat", 1))
                smoke_env = get_env(smoke_cfg["state_dim"], smoke_cfg["reward_mode"], float(smoke_cfg["time_limit"]))
                s_res = run_episode(
                    smoke_env,
                    network=smoke_net,
                    action_repeat=smoke_ar,
                    epsilon=0.0,
                    action_seed=None,
                    record_frames=False,
                )
                s_rec = s_res["episode_record"]
                episode_counter += 1
                all_episodes.append(
                    {
                        "episode": episode_counter,
                        "group": "smoke68_early",
                        "model_id": "smoke68_seed1",
                        "seed_label": "seed1",
                        "run_name": smoke_cfg["run_name"],
                        "checkpoint_path": "output/dqn/smoke68_seed1/model.pt",
                        "state_dim": smoke_cfg["state_dim"],
                        "state_encoding": smoke_cfg["state_encoding"],
                        "reward_mode": smoke_cfg["reward_mode"],
                        "action_repeat": smoke_ar,
                        "epsilon": 0.0,
                        **s_rec,
                    }
                )
                smoke_status.update({"evaluated": True, "action_repeat": smoke_ar, "distance": s_rec["distance"]})
            except Exception as exc:
                smoke_status["validation_error"] = str(exc)
        else:
            smoke_status["validation_error"] = "Checkpoint file not found."

        # Group D: Supplemental 80-d delivered checkpoints (isolated from 68-d 7-seed archive).
        state80_summary_rows: list[dict] = []
        for idx80, item in enumerate(STATE80_DELIVERIES, start=1):
            ckpt_rel = item["checkpoint"]
            replay_rel = item["replay"]
            ckpt_path = ROOT / ckpt_rel
            replay_path = ROOT / replay_rel
            if not ckpt_path.exists():
                continue
            net80, cfg80, _ = load_network_from_checkpoint(ckpt_path)
            sd80 = cfg80["state_dim"]
            rm80 = cfg80["reward_mode"]
            tl80 = float(cfg80["time_limit"])
            ar80 = int(cfg80.get("action_repeat", 8))
            env80 = get_env(sd80, rm80, tl80)

            rep80_info = verify_replay(replay_path) if replay_path.exists() else None
            g80 = run_episode(
                env80,
                network=net80,
                action_repeat=ar80,
                epsilon=0.0,
                action_seed=None,
                record_frames=True,
            )
            g80_rec = g80["episode_record"]
            episode_counter += 1
            all_episodes.append(
                {
                    "episode": episode_counter,
                    "group": "state80_greedy",
                    "model_id": item["model_id"],
                    "seed_label": item["seed_label"],
                    "run_name": cfg80.get("run_name", item["model_id"]),
                    "checkpoint_path": ckpt_rel,
                    "state_dim": sd80,
                    "state_encoding": cfg80["state_encoding"],
                    "reward_mode": rm80,
                    "action_repeat": ar80,
                    "epsilon": 0.0,
                    **g80_rec,
                }
            )
            splits80 = compute_10m_splits(800 + idx80, g80["frame_rows"])
            fastest80 = max(splits80, key=lambda x: x["mean_speed_mps"]) if splits80 else None

            eps80_summary: dict[float, tuple[float, float]] = {}
            for eps in epsilons:
                p_succ = 0
                p_dists = []
                for rep_idx in range(perturb_episodes):
                    p_seed = 80000 + idx80 * 1000 + int(round(eps * 1000)) * 100 + rep_idx
                    p_res = run_episode(
                        env80,
                        network=net80,
                        action_repeat=ar80,
                        epsilon=eps,
                        action_seed=p_seed,
                        record_frames=False,
                    )
                    p_rec = p_res["episode_record"]
                    episode_counter += 1
                    all_episodes.append(
                        {
                            "episode": episode_counter,
                            "group": "state80_perturbed",
                            "model_id": item["model_id"],
                            "seed_label": item["seed_label"],
                            "run_name": cfg80.get("run_name", item["model_id"]),
                            "checkpoint_path": ckpt_rel,
                            "state_dim": sd80,
                            "state_encoding": cfg80["state_encoding"],
                            "reward_mode": rm80,
                            "action_repeat": ar80,
                            "epsilon": eps,
                            **p_rec,
                        }
                    )
                    if p_rec["success"]:
                        p_succ += 1
                    p_dists.append(p_rec["distance"])
                eps80_summary[eps] = (
                    100.0 * p_succ / perturb_episodes if perturb_episodes > 0 else 0.0,
                    statistics.mean(p_dists) if p_dists else 0.0,
                )

            top_masks80 = [
                f"{mask_to_label(m)}({100.0 * cnt / g80_rec['decisions']:.1f}%)"
                for m, cnt in g80["action_counts"].most_common(5)
            ]
            state80_summary_rows.append(
                {
                    "model_id": item["model_id"],
                    "training_note": item["training_note"],
                    "state_dim": sd80,
                    "state_encoding": cfg80["state_encoding"],
                    "checkpoint_path": ckpt_rel,
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "replay_path": replay_rel,
                    "replay_verified": bool(rep80_info and rep80_info.get("success")),
                    "distance_m": round(g80_rec["distance"], 4),
                    "sim_time_s": round(g80_rec["sim_time"], 4),
                    "physics_frames": g80_rec["steps"],
                    "decisions": g80_rec["decisions"],
                    "mean_speed_mps": round(g80_rec["mean_speed_mps"], 4),
                    "fastest_10m_segment": f"{fastest80['start_m']}-{fastest80['end_m']}m ({fastest80['mean_speed_mps']:.3f} m/s)" if fastest80 else "",
                    "episode_return_v3af10": round(g80_rec["episode_return"], 4),
                    "success": g80_rec["success"],
                    "action_entropy_bits": round(g80_rec["action_entropy_bits"], 4),
                    "unique_actions": g80_rec["unique_actions"],
                    "top5_actions": "; ".join(top_masks80),
                    "eps_0.01_pass_rate_pct": round(eps80_summary[0.01][0], 2),
                    "eps_0.01_mean_dist_m": round(eps80_summary[0.01][1], 2),
                    "eps_0.02_pass_rate_pct": round(eps80_summary[0.02][0], 2),
                    "eps_0.02_mean_dist_m": round(eps80_summary[0.02][1], 2),
                    "eps_0.05_pass_rate_pct": round(eps80_summary[0.05][0], 2),
                    "eps_0.05_mean_dist_m": round(eps80_summary[0.05][1], 2),
                }
            )
    finally:
        for env in envs.values():
            env.close()

    # Check consistency and update replays/frame_trace.csv + replays/splits_10m.csv.
    verify_existing_replay_consistency(frames_by_seed, splits_by_seed)

    flat_frames = []
    for seed in sorted(frames_by_seed):
        for fr in frames_by_seed[seed]:
            flat_frames.append({"seed": seed, **fr})

    flat_splits = []
    for seed in sorted(splits_by_seed):
        flat_splits.extend(splits_by_seed[seed])

    if update_replays:
        write_csv(
            REPLAYS_DIR / "frame_trace.csv",
            ["seed", "physics_frame", "sim_time_s", "distance_m", "action_mask"],
            flat_frames,
        )
        write_csv(
            REPLAYS_DIR / "splits_10m.csv",
            ["seed", "start_m", "end_m", "start_frame", "end_frame", "start_time_s", "end_time_s", "elapsed_s", "mean_speed_mps"],
            flat_splits,
        )

    write_csv(
        OUT_DIR / "splits_10m_all7.csv",
        ["seed", "start_m", "end_m", "start_frame", "end_frame", "start_time_s", "end_time_s", "elapsed_s", "mean_speed_mps"],
        flat_splits,
    )

    # Action profile table across all 7 models.
    action_profile_rows = []
    for seed in sorted(action_profiles):
        total = decisions_by_seed[seed]
        for mask in range(ACTION_COUNT):
            cnt = action_profiles[seed][mask]
            action_profile_rows.append(
                {
                    "seed": seed,
                    "action_mask": mask,
                    "action_label": mask_to_label(mask),
                    "decision_count": cnt,
                    "total_decisions": total,
                    "share_pct": round(100.0 * cnt / total, 4) if total > 0 else 0.0,
                }
            )
    write_csv(
        OUT_DIR / "action_profile_all7.csv",
        ["seed", "action_mask", "action_label", "decision_count", "total_decisions", "share_pct"],
        action_profile_rows,
    )

    # Policy group summary table.
    group_specs = [
        ("random_ar1", lambda r: r["group"] == "random_ar1"),
        ("random_ar8", lambda r: r["group"] == "random_ar8"),
        ("smoke68_early", lambda r: r["group"] == "smoke68_early"),
        ("winning_greedy_all7", lambda r: r["group"] == "winning_greedy"),
        ("winning_eps_0.01", lambda r: r["group"] == "winning_perturbed" and abs(r["epsilon"] - 0.01) < 1e-9),
        ("winning_eps_0.02", lambda r: r["group"] == "winning_perturbed" and abs(r["epsilon"] - 0.02) < 1e-9),
        ("winning_eps_0.05", lambda r: r["group"] == "winning_perturbed" and abs(r["epsilon"] - 0.05) < 1e-9),
        ("state80_greedy", lambda r: r["group"] == "state80_greedy"),
        ("state80_eps_0.01", lambda r: r["group"] == "state80_perturbed" and abs(r["epsilon"] - 0.01) < 1e-9),
        ("state80_eps_0.02", lambda r: r["group"] == "state80_perturbed" and abs(r["epsilon"] - 0.02) < 1e-9),
        ("state80_eps_0.05", lambda r: r["group"] == "state80_perturbed" and abs(r["epsilon"] - 0.05) < 1e-9),
    ]
    group_summary_rows = []
    for gname, pred in group_specs:
        sub = [r for r in all_episodes if pred(r)]
        if not sub:
            continue
        dists = [float(r["distance"]) for r in sub]
        times = [float(r["sim_time"]) for r in sub]
        rets = [float(r["episode_return"]) for r in sub]
        md, sd = mean_std(dists)
        mt, st = mean_std(times)
        mr, sr_ret = mean_std(rets)
        n_succ = sum(1 for r in sub if r["success"])
        n_fail = sum(1 for r in sub if r["failed"])
        n_to = sum(1 for r in sub if not r["success"] and r["end_reason"] == "timeout")
        group_summary_rows.append(
            {
                "policy_group": gname,
                "episodes": len(sub),
                "success_count": n_succ,
                "success_rate_pct": round(100.0 * n_succ / len(sub), 2),
                "failed_rate_pct": round(100.0 * n_fail / len(sub), 2),
                "timeout_rate_pct": round(100.0 * n_to / len(sub), 2),
                "mean_distance_m": round(md, 4),
                "std_distance_m": round(sd, 4),
                "min_distance_m": round(min(dists), 4),
                "max_distance_m": round(max(dists), 4),
                "mean_sim_time_s": round(mt, 4),
                "std_sim_time_s": round(st, 4),
                "mean_return": round(mr, 4),
                "std_return": round(sr_ret, 4),
            }
        )

    # Also append archived budget-end baseline row from success_models.csv for direct comparison.
    be_dists = [float(r["budget_end_distance_m"]) for r in success_manifest]
    be_md, be_sd = mean_std(be_dists)
    group_summary_rows.append(
        {
            "policy_group": "archived_budget_end_all7",
            "episodes": len(success_manifest),
            "success_count": sum(1 for r in success_manifest if r["budget_end_success"] == "True"),
            "success_rate_pct": 0.0,
            "failed_rate_pct": 100.0,
            "timeout_rate_pct": 0.0,
            "mean_distance_m": round(be_md, 4),
            "std_distance_m": round(be_sd, 4),
            "min_distance_m": round(min(be_dists), 4),
            "max_distance_m": round(max(be_dists), 4),
            "mean_sim_time_s": "",
            "std_sim_time_s": "",
            "mean_return": "",
            "std_return": "",
        }
    )

    write_csv(
        OUT_DIR / "policy_group_summary.csv",
        list(group_summary_rows[0].keys()),
        group_summary_rows,
    )
    write_csv(OUT_DIR / "model_summary.csv", list(model_summary_rows[0].keys()), model_summary_rows)
    if state80_summary_rows:
        write_csv(
            OUT_DIR / "state80_model_summary.csv",
            list(state80_summary_rows[0].keys()),
            state80_summary_rows,
        )
        s68_g = next(r for r in group_summary_rows if r["policy_group"] == "winning_greedy_all7")
        s68_e01 = next(r for r in group_summary_rows if r["policy_group"] == "winning_eps_0.01")
        s68_e05 = next(r for r in group_summary_rows if r["policy_group"] == "winning_eps_0.05")
        s80_g = next(r for r in group_summary_rows if r["policy_group"] == "state80_greedy")
        s80_e01 = next(r for r in group_summary_rows if r["policy_group"] == "state80_eps_0.01")
        s80_e05 = next(r for r in group_summary_rows if r["policy_group"] == "state80_eps_0.05")
        comp_summary = [
            {
                "encoding_group": "68-d Delivered (7 Seeds)",
                "state_dim": 68,
                "models_evaluated": 7,
                "greedy_pass_rate_pct": s68_g["success_rate_pct"],
                "greedy_mean_dist_m": s68_g["mean_distance_m"],
                "greedy_fastest_time_s": min(float(r["sim_time_s"]) for r in model_summary_rows),
                "greedy_mean_time_s": s68_g["mean_sim_time_s"],
                "eps_0.01_pass_rate_pct": s68_e01["success_rate_pct"],
                "eps_0.01_mean_dist_m": s68_e01["mean_distance_m"],
                "eps_0.05_pass_rate_pct": s68_e05["success_rate_pct"],
                "eps_0.05_mean_dist_m": s68_e05["mean_distance_m"],
            },
            {
                "encoding_group": "80-d Delivered (2 Supplemental Models)",
                "state_dim": 80,
                "models_evaluated": len(state80_summary_rows),
                "greedy_pass_rate_pct": s80_g["success_rate_pct"],
                "greedy_mean_dist_m": s80_g["mean_distance_m"],
                "greedy_fastest_time_s": min(float(r["sim_time_s"]) for r in state80_summary_rows),
                "greedy_mean_time_s": s80_g["mean_sim_time_s"],
                "eps_0.01_pass_rate_pct": s80_e01["success_rate_pct"],
                "eps_0.01_mean_dist_m": s80_e01["mean_distance_m"],
                "eps_0.05_pass_rate_pct": s80_e05["success_rate_pct"],
                "eps_0.05_mean_dist_m": s80_e05["mean_distance_m"],
            },
        ]
        write_csv(
            OUT_DIR / "state80_vs_state68_comparison.csv",
            list(comp_summary[0].keys()),
            comp_summary,
        )

    ep_fields = list(all_episodes[0].keys())
    write_csv(OUT_DIR / "evaluation_episodes.csv", ep_fields, all_episodes)

    payload = {
        "schema_version": 2,
        "policy": "role5_model_evaluation",
        "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "game_archive_sha256": ARCHIVE_SHA256,
        "state_encoding": STATE_ENCODING,
        "observation_size": 68,
        "time_limit": 120.0,
        "physics_reset_randomized": False,
        "reward_configured": True,
        "reward_mode": "v3a_f10 (smoke68 uses baseline)",
        "verification_records": verification_records,
        "smoke_checkpoint_status": smoke_status,
        "state80_summary": state80_summary_rows,
        "total_episodes": len(all_episodes),
        "episodes": all_episodes,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "evaluation_episodes.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Generate evaluation figures.
    plot_speed_splits(splits_by_seed)
    plot_action_distribution(action_profiles, decisions_by_seed)
    plot_robustness_perturbation(all_episodes, epsilons)
    plot_68d_vs_80d_comparison(all_episodes, epsilons)

    return {
        "output_dir": str(OUT_DIR),
        "total_episodes": len(all_episodes),
        "replays_updated": update_replays,
        "smoke_status": smoke_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--perturb-episodes",
        type=int,
        default=10,
        help="Episodes per (model, epsilon) for action-noise robustness testing (default: 10).",
    )
    parser.add_argument(
        "--no-update-replays",
        action="store_true",
        help="Do not overwrite replays/frame_trace.csv and replays/splits_10m.csv.",
    )
    args = parser.parse_args()
    summary = evaluate_all(
        perturb_episodes=args.perturb_episodes,
        update_replays=not args.no_update_replays,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
