#!/usr/bin/env python3
"""Role-5 offline failure analysis across archived runs and perturbation tests.

Reads docs/experiment_index.csv, docs/success_models.csv, output/dqn/* logs,
and output/evaluation/evaluation_episodes.csv.
Writes summary tables and figures to output/failure_analysis/.
"""

from __future__ import annotations

import argparse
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
INDEX_PATH = ROOT / "docs" / "experiment_index.csv"
SUCCESS_PATH = ROOT / "docs" / "success_models.csv"
EVAL_EPISODES_PATH = ROOT / "output" / "evaluation" / "evaluation_episodes.csv"
OUT_DIR = ROOT / "output" / "failure_analysis"

TAXONOMY_ORDER = [
    "early_start_fall",
    "short_range_fall",
    "mid_course_fall",
    "hurdle_zone_fall",
    "late_course_fall",
    "finish_zone_fall",
    "timeout",
    "other_non_success",
    "success",
]

TAXONOMY_ZH = {
    "early_start_fall": "起跑跌倒 (<5m)",
    "short_range_fall": "短距跌倒 (5–25m)",
    "mid_course_fall": "中段跌倒 (25–50m)",
    "hurdle_zone_fall": "跨栏区跌倒 (50–60m)",
    "late_course_fall": "后半程跌倒 (60–95m)",
    "finish_zone_fall": "终点前跌倒 (≥95m)",
    "timeout": "超时未完赛 (timeout)",
    "other_non_success": "其他未通关",
    "success": "成功通关 (success)",
}

TAXONOMY_COLORS = {
    "early_start_fall": "#d62728",
    "short_range_fall": "#ff7f0e",
    "mid_course_fall": "#f2b701",
    "hurdle_zone_fall": "#9467bd",
    "late_course_fall": "#8c564b",
    "finish_zone_fall": "#e377c2",
    "timeout": "#1f77b4",
    "other_non_success": "#7f7f7f",
    "success": "#2ca02c",
}

STITCHED_LINEAGE = {
    1: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed1",
        "dqn_v15_resume_2500k_seed1",
    ],
    2: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed2",
    ],
    3: [
        "dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3",
    ],
    4: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed4",
        "dqn_v15_resume_2500k_seed4",
        "dqn_v16_resume_3m_seed4",
    ],
    5: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed5",
    ],
    6: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed6",
        "dqn_v15_resume_2500k_seed6",
    ],
    7: [
        "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed7",
    ],
}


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


def _f(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        return None if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return None


def _i(value: object) -> int | None:
    num = _f(value)
    return None if num is None else int(num)


def _b(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    if str(value).strip() in {"True", "true", "1"}:
        return True
    if str(value).strip() in {"False", "false", "0"}:
        return False
    return None


def infer_reward_label(row: dict) -> str:
    """Infer reward family consistently with Role-4's analyze_experiments.py."""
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


def infer_reward_family(inferred_label: str) -> str:
    """Group prototypes into clean reward families for failure-mode comparison."""
    if inferred_label in {"v3a_f10", "v3a_f10_proto"}:
        return "v3a_f10"
    if inferred_label == "baseline":
        return "baseline"
    if inferred_label in {"improved", "improved_or_prototype", "improved_time_variant"}:
        return "improved"
    if inferred_label == "gait_v2_proto":
        return "gait_v2"
    if inferred_label == "gait_v3_proto":
        return "gait_v3"
    if inferred_label == "no_posture_proto":
        return "no_posture"
    return inferred_label


def infer_stage_group(row: dict) -> str:
    version = (row.get("experiment_version") or "").strip()
    ddqn = _b(row.get("double_dqn"))
    if version == "early_unversioned":
        return "early_unversioned"
    if version in {"V2", "V3"}:
        return "V2_V3_prototypes"
    if version == "V4":
        return "V4_Double_DQN" if ddqn else "V4_Vanilla_DQN"
    if version in {"V5", "V6", "V7", "V8", "V9", "V10"}:
        return "V5_to_V10_sweeps"
    if version in {"V11", "V12", "V13", "V14", "V15", "V16"}:
        return "V11_to_V16_clearance"
    return version or "other"


def classify_episode(success: bool, end_reason: str, distance: float) -> str:
    """Classify an episode into mutually exclusive outcome/failure categories."""
    if success:
        return "success"
    reason = (end_reason or "").strip().lower()
    if reason == "timeout":
        return "timeout"
    if reason == "failed" or reason == "fail":
        if distance < 5.0:
            return "early_start_fall"
        if distance < 25.0:
            return "short_range_fall"
        if distance < 50.0:
            return "mid_course_fall"
        if distance < 60.0:
            return "hurdle_zone_fall"
        if distance < 95.0:
            return "late_course_fall"
        return "finish_zone_fall"
    return "other_non_success"


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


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


def summarize_taxonomy(records: list[dict]) -> list[dict]:
    total = len(records)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    rows = []
    for cat in TAXONOMY_ORDER:
        sub = by_cat.get(cat, [])
        dists = [r["distance"] for r in sub if r["distance"] is not None]
        times = [r["sim_time"] for r in sub if r["sim_time"] is not None]
        rows.append(
            {
                "category": cat,
                "category_zh": TAXONOMY_ZH[cat],
                "count": len(sub),
                "share_pct": round(100.0 * len(sub) / total, 4) if total else 0.0,
                "mean_distance_m": round(statistics.mean(dists), 4) if dists else "",
                "median_distance_m": round(statistics.median(dists), 4) if dists else "",
                "min_distance_m": round(min(dists), 4) if dists else "",
                "max_distance_m": round(max(dists), 4) if dists else "",
                "mean_sim_time_s": round(statistics.mean(times), 4) if times else "",
                "median_sim_time_s": round(statistics.median(times), 4) if times else "",
            }
        )
    return rows


def collect_archived_episodes(index_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Load all archived greedy evaluations and training episodes."""
    eval_records: list[dict] = []
    train_records: list[dict] = []

    for idx_row in index_rows:
        run = idx_row["run"]
        reward_label = infer_reward_label(idx_row)
        reward_family = infer_reward_family(reward_label)
        stage_group = infer_stage_group(idx_row)
        seed = _i(idx_row.get("seed"))

        eval_csv_rel = idx_row.get("evaluation_csv") or ""
        eval_json_rel = idx_row.get("evaluation_json") or ""

        if eval_csv_rel:
            for r in read_csv_rows(ROOT / eval_csv_rel):
                dist = _f(r.get("distance"))
                succ = bool(_b(r.get("success")))
                reason = r.get("end_reason") or ""
                if dist is None:
                    continue
                eval_records.append(
                    {
                        "source": "evaluation.csv",
                        "run": run,
                        "experiment_version": idx_row["experiment_version"],
                        "stage_group": stage_group,
                        "seed": seed,
                        "reward_label": reward_label,
                        "reward_family": reward_family,
                        "environment_steps": _i(r.get("environment_steps")),
                        "steps": _i(r.get("steps")),
                        "distance": dist,
                        "sim_time": _f(r.get("sim_time")),
                        "success": succ,
                        "end_reason": reason,
                        "category": classify_episode(succ, reason, dist),
                    }
                )
        elif eval_json_rel and (ROOT / eval_json_rel).exists():
            d = json.loads((ROOT / eval_json_rel).read_text(encoding="utf-8-sig"))
            dist = _f(d.get("distance"))
            succ = bool(_b(d.get("success")))
            reason = d.get("end_reason") or ""
            if dist is not None:
                eval_records.append(
                    {
                        "source": "evaluation.json",
                        "run": run,
                        "experiment_version": idx_row["experiment_version"],
                        "stage_group": stage_group,
                        "seed": seed,
                        "reward_label": reward_label,
                        "reward_family": reward_family,
                        "environment_steps": _i(d.get("training_steps")),
                        "steps": _i(d.get("steps")),
                        "distance": dist,
                        "sim_time": _f(d.get("sim_time")),
                        "success": succ,
                        "end_reason": reason,
                        "category": classify_episode(succ, reason, dist),
                    }
                )

        metrics_rel = idx_row.get("metrics_csv") or ""
        if metrics_rel:
            for r in read_csv_rows(ROOT / metrics_rel):
                dist = _f(r.get("distance"))
                succ = bool(_b(r.get("success")))
                reason = r.get("end_reason") or ""
                steps = _i(r.get("episode_steps"))
                if dist is None:
                    continue
                train_records.append(
                    {
                        "source": "metrics.csv",
                        "run": run,
                        "experiment_version": idx_row["experiment_version"],
                        "stage_group": stage_group,
                        "seed": seed,
                        "reward_label": reward_label,
                        "reward_family": reward_family,
                        "episode": _i(r.get("episode")),
                        "environment_steps": _i(r.get("environment_steps")),
                        "steps": steps,
                        "distance": dist,
                        "sim_time": (steps / 30.0) if steps is not None else None,
                        "success": succ,
                        "end_reason": reason,
                        "epsilon": _f(r.get("epsilon")),
                        "category": classify_episode(succ, reason, dist),
                    }
                )

    return eval_records, train_records


def analyze_reward_and_stage(eval_records: list[dict]) -> list[dict]:
    """Summarize failure mode breakdown across reward families and stages."""
    rows = []
    for axis_name, key_fn in (("reward_family", lambda r: r["reward_family"]), ("stage_group", lambda r: r["stage_group"])):
        grouped: dict[str, list[dict]] = defaultdict(list)
        for rec in eval_records:
            grouped[key_fn(rec)].append(rec)
        for group_val, sub in sorted(grouped.items()):
            n = len(sub)
            counts = Counter(r["category"] for r in sub)
            dists = sorted(r["distance"] for r in sub)
            p50 = float(np.percentile(dists, 50))
            p90 = float(np.percentile(dists, 90))
            rows.append(
                {
                    "group_axis": axis_name,
                    "group_name": group_val,
                    "eval_episodes": n,
                    "success_pct": round(100.0 * counts["success"] / n, 2),
                    "timeout_pct": round(100.0 * counts["timeout"] / n, 2),
                    "early_start_fall_pct": round(100.0 * counts["early_start_fall"] / n, 2),
                    "short_range_fall_pct": round(100.0 * counts["short_range_fall"] / n, 2),
                    "mid_course_fall_pct": round(100.0 * counts["mid_course_fall"] / n, 2),
                    "hurdle_zone_fall_pct": round(100.0 * counts["hurdle_zone_fall"] / n, 2),
                    "late_course_fall_pct": round(100.0 * counts["late_course_fall"] / n, 2),
                    "finish_zone_fall_pct": round(100.0 * counts["finish_zone_fall"] / n, 2),
                    "mean_distance_m": round(statistics.mean(dists), 3),
                    "p50_distance_m": round(p50, 3),
                    "p90_distance_m": round(p90, 3),
                    "max_distance_m": round(max(dists), 3),
                }
            )
    return rows


def analyze_degradation(index_rows: list[dict], success_rows: list[dict]) -> tuple[list[dict], dict[int, list[dict]]]:
    """Stitch V14->V15->V16 timelines and quantify post-clearance catastrophic forgetting."""
    index_by_run = {r["run"]: r for r in index_rows}
    success_by_seed = {int(r["seed"]): r for r in success_rows}
    degradation_rows = []
    timelines: dict[int, list[dict]] = {}

    for seed in sorted(STITCHED_LINEAGE):
        by_step: dict[int, dict] = {}
        for run_name in STITCHED_LINEAGE[seed]:
            meta = index_by_run[run_name]
            eval_path = ROOT / meta["evaluation_csv"]
            for r in read_csv_rows(eval_path):
                step = _i(r.get("environment_steps"))
                dist = _f(r.get("distance"))
                if step is None or dist is None:
                    continue
                by_step[step] = {
                    "environment_steps": step,
                    "distance": dist,
                    "sim_time": _f(r.get("sim_time")),
                    "success": bool(_b(r.get("success"))),
                    "end_reason": r.get("end_reason") or "",
                    "run": run_name,
                }
        timeline = [by_step[k] for k in sorted(by_step)]
        timelines[seed] = timeline

        passing = [p for p in timeline if p["success"]]
        first_clear = passing[0]["environment_steps"] if passing else None
        post_clear = [p for p in timeline if first_clear is not None and p["environment_steps"] >= first_clear]
        post_clear_pass = [p for p in post_clear if p["success"]]

        best_pt = max(timeline, key=lambda p: (1 if p["success"] else 0, p["distance"]))
        after_best = [p for p in timeline if p["environment_steps"] > best_pt["environment_steps"]]
        min_after_best = min((p["distance"] for p in after_best), default=best_pt["distance"])
        final_pt = timeline[-1]
        s_meta = success_by_seed[seed]

        degradation_rows.append(
            {
                "seed": seed,
                "stitched_runs": " -> ".join(STITCHED_LINEAGE[seed]),
                "first_clearance_frame": first_clear,
                "best_clearance_frame": int(s_meta["best_training_frame"]),
                "best_distance_m": round(float(s_meta["distance_m"]), 4),
                "total_evaluations": len(timeline),
                "passing_evaluations": len(passing),
                "evals_from_first_clearance": len(post_clear),
                "post_clearance_pass_rate_pct": round(100.0 * len(post_clear_pass) / len(post_clear), 2) if post_clear else 0.0,
                "min_distance_after_best_m": round(min_after_best, 4),
                "max_drop_after_best_m": round(best_pt["distance"] - min_after_best, 4),
                "budget_end_frame": final_pt["environment_steps"],
                "budget_end_distance_m": round(final_pt["distance"], 4),
                "budget_end_success": final_pt["success"],
                "budget_end_reason": final_pt["end_reason"],
            }
        )

    return degradation_rows, timelines


def analyze_perturbation_zones() -> tuple[list[dict], list[dict]]:
    """Summarize failure distance zones under epsilon action-noise evaluation."""
    if not EVAL_EPISODES_PATH.exists():
        return [], []
    rows = read_csv_rows(EVAL_EPISODES_PATH)
    pert_rows = [r for r in rows if r.get("group") == "winning_perturbed"]
    classified = []
    for r in pert_rows:
        dist = _f(r.get("distance")) or 0.0
        succ = bool(_b(r.get("success")))
        reason = r.get("end_reason") or ""
        classified.append(
            {
                "seed_label": r["seed_label"],
                "epsilon": float(r["epsilon"]),
                "action_seed": _i(r.get("action_seed")),
                "distance": dist,
                "sim_time": _f(r.get("sim_time")),
                "success": succ,
                "end_reason": reason,
                "perturbed_decisions": _i(r.get("perturbed_decisions")),
                "category": classify_episode(succ, reason, dist),
            }
        )

    summary = []
    for eps in sorted({r["epsilon"] for r in classified}):
        sub = [r for r in classified if abs(r["epsilon"] - eps) < 1e-9]
        n = len(sub)
        counts = Counter(r["category"] for r in sub)
        for cat in TAXONOMY_ORDER:
            if counts[cat] == 0 and cat == "other_non_success":
                continue
            cat_dists = [r["distance"] for r in sub if r["category"] == cat]
            summary.append(
                {
                    "epsilon": eps,
                    "total_episodes": n,
                    "category": cat,
                    "category_zh": TAXONOMY_ZH[cat],
                    "count": counts[cat],
                    "share_pct": round(100.0 * counts[cat] / n, 2),
                    "mean_distance_m": round(statistics.mean(cat_dists), 3) if cat_dists else "",
                }
            )
    return summary, classified


def build_typical_cases(
    index_rows: list[dict],
    eval_records: list[dict],
    degradation_rows: list[dict],
    pert_records: list[dict],
) -> list[dict]:
    """Extract concrete, traceable typical failure cases from logs and evaluations."""
    cases = []

    # 1. Random baseline typical fall (from evaluation_episodes.csv if present).
    if EVAL_EPISODES_PATH.exists():
        rand_rows = [r for r in read_csv_rows(EVAL_EPISODES_PATH) if r.get("group") == "random_ar8"]
        if rand_rows:
            med_row = sorted(rand_rows, key=lambda r: float(r["distance"]))[len(rand_rows) // 2]
            cases.append(
                {
                    "case_id": "CASE_01_RANDOM_START",
                    "failure_type": "无学习随机策略起跑失衡",
                    "source_ref": "output/evaluation/evaluation_episodes.csv",
                    "run_or_model": f"random_ar8 (action_seed={med_row['action_seed']})",
                    "training_frame": 0,
                    "distance_m": round(float(med_row["distance"]), 3),
                    "sim_time_s": round(float(med_row["sim_time"]), 3),
                    "end_reason": med_row["end_reason"],
                    "diagnosis": "未经过步态学习的随机四键抽样通常在 1–3 秒内前倾或后仰摔倒，无法跨出有效步幅。",
                }
            )

    # 2. Baseline reward stagnation (V4 2M baseline best vs typical failure).
    base_v4 = [r for r in eval_records if r["run"] == "dqn_v4_vanilla_baseline_ar8_2m_seed1"]
    if base_v4:
        mid_b = base_v4[len(base_v4) // 2]
        cases.append(
            {
                "case_id": "CASE_02_BASELINE_REWARD",
                "failure_type": "Baseline 稀疏分数奖励中段停滞",
                "source_ref": "output/dqn/dqn_v4_vanilla_baseline_ar8_2m_seed1/evaluation.csv",
                "run_or_model": mid_b["run"],
                "training_frame": mid_b["environment_steps"],
                "distance_m": round(mid_b["distance"], 3),
                "sim_time_s": round(mid_b["sim_time"] or 0.0, 3),
                "end_reason": mid_b["end_reason"],
                "diagnosis": "仅依赖游戏整米 score 变化与 -2 失败惩罚，在 2M 帧内缺乏平滑步态塑形，多在中段失稳摔倒。",
            }
        )

    # 3. Timeout slow-crawl case (if any in archive).
    timeouts = [r for r in eval_records if r["category"] == "timeout"]
    if timeouts:
        rep_to = sorted(timeouts, key=lambda r: r["distance"])[len(timeouts) // 2]
        cases.append(
            {
                "case_id": "CASE_03_TIMEOUT_SLOW_GAIT",
                "failure_type": "120 秒仿真超时（低速磨蹭/未完赛）",
                "source_ref": f"output/dqn/{rep_to['run']}/evaluation.csv",
                "run_or_model": rep_to["run"],
                "training_frame": rep_to["environment_steps"],
                "distance_m": round(rep_to["distance"], 3),
                "sim_time_s": round(rep_to["sim_time"] or 120.0, 3),
                "end_reason": rep_to["end_reason"],
                "diagnosis": "智能体学会了不摔倒的保守拖步姿态，但推进速度低于 0.83 m/s，120 秒时限耗尽仍未抵达 100m 沙坑。",
            }
        )

    # 4. Hurdle zone fall (50-60m) in V4 v3a_f10.
    hurdle_falls = [
        r
        for r in eval_records
        if r["category"] == "hurdle_zone_fall" and r["experiment_version"] == "V4" and r["reward_family"] == "v3a_f10"
    ]
    if hurdle_falls:
        hf = sorted(hurdle_falls, key=lambda r: r["distance"])[len(hurdle_falls) // 2]
        cases.append(
            {
                "case_id": "CASE_04_HURDLE_50M_FALL",
                "failure_type": "50m 跨栏障碍区绊倒",
                "source_ref": f"output/dqn/{hf['run']}/evaluation.csv",
                "run_or_model": hf["run"],
                "training_frame": hf["environment_steps"],
                "distance_m": round(hf["distance"], 3),
                "sim_time_s": round(hf["sim_time"] or 0.0, 3),
                "end_reason": hf["end_reason"],
                "diagnosis": "50m 处存在跨栏障碍，高速跑姿若未及时抬腿越栏或落地重心前冲，会在 50–60m 区间集中绊倒。",
            }
        )

    # 5. Near-finish fall (V14 Seed 6 @ 1,890,000 frames: 99.8m!).
    v14_s6 = [
        r
        for r in eval_records
        if r["run"] == "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed6" and r["environment_steps"] == 1890000
    ]
    if v14_s6:
        nf = v14_s6[0]
        cases.append(
            {
                "case_id": "CASE_05_FINISH_ZONE_99M",
                "failure_type": "百米冲线/沙坑起跳区跌倒 (99.8m)",
                "source_ref": "output/dqn/dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed6/evaluation.csv",
                "run_or_model": nf["run"],
                "training_frame": nf["environment_steps"],
                "distance_m": round(nf["distance"], 3),
                "sim_time_s": round(nf["sim_time"] or 0.0, 3),
                "end_reason": nf["end_reason"],
                "diagnosis": "已跑过 99m 但未能在沙坑前完成有效起跳落地（jump_landed=False 而 failed=True），因此不计通关。",
            }
        )

    # 6. Catastrophic post-clearance forgetting (Seed 7 budget-end drop 100.2m -> 13.5m).
    s7_deg = next((d for d in degradation_rows if d["seed"] == 7), None)
    if s7_deg:
        cases.append(
            {
                "case_id": "CASE_06_CATASTROPHIC_FORGETTING",
                "failure_type": "通关后继续训练导致策略崩溃退化",
                "source_ref": "output/dqn/dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed7/evaluation.csv",
                "run_or_model": "dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed7",
                "training_frame": s7_deg["budget_end_frame"],
                "distance_m": s7_deg["budget_end_distance_m"],
                "sim_time_s": "",
                "end_reason": s7_deg["budget_end_reason"],
                "diagnosis": "1,990,000 帧刚通关（100.2m），仅继续训练 10,000 帧至 2,000,000 帧即退化到 13.5m 摔倒；说明固定 ε 探索与持续 Q 更新会覆盖稀有通关步态。",
            }
        )

    # 7. Perturbation-induced failure on winning policy.
    pert_fails = [r for r in pert_records if not r["success"]]
    if pert_fails:
        # Pick a representative hurdle or mid-course perturbation failure on Seed 4 or Seed 6 if available.
        preferred = [r for r in pert_fails if r["seed_label"] in ("seed4", "seed6")]
        pf = sorted(preferred or pert_fails, key=lambda r: r["distance"])[len(preferred or pert_fails) // 2]
        cases.append(
            {
                "case_id": "CASE_07_ACTION_NOISE_FALL",
                "failure_type": "轻微动作噪声触发确定性策略失稳",
                "source_ref": "output/evaluation/evaluation_episodes.csv",
                "run_or_model": f"{pf['seed_label']}_best (eps={pf['epsilon']}, action_seed={pf['action_seed']})",
                "training_frame": "",
                "distance_m": round(pf["distance"], 3),
                "sim_time_s": round(pf["sim_time"] or 0.0, 3),
                "end_reason": pf["end_reason"],
                "diagnosis": f"仅发生 {pf['perturbed_decisions']} 次随机按键偏离即导致重心崩溃（于 {pf['distance']:.1f}m 处 {pf['end_reason']}），说明单轨迹贪心策略对状态扰动较为敏感。",
            }
        )

    return cases


def plot_failure_distance_distribution(eval_records: list[dict], summary_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    failed_dists = [r["distance"] for r in eval_records if not r["success"] and r["end_reason"] == "failed"]
    timeout_dists = [r["distance"] for r in eval_records if not r["success"] and r["end_reason"] == "timeout"]
    bins = np.arange(0, 110, 5)
    ax1.hist(
        [failed_dists, timeout_dists],
        bins=bins,
        stacked=True,
        color=["#e45756", "#1f77b4"],
        label=[f"摔倒失败 failed (n={len(failed_dists)})", f"超时未完赛 timeout (n={len(timeout_dists)})"],
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.axvline(50.0, color="#6a3d9a", linestyle="--", linewidth=1.3, label="50m 跨栏位置")
    ax1.axvline(100.0, color="#2ca02c", linestyle="--", linewidth=1.3, label="100m 终点线")
    ax1.set_xlabel("评估结束距离（m）")
    ax1.set_ylabel("归档贪心评估次数")
    ax1.set_title("全量归档贪心评估的未通关距离分布")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.4)

    ordered = [r for r in summary_rows if r["count"] > 0]
    labels = [r["category_zh"] for r in ordered]
    shares = [r["share_pct"] for r in ordered]
    colors = [TAXONOMY_COLORS[r["category"]] for r in ordered]
    y = np.arange(len(ordered))
    bars = ax2.barh(y, shares, color=colors)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("占全部归档评估的比例（%）")
    ax2.set_title(f"归档贪心评估结果分类统计（共 {len(eval_records)} 次）")
    ax2.set_xlim(0, max(shares) * 1.25 if shares else 100)
    for bar, r in zip(bars, ordered):
        ax2.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{r['share_pct']:.1f}% ({r['count']})",
            va="center",
            fontsize=8.5,
        )
    ax2.grid(True, axis="x", linestyle=":", alpha=0.4)

    savefig(OUT_DIR / "fig_failure_distance_distribution.png")


def plot_failure_modes_by_reward(eval_records: list[dict]) -> None:
    families = ["baseline", "improved", "gait_v2", "gait_v3", "no_posture", "v3a_f10"]
    family_labels = {
        "baseline": "baseline\n(稀疏分数)",
        "improved": "improved\n(基础位移+姿态)",
        "gait_v2": "gait_v2\n(步态加分)",
        "gait_v3": "gait_v3\n(步态折减)",
        "no_posture": "no_posture\n(消融无姿态)",
        "v3a_f10": "v3a_f10\n(最终通关方案)",
    }

    present = [fam for fam in families if any(r["reward_family"] == fam for r in eval_records)]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(present))
    bottoms = np.zeros(len(present))

    for cat in TAXONOMY_ORDER:
        vals = []
        for fam in present:
            sub = [r for r in eval_records if r["reward_family"] == fam]
            cnt = sum(1 for r in sub if r["category"] == cat)
            vals.append(100.0 * cnt / len(sub) if sub else 0.0)
        if max(vals) <= 0:
            continue
        ax.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.58,
            color=TAXONOMY_COLORS[cat],
            label=TAXONOMY_ZH[cat],
            edgecolor="white",
            linewidth=0.4,
        )
        bottoms += np.array(vals)

    xticks_labels = []
    for fam in present:
        n = sum(1 for r in eval_records if r["reward_family"] == fam)
        xticks_labels.append(f"{family_labels[fam]}\n(n={n})")
    ax.set_xticks(x)
    ax.set_xticklabels(xticks_labels, fontsize=8.8)
    ax.set_ylabel("评估结果占比（%）")
    ax.set_ylim(0, 105)
    ax.set_title("不同奖励设计的评估结果与失败模式分布对比")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    savefig(OUT_DIR / "fig_failure_modes_by_reward.png")


def plot_degradation_timelines(timelines: dict[int, list[dict]], degradation_rows: list[dict]) -> None:
    deg_by_seed = {r["seed"]: r for r in degradation_rows}
    seeds = sorted(timelines)
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.6), sharex=False, sharey=True)
    axes_flat = list(axes.flat)

    for idx, seed in enumerate(seeds):
        ax = axes_flat[idx]
        tl = timelines[seed]
        xs = [p["environment_steps"] / 1e6 for p in tl]
        ys = [p["distance"] for p in tl]
        ax.plot(xs, ys, color="#4C78A8", linewidth=1.1, alpha=0.9, label="贪心评估距离")

        succ_pts = [p for p in tl if p["success"]]
        if succ_pts:
            ax.scatter(
                [p["environment_steps"] / 1e6 for p in succ_pts],
                [p["distance"] for p in succ_pts],
                color="#2ca02c",
                marker="*",
                s=55,
                zorder=4,
                label="通关评估点",
            )
        end_pt = tl[-1]
        ax.scatter(
            [end_pt["environment_steps"] / 1e6],
            [end_pt["distance"]],
            color="#d62728",
            marker="X",
            s=60,
            zorder=5,
            label="预算末尾失败",
        )
        ax.axhline(100.0, color="#2ca02c", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axhline(50.0, color="#ff7f0e", linestyle=":", linewidth=0.9, alpha=0.6)
        d = deg_by_seed[seed]
        ax.set_title(
            f"Seed {seed}（通关 {d['passing_evaluations']}/{d['total_evaluations']} | 末尾 {d['budget_end_distance_m']:.1f}m）",
            fontsize=9.5,
        )
        ax.set_ylim(0, 112)
        ax.grid(True, linestyle=":", alpha=0.35)
        if idx >= 4:
            ax.set_xlabel("训练物理帧（百万帧 M）", fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel("评估距离（m）", fontsize=8.5)

    # Use the 8th subplot for summary legend & takeaway text.
    ax_leg = axes_flat[7]
    ax_leg.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper center", fontsize=9.5, frameon=True)
    ax_leg.text(
        0.05,
        0.42,
        "核心发现（灾难性遗忘）：\n"
        "• 全部 7 个成功 Seed 均在训练\n"
        "  预算结束前出现策略退化\n"
        "• 通关后继续更新网络会覆盖\n"
        "  稀有高速步态（最低跌至 13.5m）\n"
        "• 必须保存过程最优 best_model.pt\n"
        "  而非直接取预算终点权重",
        fontsize=8.8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.suptitle("Seed 1–7 拼接训练评估曲线：通关点与预算末尾策略退化对比", fontsize=12.5)
    savefig(OUT_DIR / "fig_policy_degradation_timeline.png")


def plot_perturbation_failure_zones(pert_records: list[dict]) -> None:
    if not pert_records:
        return
    epsilons = sorted({r["epsilon"] for r in pert_records})
    cats = [c for c in TAXONOMY_ORDER if any(r["category"] == c for r in pert_records)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(epsilons))
    bottoms = np.zeros(len(epsilons))
    for cat in cats:
        vals = []
        for eps in epsilons:
            sub = [r for r in pert_records if abs(r["epsilon"] - eps) < 1e-9]
            vals.append(100.0 * sum(1 for r in sub if r["category"] == cat) / len(sub))
        ax1.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.5,
            color=TAXONOMY_COLORS[cat],
            label=TAXONOMY_ZH[cat],
            edgecolor="white",
            linewidth=0.4,
        )
        bottoms += np.array(vals)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"ε = {e}" for e in epsilons])
    ax1.set_ylabel("试验占比（%）")
    ax1.set_ylim(0, 105)
    ax1.set_title("7 份通关模型在动作噪声下的结果与跌倒区分布")
    ax1.legend(fontsize=8, bbox_to_anchor=(0.5, -0.14), loc="upper center", ncol=2)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    fail_dists = [r["distance"] for r in pert_records if not r["success"]]
    bins = np.arange(0, 105, 5)
    ax2.hist(fail_dists, bins=bins, color="#e45756", edgecolor="white", alpha=0.88)
    ax2.axvline(50.0, color="#6a3d9a", linestyle="--", linewidth=1.3, label="50m 跨栏区")
    ax2.axvline(100.0, color="#2ca02c", linestyle="--", linewidth=1.3, label="100m 终点线")
    ax2.set_xlabel("噪声导致跌倒的位置（m）")
    ax2.set_ylabel("失败局数")
    ax2.set_title(f"噪声扰动失败局的距离分布（共 {len(fail_dists)} 局失败）")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.4)

    savefig(OUT_DIR / "fig_perturbation_failure_zones.png")


def run_failure_analysis() -> dict:
    configure_fonts()
    index_rows = read_csv_rows(INDEX_PATH)
    success_rows = read_csv_rows(SUCCESS_PATH)

    eval_records, train_records = collect_archived_episodes(index_rows)
    eval_summary = summarize_taxonomy(eval_records)
    train_summary = summarize_taxonomy(train_records)
    reward_stage_rows = analyze_reward_and_stage(eval_records)
    degradation_rows, timelines = analyze_degradation(index_rows, success_rows)
    pert_summary, pert_records = analyze_perturbation_zones()
    typical_cases = build_typical_cases(index_rows, eval_records, degradation_rows, pert_records)

    write_csv(OUT_DIR / "failure_eval_modes_summary.csv", list(eval_summary[0].keys()), eval_summary)
    write_csv(OUT_DIR / "failure_train_modes_summary.csv", list(train_summary[0].keys()), train_summary)
    write_csv(OUT_DIR / "failure_by_reward_and_stage.csv", list(reward_stage_rows[0].keys()), reward_stage_rows)
    write_csv(OUT_DIR / "degradation_seed1_to_7.csv", list(degradation_rows[0].keys()), degradation_rows)
    if pert_summary:
        write_csv(OUT_DIR / "perturbation_failure_zones.csv", list(pert_summary[0].keys()), pert_summary)
    if typical_cases:
        write_csv(OUT_DIR / "typical_failure_cases.csv", list(typical_cases[0].keys()), typical_cases)

    plot_failure_distance_distribution(eval_records, eval_summary)
    plot_failure_modes_by_reward(eval_records)
    plot_degradation_timelines(timelines, degradation_rows)
    plot_perturbation_failure_zones(pert_records)

    return {
        "output_dir": str(OUT_DIR),
        "archived_eval_episodes": len(eval_records),
        "archived_train_episodes": len(train_records),
        "perturbation_episodes": len(pert_records),
        "typical_cases_count": len(typical_cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    summary = run_failure_analysis()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
