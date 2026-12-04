"""随机按键检查及原始逐局记录，不是模型评估或奖励设计。"""

import csv
import json
import random

from environment import RunningEnv
from project_setup import ARCHIVE_SHA256, ROOT, SOURCE_COMMIT, prepare_game
from state_encoder import get_state_encoder


def run_random(episodes=3, seed=0, max_steps=300, run_name="random_demo", state_dim=68):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("episodes 必须是正整数。")
    if not run_name or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in run_name):
        raise ValueError("run_name 只使用英文字母、数字、下划线和连字符。")

    target = ROOT / "output" / "random" / run_name
    if target.exists():
        raise FileExistsError("这个运行名称已经存在，请换一个 run_name，避免覆盖记录。")
    env = RunningEnv(prepare_game(), encode_state=get_state_encoder(state_dim), max_steps=max_steps)
    rows = []
    try:
        for episode in range(episodes):
            action_seed = seed + episode
            rng = random.Random(action_seed)
            state, info = env.reset()
            done = False
            while not done:
                state, reward, terminated, truncated, info = env.step(rng.randrange(16))
                done = terminated or truncated
            rows.append({
                "episode": episode + 1,
                "action_seed": action_seed,
                "steps": info["steps"],
                "distance": info["distance"],
                "sim_time": info["time"],
                "episode_return": None,
                "success": info["success"],
                "failed": info["failed"],
                "terminated": terminated,
                "truncated": truncated,
                "completed": info["completed"],
                "end_reason": info["end_reason"],
            })
            print("第", episode + 1, "局：", info["end_reason"], "距离：", info["distance"])
    finally:
        env.close()

    target.mkdir(parents=True)
    result = {
        "schema_version": 2,
        "policy": "random_actions_interface_check",
        "run_name": run_name,
        "source_commit": SOURCE_COMMIT,
        "game_archive_sha256": ARCHIVE_SHA256,
        "seed": seed,
        "requested_episodes": episodes,
        "max_steps": max_steps,
        "time_limit": env.time_limit,
        "physics_reset_randomized": False,
        "reward_configured": False,
        "state_encoding": info["state_encoding"],
        "observation_size": env.observation_size,
        "episodes": rows,
    }
    (target / "episodes.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (target / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target
