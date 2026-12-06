"""Train and check a DQN policy for the classic running game."""

import argparse
import csv
import json
import re
from contextlib import closing
from copy import deepcopy
from math import isfinite
from pathlib import Path
from random import Random
from sys import version_info
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from environment import RunningEnv
from project_setup import prepare_game
from reward import get_reward_function
from state_encoder import STATE_ENCODING, STATE_ENCODING_80, get_state_encoder


OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "dqn"
ENCODINGS = {68: STATE_ENCODING, 80: STATE_ENCODING_80}
HIDDEN_SIZE = 128
BATCH_SIZE = 64
REPLAY_CAPACITY = 50_000
WARMUP_STEPS = 1_000
UPDATE_INTERVAL = 4
TARGET_INTERVAL = 500
LEARNING_RATE = 3e-4
GAMMA = 0.99
FINAL_EPSILON = 0.05
TIME_LIMIT = 120.0
METRIC_FIELDS = (
    "episode", "environment_steps", "episode_steps", "distance", "episode_return",
    "success", "end_reason", "epsilon", "mean_loss",
)


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool
    truncated: bool
    end_reason: str


def build_q_network(state_dim: int, action_count: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(state_dim, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, action_count),
    )


def collect_step(env: RunningEnv, state: np.ndarray, action: int) -> tuple[Transition, dict]:
    next_state, reward, terminated, truncated, info = env.step(action)
    return Transition(
        state, action, reward, next_state, terminated, truncated, info["end_reason"],
    ), info


def collect_random_experience(env: RunningEnv, steps: int, rng: Random) -> list[Transition]:
    """Collect random game transitions, starting from a fresh episode."""
    env.check_training_ready()
    state, _ = env.reset()
    replay = []

    for _ in range(steps):
        transition, _ = collect_step(env, state, rng.randrange(env.action_space_n))
        replay.append(transition)

        if transition.terminated or transition.truncated:
            state, _ = env.reset()
        else:
            state = transition.next_state

    return replay


def dqn_update(online, target, optimizer, batch: list[Transition], gamma: float = GAMMA) -> float:
    states = torch.from_numpy(np.stack([item.state for item in batch]))
    next_states = torch.from_numpy(np.stack([item.next_state for item in batch]))
    actions = torch.tensor([item.action for item in batch], dtype=torch.int64)
    rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32)
    # The game deadline ends the task, while an external step cap leaves a continuation.
    terminal = torch.tensor([item.terminated or item.end_reason == "timeout" for item in batch])

    current_q = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        expected_q = rewards + gamma * target(next_states).max(dim=1).values * (~terminal)
    loss = nn.functional.smooth_l1_loss(current_q, expected_q)
    loss_value = loss.item()
    if not isfinite(loss_value):
        raise RuntimeError("训练损失出现非有限数值。")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss_value


def make_env(state_dim: int, reward_mode: str, time_limit: float = TIME_LIMIT) -> RunningEnv:
    return RunningEnv(
        prepare_game(),
        encode_state=get_state_encoder(state_dim),
        reward_fn=get_reward_function(reward_mode),
        time_limit=time_limit,
    )


def greedy_action(network: nn.Module, state: np.ndarray) -> int:
    with torch.inference_mode():
        return network(torch.from_numpy(state)).argmax().item()


def run_interface_check() -> None:
    with closing(make_env(68, "baseline")) as env:
        env.check_training_ready()
        state, before = env.reset()

        torch.manual_seed(1)
        q_net = build_q_network(state.shape[0], env.action_space_n)
        q_net.eval()
        with torch.inference_mode():
            q_values = q_net(torch.from_numpy(state))
            action = q_values.argmax().item()

        next_state, reward, _, _, after = env.step(action)
        print("状态形状", state.shape, "→", next_state.shape)
        print("Q 值形状", q_values.shape, "选中的动作", action)
        print("游戏分数", before["score"], "→", after["score"])
        print("奖励", reward, "结束原因", after["end_reason"])


def train(state_dim: int, reward_mode: str, seed: int, total_steps: int, run_name: str) -> dict:
    if total_steps < WARMUP_STEPS:
        raise ValueError(f"训练预算至少需要 {WARMUP_STEPS} 个环境步，才能执行更新。")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("运行名只能包含英文字母、数字、下划线或连字符。")

    rng = Random(seed)
    torch.manual_seed(seed)
    output = OUTPUT_DIR / run_name
    started_at = perf_counter()

    with closing(make_env(state_dim, reward_mode)) as env:
        env.check_training_ready()
        state, initial_info = env.reset()
        online = build_q_network(state_dim, env.action_space_n)
        target = deepcopy(online).eval()
        optimizer = torch.optim.Adam(online.parameters(), lr=LEARNING_RATE)
        initial_weights = [param.detach().clone() for param in online.parameters()]
        config = {
            "run_name": run_name, "state_dim": state_dim, "state_encoding": initial_info["state_encoding"],
            "reward_mode": reward_mode, "action_dim": env.action_space_n, "seed": seed,
            "hidden_sizes": [HIDDEN_SIZE, HIDDEN_SIZE], "total_steps": total_steps,
            "warmup_steps": WARMUP_STEPS, "update_interval": UPDATE_INTERVAL,
            "target_interval": TARGET_INTERVAL, "replay_capacity": REPLAY_CAPACITY,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "gamma": GAMMA,
            "epsilon_start": 1.0, "epsilon_end": FINAL_EPSILON, "time_limit": TIME_LIMIT,
            "timeout_is_terminal_for_learning": True,
            "python": ".".join(map(str, version_info[:3])), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": "cpu",
        }
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        replay = []
        episodes = updates = 0
        episode_return = 0.0
        losses = []
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=METRIC_FIELDS)
            writer.writeheader()

            for step in range(1, total_steps + 1):
                progress = max(0, step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
                epsilon = 1.0 - (1.0 - FINAL_EPSILON) * progress
                action = rng.randrange(env.action_space_n) if rng.random() < epsilon else greedy_action(online, state)
                item, info = collect_step(env, state, action)
                episode_return += item.reward
                if len(replay) < REPLAY_CAPACITY:
                    replay.append(item)
                else:
                    replay[(step - 1) % REPLAY_CAPACITY] = item

                if step >= WARMUP_STEPS and step % UPDATE_INTERVAL == 0:
                    losses.append(dqn_update(online, target, optimizer, rng.sample(replay, BATCH_SIZE)))
                    updates += 1
                if step % TARGET_INTERVAL == 0:
                    target.load_state_dict(online.state_dict())

                if item.terminated or item.truncated:
                    episodes += 1
                    writer.writerow({
                        "episode": episodes, "environment_steps": step, "episode_steps": info["steps"],
                        "distance": info["distance"], "episode_return": episode_return,
                        "success": info["success"], "end_reason": item.end_reason, "epsilon": epsilon,
                        "mean_loss": sum(losses) / len(losses) if losses else "",
                    })
                    episode_return = 0.0
                    losses.clear()
                    if step < total_steps:
                        state, _ = env.reset()
                else:
                    state = item.next_state

        if not any(not torch.equal(param, start) for param, start in zip(online.parameters(), initial_weights)):
            raise RuntimeError("短跑结束后网络权重没有改变。")
        torch.save({"model": online.state_dict(), "config": config, "environment_steps": total_steps}, output / "model.pt")

    return {
        "run_name": run_name, "environment_steps": total_steps, "optimizer_updates": updates,
        "completed_episodes": episodes, "seconds": round(perf_counter() - started_at, 2),
    }


def check_model(checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    state_dim = config["state_dim"]
    if ENCODINGS.get(state_dim) != config["state_encoding"] or state_dim not in ENCODINGS:
        raise ValueError("检查点中的状态编码和维数不匹配。")
    if config["hidden_sizes"] != [HIDDEN_SIZE, HIDDEN_SIZE]:
        raise ValueError("检查点中的隐藏层配置和当前网络不匹配。")

    with closing(make_env(state_dim, config["reward_mode"], config["time_limit"])) as env:
        state, info = env.reset()
        if env.action_space_n != config["action_dim"] or state.shape != (state_dim,):
            raise ValueError("检查点中的状态或动作维数和环境不匹配。")
        online = build_q_network(state_dim, env.action_space_n).eval()
        online.load_state_dict(checkpoint["model"])

        episode_return = 0.0
        while True:
            item, info = collect_step(env, state, greedy_action(online, state))
            episode_return += item.reward
            if item.terminated or item.truncated:
                break
            state = item.next_state

    return {
        "run_name": config["run_name"], "state_encoding": config["state_encoding"],
        "reward_mode": config["reward_mode"], "training_steps": checkpoint["environment_steps"],
        "steps": info["steps"], "distance": info["distance"], "sim_time": info["time"],
        "episode_return": episode_return, "success": info["success"], "end_reason": info["end_reason"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="训练并保存模型和逐局日志")
    training.add_argument("--state-dim", type=int, choices=tuple(ENCODINGS), default=68)
    training.add_argument("--reward", choices=("baseline", "improved"), default="baseline")
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--total-steps", type=int, default=10_000)
    training.add_argument("--run-name", required=True)
    verification = commands.add_parser("check-model", help="重载检查点并用贪心策略完成一局")
    verification.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "train":
        result = train(args.state_dim, args.reward, args.seed, args.total_steps, args.run_name)
    elif args.command == "check-model":
        result = check_model(args.checkpoint)
    else:
        run_interface_check()
        return
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
