"""Build, train, and evaluate DQN models for the running game."""

import argparse
import csv
import json
import re
from collections import deque
from contextlib import closing
from copy import deepcopy
from math import isfinite, pi
from pathlib import Path
from random import Random
from statistics import median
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
GAMMA = 0.99
BATCH_SIZE = 64
REPLAY_CAPACITY = 50_000
WARMUP_STEPS = 1_000
UPDATE_INTERVAL = 4
TARGET_INTERVAL = 500
LEARNING_RATE = 3e-4
FINAL_EPSILON = 0.05
TIME_LIMIT = 120.0
PROGRESS_INTERVAL = 10_000
TRAINING_STATE_VERSION = 1
SCALING_OPTIONS = ("scale_distances", "normalize_features", "partial_feature_scaling")
METRIC_FIELDS = (
    "episode", "environment_steps", "episode_steps", "distance", "episode_return",
    "success", "end_reason", "epsilon", "mean_loss", "agent_decisions", "optimizer_updates",
)


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool
    truncated: bool
    end_reason: str
    frames: int = 1


class ObservationScaling(nn.Module):
    def __init__(self, divisors: torch.Tensor):
        super().__init__()
        self.register_buffer("divisors", divisors)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return state / self.divisors


def feature_divisors(state_dim: int, *, task_only: bool = False) -> torch.Tensor:
    # Velocity scales round up the pooled absolute 95th percentiles (4.84 and 3.54).
    if state_dim == 68:
        body = (15.0, 15.0, pi, 5.0, 4.0)
    elif state_dim == 80:
        body = (15.0, 15.0, 1.0, 1.0, 5.0, 4.0)
    else:
        raise ValueError("Feature normalization requires the 68- or 80-dimensional state encoding.")

    # Score, elapsed time, relative hurdle and finish distances, and four flags.
    task = (100.0, TIME_LIMIT, 1000.0, 1000.0, 1.0, 1.0, 1.0, 1.0)
    if task_only:
        body = (1.0,) * len(body)
    return torch.tensor(body * 12 + task, dtype=torch.float32)


def build_q_network(
    state_dim: int, action_count: int, *, scale_distances: bool = False,
    normalize_features: bool = False, partial_feature_scaling: bool = False,
) -> nn.Sequential:
    """Return one Q value for each available action."""
    if sum((scale_distances, normalize_features, partial_feature_scaling)) > 1:
        raise ValueError("Choose at most one input scaling mode.")

    layers = [
        nn.Linear(state_dim, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, action_count),
    ]
    if normalize_features or partial_feature_scaling:
        divisors = feature_divisors(state_dim, task_only=partial_feature_scaling)
        layers.insert(0, ObservationScaling(divisors))
    elif scale_distances:
        divisors = torch.ones(state_dim)
        divisors[-6:-4] = 100.0
        layers.insert(0, ObservationScaling(divisors))
    return nn.Sequential(*layers)


def greedy_action(network: nn.Module, state: np.ndarray) -> int:
    with torch.inference_mode():
        return network(torch.from_numpy(state)).argmax().item()


def collect_step(env: RunningEnv, state: np.ndarray, action: int) -> tuple[Transition, dict]:
    next_state, reward, terminated, truncated, info = env.step(action)
    transition = Transition(
        state, action, reward, next_state, terminated, truncated, info["end_reason"],
    )
    return transition, info


def n_step_transition(steps: deque[Transition], gamma: float) -> Transition:
    """Combine consecutive decisions, discounting by elapsed physics frames."""
    first = steps[0]
    if len(steps) == 1:
        return first

    reward = 0.0
    frames = 0
    for item in steps:
        reward += gamma ** frames * item.reward
        frames += item.frames
    last = steps[-1]
    return Transition(
        first.state, first.action, reward, last.next_state,
        last.terminated, last.truncated, last.end_reason, frames,
    )


def dqn_update(
    online, target, optimizer, batch: list[Transition], gamma: float = GAMMA,
    *, double_dqn: bool = False, grad_clip_norm: float | None = None,
    gradient_norms: list[float] | None = None,
) -> float:
    """Update the online network from one replay batch."""
    states = torch.from_numpy(np.stack([item.state for item in batch]))
    next_states = torch.from_numpy(np.stack([item.next_state for item in batch]))
    actions = torch.tensor([item.action for item in batch], dtype=torch.int64)
    rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32)
    discounts = torch.tensor([gamma ** item.frames for item in batch], dtype=torch.float32)

    # The 120-second game deadline is terminal. An external step cap is not.
    terminal = torch.tensor(
        [item.terminated or item.end_reason == "timeout" for item in batch],
        dtype=torch.bool,
    )
    selected_q = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        target_next_q = target(next_states)
        if double_dqn:
            next_actions = online(next_states).argmax(dim=1, keepdim=True)
            next_q = target_next_q.gather(1, next_actions).squeeze(1)
        else:
            next_q = target_next_q.max(dim=1).values
        expected_q = rewards + discounts * next_q * (~terminal)

    loss = nn.functional.smooth_l1_loss(selected_q, expected_q)
    loss_value = loss.item()
    if not isfinite(loss_value):
        raise RuntimeError("DQN loss is not finite.")

    optimizer.zero_grad()
    loss.backward()
    if grad_clip_norm is not None:
        norm = nn.utils.clip_grad_norm_(online.parameters(), grad_clip_norm, error_if_nonfinite=True)
        if gradient_norms is not None:
            gradient_norms.append(norm.item())
    optimizer.step()
    return loss_value


def make_env(state_dim: int, reward_mode: str, time_limit: float = TIME_LIMIT) -> RunningEnv:
    return RunningEnv(
        prepare_game(),
        encode_state=get_state_encoder(state_dim),
        reward_fn=get_reward_function(reward_mode),
        time_limit=time_limit,
    )


def evaluation_score(episode: dict, selection_metric: str) -> tuple:
    """先保证通关，再按选定指标比较模型。"""
    if selection_metric == "success_then_time":
        if episode["success"]:
            return (True, -episode["sim_time"], episode["distance"])
        return (False, episode["distance"], 0.0)
    if selection_metric == "success_then_distance":
        return (episode["success"], episode["distance"])
    raise ValueError("Unknown model selection metric.")


def evaluate_episode(
    env: RunningEnv, network: torch.nn.Module, state: np.ndarray, *, action_repeat: int = 1,
) -> dict:
    """Run one greedy episode from a reset state."""
    if type(action_repeat) is not int or action_repeat < 1:
        raise ValueError("Action repeat must be a positive integer.")

    episode_return = 0.0
    decisions = frames_left = 0
    while True:
        if frames_left == 0:
            action = greedy_action(network, state)
            decisions += 1
            frames_left = action_repeat
        state, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        frames_left -= 1
        if terminated or truncated:
            break
    return {
        "steps": info["steps"], "distance": info["distance"], "sim_time": info["time"],
        "episode_return": episode_return, "success": info["success"], "end_reason": info["end_reason"],
        "episode_decisions": decisions,
    }


def pack_transitions(transitions):
    """Store observations as batched tensors for weights-only checkpoint loading."""
    if not transitions:
        return None
    return (
        torch.from_numpy(np.stack([item.state for item in transitions])),
        torch.from_numpy(np.stack([item.next_state for item in transitions])),
        [(item.action, item.reward, item.terminated, item.truncated, item.end_reason, item.frames)
         for item in transitions],
    )


def unpack_transitions(packed) -> list[Transition]:
    if packed is None:
        return []
    states, next_states, fields = packed
    return [
        Transition(state, action, reward, next_state, terminated, truncated, reason, frames)
        for state, next_state, (action, reward, terminated, truncated, reason, frames)
        in zip(states.numpy(), next_states.numpy(), fields, strict=True)
    ]


def save_checkpoint(path: Path, network: torch.nn.Module, config: dict, step: int, training_state: dict) -> None:
    pending = path.with_suffix(".tmp")
    torch.save({"model": network.state_dict(), "config": config, "environment_steps": step,
                "training_state": training_state}, pending)
    pending.replace(path)


def epsilon_at_step(
    step: int, decay_end: int, initial_epsilon: float = 1.0, *, warmup_steps: int = WARMUP_STEPS,
) -> float:
    """Return the exploration probability at the start of an action decision."""
    progress = min(1.0, max(0, step - warmup_steps) / max(1, decay_end - warmup_steps))
    return initial_epsilon - (initial_epsilon - FINAL_EPSILON) * progress


def train(
    state_dim: int, reward_mode: str, seed: int, total_steps: int, run_name: str,
    *, eval_every: int = 0, scale_distances: bool = False, normalize_features: bool = False,
    partial_feature_scaling: bool = False,
    gamma: float = GAMMA, learning_rate: float = LEARNING_RATE, action_repeat: int = 1,
    double_dqn: bool = False, n_step: int = 1, grad_clip_norm: float | None = None,
    epsilon_decay_end: int | None = None, replay_capacity: int = REPLAY_CAPACITY,
    initial_epsilon: float = 1.0, init_checkpoint: Path | None = None, checkpoint_every: int = 0,
    warmup_steps: int | None = None, eval_initial: bool = False,
    resume_from: tuple[Path, dict] | None = None, stop_on_success: bool = False,
    selection_metric: str = "success_then_distance",
) -> dict:
    if selection_metric not in ("success_then_distance", "success_then_time"):
        raise ValueError("Unknown model selection metric.")
    custom_warmup = warmup_steps is not None
    if warmup_steps is None:
        warmup_steps = first_update_step = WARMUP_STEPS
    else:
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("Warmup must be a nonnegative integer number of physics frames.")
        # Explicit warmup excludes every frame in the requested collection period.
        first_update_step = warmup_steps + 1
    if total_steps < first_update_step:
        raise ValueError(f"Use at least {first_update_step} environment steps to train the network.")
    if epsilon_decay_end is None:
        epsilon_decay_end = total_steps
    elif resume_from is None and (type(epsilon_decay_end) is not int
                                  or not warmup_steps < epsilon_decay_end <= total_steps):
        raise ValueError(f"Epsilon decay end must be after warmup ({warmup_steps}) and within total steps.")
    if not FINAL_EPSILON <= initial_epsilon <= 1.0:
        raise ValueError(f"Initial epsilon must be between {FINAL_EPSILON} and 1.0.")
    if checkpoint_every < 0:
        raise ValueError("Checkpoint interval must be nonnegative. Zero disables periodic saves.")
    if type(replay_capacity) is not int or replay_capacity < BATCH_SIZE:
        raise ValueError(f"Replay capacity must be an integer of at least {BATCH_SIZE} decisions.")
    if eval_every < 0:
        raise ValueError("Evaluation interval must be nonnegative. Zero disables evaluation.")
    if stop_on_success and not eval_every:
        eval_every = PROGRESS_INTERVAL
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("Gamma must be between zero and one.")
    if not isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("Learning rate must be positive and finite.")
    if type(action_repeat) is not int or action_repeat < 1:
        raise ValueError("Action repeat must be a positive integer.")
    if type(n_step) is not int or n_step < 1:
        raise ValueError("N-step return length must be a positive integer.")
    if grad_clip_norm is not None and (not isfinite(grad_clip_norm) or grad_clip_norm <= 0.0):
        raise ValueError("Gradient clip norm must be positive and finite.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("Use only letters, numbers, underscores, or hyphens in a run name.")

    if init_checkpoint is not None and resume_from is not None:
        raise ValueError("Choose either a warm start or a training resume.")
    if resume_from is not None:
        source_path, source = resume_from
        saved = source["training_state"]
        start_step = source["environment_steps"]
    else:
        source_path = init_checkpoint
        source = torch.load(source_path, map_location="cpu", weights_only=True) if source_path is not None else None
        saved = None
        start_step = 0

    rng = Random(seed)
    torch.manual_seed(seed)
    output = OUTPUT_DIR / run_name
    started_at = perf_counter()

    with closing(make_env(state_dim, reward_mode)) as env:
        env.check_training_ready()
        state, initial_info = env.reset()
        online = build_q_network(
            state_dim, env.action_space_n, scale_distances=scale_distances,
            normalize_features=normalize_features,
            partial_feature_scaling=partial_feature_scaling,
        )
        config = {
            "run_name": run_name, "state_dim": state_dim, "state_encoding": initial_info["state_encoding"],
            "reward_mode": reward_mode, "action_dim": env.action_space_n, "seed": seed,
            "hidden_sizes": [HIDDEN_SIZE, HIDDEN_SIZE], "total_steps": total_steps,
            "warmup_steps": warmup_steps, "update_interval": UPDATE_INTERVAL,
            "target_interval": TARGET_INTERVAL, "replay_capacity": replay_capacity,
            "batch_size": BATCH_SIZE, "learning_rate": learning_rate, "gamma": gamma,
            "double_dqn": double_dqn,
            "n_step": n_step, "grad_clip_norm": grad_clip_norm,
            "epsilon_start": initial_epsilon, "epsilon_end": FINAL_EPSILON, "time_limit": TIME_LIMIT,
            "epsilon_decay_end": epsilon_decay_end,
            "epsilon_schedule": "early_linear" if epsilon_decay_end < total_steps else "linear",
            "action_repeat": action_repeat, "schedule_unit": "physics_frames",
            "replay_capacity_unit": "agent_decisions",
            "timeout_is_terminal_for_learning": True,
            "scale_distances": scale_distances,
            "normalize_features": normalize_features,
            "partial_feature_scaling": partial_feature_scaling,
            "python": ".".join(map(str, version_info[:3])), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": "cpu",
        }
        if initial_epsilon == FINAL_EPSILON:
            config["epsilon_schedule"] = "constant"
        if custom_warmup:
            config["first_update_step"] = first_update_step
        if eval_initial:
            config["eval_initial"] = True
        if eval_every:
            config["eval_every"] = eval_every
        if eval_initial or eval_every:
            config["selection_metric"] = selection_metric
        if checkpoint_every:
            config["checkpoint_every"] = checkpoint_every
        if stop_on_success:
            config["stop_on_success"] = True
        if source is not None:
            source_config = source["config"]
            for key in ("state_dim", "state_encoding", "action_dim", "hidden_sizes", *SCALING_OPTIONS):
                if source_config.get(key, False) != config[key]:
                    raise ValueError(f"Checkpoint {key} does not match the requested network.")
            online.load_state_dict(source["model"])
            config["training_start"] = {
                "mode": "resume" if saved is not None else "warm_start",
                "checkpoint": str(source_path), "source_environment_steps": source["environment_steps"],
            }
        target = deepcopy(online).eval()
        optimizer = torch.optim.Adam(online.parameters(), lr=learning_rate)

        replay = []
        pending_steps: deque[Transition] = deque()
        replay_count = 0
        episodes = decisions = updates = 0
        episode_return = 0.0
        decision_frames = 0
        losses = []
        gradient_norms: list[float] = []
        evaluations = []
        best_score = None
        best_evaluation = None
        best_training_distance = initial_info["distance"]
        episode_actions: list[int] = []
        if saved is not None:
            target.load_state_dict(saved["target"])
            optimizer.load_state_dict(saved["optimizer"])
            replay = unpack_transitions(saved["replay"])
            pending_steps.extend(unpack_transitions(saved["pending_steps"]))
            replay_count = saved["replay_count"]
            episodes = saved["completed_episodes"]
            decisions = saved["agent_decisions"]
            updates = saved["optimizer_updates"]
            episode_return = saved["episode_return"]
            losses = saved["episode_losses"]
            best_training_distance = saved["best_training_distance"]
            episode_actions = saved["episode_actions"]
            for mask in episode_actions:
                state, _, terminated, truncated, initial_info = env.step(mask)
                if terminated or truncated:
                    raise ValueError("The saved action history ended the game during restoration.")
            if episode_actions and initial_info["raw_frame"] != saved["raw_frame"]:
                raise ValueError("Game frame did not match after replaying the saved action history.")
            if saved["active_decision"] is not None:
                action, decision_frames, decision_observation, discounted_reward, epsilon = saved["active_decision"]
                decision_state = decision_observation.numpy()
            rng.setstate(saved["python_rng"])
            torch.set_rng_state(saved["torch_rng"])
        info = initial_info

        def save_training_checkpoint(filename: str, step: int) -> None:
            active_decision = None
            if decision_frames:
                active_decision = (action, decision_frames, torch.from_numpy(decision_state), discounted_reward, epsilon)
            save_checkpoint(output / filename, online, config, step, {
                "version": TRAINING_STATE_VERSION,
                "target": target.state_dict(), "optimizer": optimizer.state_dict(),
                "replay": pack_transitions(replay), "pending_steps": pack_transitions(pending_steps),
                "replay_count": replay_count, "completed_episodes": episodes,
                "agent_decisions": decisions, "optimizer_updates": updates,
                "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "episode_actions": episode_actions, "raw_frame": info["raw_frame"] if episode_actions else None,
                "active_decision": active_decision, "episode_return": episode_return,
                "episode_losses": losses, "best_training_distance": best_training_distance,
            })

        def record_evaluation(step: int) -> dict:
            nonlocal best_score, best_evaluation
            with closing(make_env(state_dim, reward_mode)) as evaluation_env:
                evaluation_state, _ = evaluation_env.reset()
                episode = evaluate_episode(evaluation_env, online, evaluation_state, action_repeat=action_repeat)
            score = evaluation_score(episode, selection_metric)
            is_best = best_score is None or score > best_score
            evaluation = {
                "environment_steps": step, "training_agent_decisions": decisions,
                "optimizer_updates": updates, **episode, "is_best_so_far": is_best,
            }
            evaluations.append(evaluation)
            if is_best:
                best_score = score
                best_evaluation = evaluation
                save_training_checkpoint("best_model.pt", step)
            return episode

        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if eval_initial:
            record_evaluation(start_step)
        stopped_on_success = False
        step = start_step
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=METRIC_FIELDS)
            writer.writeheader()

            for step in range(start_step + 1, total_steps + 1):
                if decision_frames == 0:
                    epsilon = epsilon_at_step(step, epsilon_decay_end, initial_epsilon, warmup_steps=warmup_steps)
                    if rng.random() < epsilon:
                        action = rng.randrange(env.action_space_n)
                    else:
                        action = greedy_action(online, state)
                    decision_state = state
                    discounted_reward = 0.0
                    decisions += 1

                state, reward, terminated, truncated, info = env.step(action)
                episode_actions.append(action)
                episode_return += reward
                discounted_reward += gamma ** decision_frames * reward
                decision_frames += 1
                episode_ended = terminated or truncated
                if decision_frames == action_repeat or episode_ended or step == total_steps:
                    pending_steps.append(Transition(
                        decision_state, action, discounted_reward, state,
                        terminated, truncated, info["end_reason"], decision_frames,
                    ))
                    # Flush shorter returns at an episode or training boundary.
                    ready = (
                        len(pending_steps) if episode_ended or step == total_steps
                        else int(len(pending_steps) == n_step)
                    )
                    for _ in range(ready):
                        item = n_step_transition(pending_steps, gamma)
                        pending_steps.popleft()
                        if len(replay) < replay_capacity:
                            replay.append(item)
                        else:
                            replay[replay_count % replay_capacity] = item
                        replay_count += 1
                    decision_frames = 0

                # Use completed decisions only. Updates and target sync run on the frame clock.
                if step >= first_update_step and step % UPDATE_INTERVAL == 0 and len(replay) >= BATCH_SIZE:
                    batch = rng.sample(replay, BATCH_SIZE)
                    losses.append(dqn_update(
                        online, target, optimizer, batch, gamma=gamma, double_dqn=double_dqn,
                        grad_clip_norm=grad_clip_norm, gradient_norms=gradient_norms,
                    ))
                    updates += 1
                if step % TARGET_INTERVAL == 0:
                    target.load_state_dict(online.state_dict())

                if episode_ended:
                    episodes += 1
                    best_training_distance = max(best_training_distance, info["distance"])
                    writer.writerow({
                        "episode": episodes, "environment_steps": step, "episode_steps": info["steps"],
                        "distance": info["distance"], "episode_return": episode_return,
                        "success": info["success"], "end_reason": info["end_reason"], "epsilon": epsilon,
                        "mean_loss": sum(losses) / len(losses) if losses else "",
                        "agent_decisions": decisions, "optimizer_updates": updates,
                    })
                    episode_return = 0.0
                    losses.clear()
                    episode_actions.clear()
                    if step < total_steps:
                        state, _ = env.reset()
                evaluation_due = eval_every and (step % eval_every == 0 or step == total_steps)
                if evaluation_due:
                    episode = record_evaluation(step)
                    stopped_on_success = stop_on_success and episode["success"]

                if checkpoint_every and step % checkpoint_every == 0 and step < total_steps and not stopped_on_success:
                    log.flush()
                    save_training_checkpoint("resume_model.pt", step)

                if evaluation_due or step % PROGRESS_INTERVAL == 0 or step == total_steps:
                    progress_info = episode if evaluation_due else info
                    if eval_initial or eval_every:
                        best_distance = best_evaluation["distance"] if best_evaluation is not None else None
                    else:
                        best_distance = max(best_training_distance, info["distance"])
                    print(json.dumps({
                        "run": run_name, "step": step, "progress": round(100.0 * step / total_steps, 2),
                        "epsilon": epsilon, "distance": progress_info["distance"],
                        "best": best_distance, "success": progress_info["success"],
                    }), flush=True)
                if stopped_on_success:
                    break

        if evaluations:
            with (output / "evaluation.csv").open("w", encoding="utf-8", newline="") as log:
                writer = csv.DictWriter(log, fieldnames=list(evaluations[0]))
                writer.writeheader()
                writer.writerows(evaluations)
        save_training_checkpoint("model.pt", step)
        if stopped_on_success or (checkpoint_every and step % checkpoint_every == 0):
            save_training_checkpoint("resume_model.pt", step)

    summary = {
        "run_name": run_name, "action_repeat": action_repeat, "environment_steps": step,
        "double_dqn": double_dqn,
        "n_step": n_step, "grad_clip_norm": grad_clip_norm,
        "agent_decisions": decisions, "optimizer_updates": updates,
        "completed_episodes": episodes, "seconds": round(perf_counter() - started_at, 2),
    }
    if stop_on_success:
        summary["stop_reason"] = "success" if stopped_on_success else "budget"
    if best_evaluation is not None:
        summary["best_evaluation"] = best_evaluation
        summary["final_evaluation"] = evaluations[-1]
    if eval_initial:
        summary["initial_evaluation"] = evaluations[0]
    if grad_clip_norm is not None and gradient_norms:
        summary["gradient_clipping"] = {
            "updates_clipped": sum(norm > grad_clip_norm for norm in gradient_norms),
            "median_preclip_norm": median(gradient_norms),
            "max_preclip_norm": max(gradient_norms),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def resume_training(
    checkpoint_path: Path, run_name: str, total_steps: int | None = None, *, stop_on_success: bool = False,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved = checkpoint.get("training_state")
    if saved is None:
        raise ValueError("This checkpoint contains weights only. Use train --init-checkpoint for a warm start.")
    if saved.get("version") != TRAINING_STATE_VERSION:
        raise ValueError("Unsupported checkpoint training state version.")

    config = checkpoint["config"]
    for key, expected in (
        ("update_interval", UPDATE_INTERVAL),
        ("target_interval", TARGET_INTERVAL), ("batch_size", BATCH_SIZE),
        ("epsilon_end", FINAL_EPSILON), ("time_limit", TIME_LIMIT),
    ):
        if config[key] != expected:
            raise ValueError(f"Checkpoint {key} does not match the current trainer.")
    warmup_steps = config["warmup_steps"]
    if "first_update_step" in config:
        if config["first_update_step"] != warmup_steps + 1:
            raise ValueError("Checkpoint warmup and update boundary do not match.")
    elif warmup_steps == WARMUP_STEPS:
        warmup_steps = None
    else:
        raise ValueError("Checkpoint warmup does not match the current trainer.")
    if total_steps is None:
        total_steps = config["total_steps"]
    if total_steps < config["total_steps"] or total_steps <= checkpoint["environment_steps"]:
        raise ValueError("Resume total steps must keep or extend the original budget and exceed the saved step.")

    return train(
        config["state_dim"], config["reward_mode"], config["seed"], total_steps, run_name,
        eval_every=config.get("eval_every", 0),
        gamma=config["gamma"], learning_rate=config["learning_rate"], action_repeat=config["action_repeat"],
        double_dqn=config["double_dqn"], n_step=config["n_step"], grad_clip_norm=config["grad_clip_norm"],
        epsilon_decay_end=config["epsilon_decay_end"], replay_capacity=config["replay_capacity"],
        initial_epsilon=config["epsilon_start"], checkpoint_every=config.get("checkpoint_every", 0),
        warmup_steps=warmup_steps, eval_initial=config.get("eval_initial", False),
        stop_on_success=stop_on_success,
        selection_metric=config.get("selection_metric", "success_then_distance"),
        resume_from=(checkpoint_path, checkpoint), **{key: config[key] for key in SCALING_OPTIONS},
    )


def check_model(checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    state_dim = config["state_dim"]
    action_repeat = config.get("action_repeat", 1)
    if state_dim not in ENCODINGS or ENCODINGS[state_dim] != config["state_encoding"]:
        raise ValueError("Checkpoint state dimension and encoding do not match.")
    if config["hidden_sizes"] != [HIDDEN_SIZE, HIDDEN_SIZE]:
        raise ValueError("Checkpoint hidden-layer sizes do not match the current network.")

    with closing(make_env(state_dim, config["reward_mode"], config["time_limit"])) as env:
        state, info = env.reset()
        if env.action_space_n != config["action_dim"] or state.shape != (state_dim,):
            raise ValueError("Checkpoint state or action dimensions do not match the environment.")
        online = build_q_network(
            state_dim, env.action_space_n,
            scale_distances=config.get("scale_distances", False),
            normalize_features=config.get("normalize_features", False),
            partial_feature_scaling=config.get("partial_feature_scaling", False),
        ).eval()
        online.load_state_dict(checkpoint["model"])

        episode = evaluate_episode(env, online, state, action_repeat=action_repeat)

    return {
        "run_name": config["run_name"], "state_encoding": config["state_encoding"],
        "reward_mode": config["reward_mode"], "training_steps": checkpoint["environment_steps"],
        "action_repeat": action_repeat, "double_dqn": config.get("double_dqn", False),
        **episode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="Train DQN and save the model and episode log.")
    training.add_argument("--state-dim", type=int, choices=tuple(ENCODINGS), default=68)
    training.add_argument(
        "--reward",
        choices=("baseline", "improved", "no_posture", "v3a_f10",
             "gait_v2", "gait_v3"),
        default="baseline"
    )
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--total-steps", type=int, default=10_000)
    training.add_argument(
        "--epsilon-decay-end", type=int,
        help="Physics frame where epsilon reaches 0.05 (default: total steps).",
    )
    training.add_argument(
        "--replay-capacity", type=int, default=REPLAY_CAPACITY,
        help=f"Replay buffer capacity in decisions (default: {REPLAY_CAPACITY}).",
    )
    training.add_argument(
        "--init-checkpoint", type=Path, help="Warm start from network weights; use a fresh optimizer and replay buffer.",
    )
    training.add_argument(
        "--initial-epsilon", type=float, default=1.0,
        help="Initial exploration probability (default: 1.0; use 0.05 for constant exploration).",
    )
    training.add_argument(
        "--checkpoint-every", type=int, default=0,
        help="Refresh resume_model.pt every N physics frames (default: 0, periodic saves disabled).",
    )
    training.add_argument(
        "--warmup-steps", type=int,
        help="Collect experience without gradient updates for this many physics frames (default: legacy 1,000-frame schedule).",
    )
    training.add_argument(
        "--eval-initial", action="store_true",
        help="Evaluate the starting model and include it in best-checkpoint selection.",
    )
    training.add_argument("--run-name", required=True)
    training.add_argument(
        "--selection-metric", choices=("success_then_distance", "success_then_time"),
        default="success_then_distance", help="Select successful models by distance or shorter simulation time.",
    )
    training.add_argument("--eval-every", type=int, default=0, help="Evaluate every N training steps (0 disables it).")
    training.add_argument(
        "--stop-on-success", action="store_true",
        help="Stop after a successful evaluation (every 10,000 frames if no interval is set).",
    )
    training.add_argument("--gamma", type=float, default=GAMMA, help="Discount applied to the next Q value.")
    training.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="Adam learning rate.")
    training.add_argument(
        "--double-dqn", action="store_true",
        help="Select the next action online and evaluate it with the target network.",
    )
    training.add_argument("--n-step", type=int, default=1, help="Decisions per replay return.")
    training.add_argument("--grad-clip-norm", type=float, help="Maximum total gradient norm.")
    training.add_argument(
        "--action-repeat", type=int, default=1, help="Physics frames to hold each selected action.",
    )
    scaling = training.add_mutually_exclusive_group()
    scaling.add_argument(
        "--scale-distances", action="store_true",
        help="Divide relative hurdle and finish distances by 100 before the Q network.",
    )
    scaling.add_argument(
        "--normalize-features", action="store_true",
        help="Scale continuous state features by fixed, feature-specific divisors.",
    )
    scaling.add_argument(
        "--partial-feature-scaling", action="store_true",
        help="Scale score, elapsed time, and relative hurdle and finish distances only.",
    )
    continuation = commands.add_parser("resume", help="Restore training state in a new run directory.")
    continuation.add_argument("checkpoint", type=Path)
    continuation.add_argument("--run-name", required=True)
    continuation.add_argument("--total-steps", type=int, help="Absolute frame budget (default: original budget).")
    continuation.add_argument(
        "--stop-on-success", action="store_true",
        help="Stop after a successful evaluation, using the saved interval or 10,000 frames.",
    )
    verification = commands.add_parser("check-model", help="Load a checkpoint and run one greedy episode.")
    verification.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "train":
        result = train(
            args.state_dim, args.reward, args.seed, args.total_steps, args.run_name,
            eval_every=args.eval_every, scale_distances=args.scale_distances,
            normalize_features=args.normalize_features,
            partial_feature_scaling=args.partial_feature_scaling,
            gamma=args.gamma, learning_rate=args.learning_rate,
            action_repeat=args.action_repeat, double_dqn=args.double_dqn,
            n_step=args.n_step, grad_clip_norm=args.grad_clip_norm,
            epsilon_decay_end=args.epsilon_decay_end, replay_capacity=args.replay_capacity,
            init_checkpoint=args.init_checkpoint, initial_epsilon=args.initial_epsilon,
            checkpoint_every=args.checkpoint_every,
            warmup_steps=args.warmup_steps, eval_initial=args.eval_initial, stop_on_success=args.stop_on_success,
            selection_metric=args.selection_metric,
        )
    elif args.command == "resume":
        result = resume_training(args.checkpoint, args.run_name, args.total_steps, stop_on_success=args.stop_on_success)
    elif args.command == "check-model":
        result = check_model(args.checkpoint)
    else:
        parser.print_help()
        return
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
