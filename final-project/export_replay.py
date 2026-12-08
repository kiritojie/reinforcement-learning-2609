"""Export a greedy 100 m DQN run as a LYiHub action replay."""

import argparse
import json
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from struct import Struct
from zlib import crc32

import torch

from environment import RunningEnv
from project_setup import prepare_game
from train_dqn import ENCODINGS, HIDDEN_SIZE, SCALING_OPTIONS, build_q_network, evaluate_episode, make_env


PROJECT_DIR = Path(__file__).resolve().parent
SEED3_CHECKPOINT = (
    PROJECT_DIR / "output" / "dqn" / "dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3" / "best_model.pt"
)
SEED3_REPLAY = PROJECT_DIR / "replays" / "seed3_success.bin"
ACTION_COUNT = 16
ACTION_REPEAT = 8
WEB_FRAME_LIMIT = 30_000
REPLAY_HEADER = Struct("<4sBBII")


class ActionRecorder:
    """Record the mask for each physics step consumed by the greedy evaluator."""

    def __init__(self, env):
        self.env = env
        self.actions: list[int] = []

    def step(self, action: int):
        result = self.env.step(action)
        self.actions.append(action)
        return result


def encode_replay(actions: list[int]) -> bytes:
    if not 1 <= len(actions) <= WEB_FRAME_LIMIT:
        raise ValueError(f"Web replays require between 1 and {WEB_FRAME_LIMIT} physics frames.")
    if any(not 0 <= action < ACTION_COUNT for action in actions):
        raise ValueError("Every replay action must be a four-bit mask.")

    # RUNR v1, ruleset 1, from scripts/replay_io.py in the pinned upstream archive.
    # Each byte starts with the earlier frame in its low nibble.
    payload = bytes(even | (odd << 4) for even, odd in zip_longest(actions[::2], actions[1::2], fillvalue=0))
    return REPLAY_HEADER.pack(b"RUNR", 1, 1, len(actions), crc32(payload)) + payload


def verify_replay(path: Path) -> dict:
    """Read the RUNR v1 classic replay and play every mask on the local DLL."""
    data = path.read_bytes()
    if len(data) < REPLAY_HEADER.size:
        raise ValueError("Replay is shorter than its header.")
    magic, version, ruleset, frames, expected_crc = REPLAY_HEADER.unpack_from(data)
    if (magic, version, ruleset) != (b"RUNR", 1, 1):
        raise ValueError("Expected a RUNR v1 classic 100 m replay.")
    if not 1 <= frames <= WEB_FRAME_LIMIT:
        raise ValueError("Replay frame count is outside the web limits.")
    payload = data[REPLAY_HEADER.size:]
    if len(payload) != (frames + 1) // 2 or crc32(payload) != expected_crc:
        raise ValueError("Replay payload length or CRC-32 does not match.")
    if frames % 2 and payload[-1] >> 4:
        raise ValueError("Replay has nonzero padding after its last frame.")

    with closing(RunningEnv(prepare_game(), encode_state=None)) as env:
        env.reset()
        for index in range(frames):
            action = (payload[index // 2] >> (4 * (index % 2))) & 0x0F
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    if info["steps"] != frames or not info["success"]:
        raise ValueError(f"Replay did not finish successfully on frame {frames}: {info['end_reason']}.")
    return {
        "replay": str(path.resolve()), "format_version": version, "ruleset": ruleset,
        "crc32": f"{expected_crc:08x}", "steps": info["steps"], "distance": info["distance"],
        "sim_time": info["time"], "success": info["success"], "end_reason": info["end_reason"],
    }


def export_replay(checkpoint_path: Path, output: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    state_dim = config["state_dim"]
    if state_dim not in ENCODINGS or config["state_encoding"] != ENCODINGS[state_dim]:
        raise ValueError("Replay export requires a matching 68- or 80-dimensional encoding.")
    if config.get("action_repeat") != ACTION_REPEAT or config["action_dim"] != ACTION_COUNT:
        raise ValueError("Replay export requires action repeat 8 and 16 action masks.")
    if config["hidden_sizes"] != [HIDDEN_SIZE, HIDDEN_SIZE]:
        raise ValueError("Checkpoint hidden-layer sizes do not match the DQN.")

    scaling = {key: config.get(key, False) for key in SCALING_OPTIONS}
    network = build_q_network(state_dim, ACTION_COUNT, **scaling).eval()
    network.load_state_dict(checkpoint["model"])
    with closing(make_env(state_dim, config["reward_mode"], config["time_limit"])) as env:
        observation, _ = env.reset()
        recorder = ActionRecorder(env)
        episode = evaluate_episode(recorder, network, observation, action_repeat=ACTION_REPEAT)

    if len(recorder.actions) != episode["steps"]:
        raise RuntimeError("Recorded masks do not match the number of physics frames.")
    if not episode["success"]:
        raise RuntimeError(f"The checkpoint did not finish the race: {episode}.")

    data = encode_replay(recorder.actions)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {"replay": str(output.resolve()), "action_repeat": ACTION_REPEAT, **episode}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-replay", type=Path, help="Validate a saved .bin and replay it on the local DLL.")
    args = parser.parse_args()
    if args.verify_replay is not None:
        if args.checkpoint is not None or args.output is not None:
            parser.error("--verify-replay cannot be combined with --checkpoint or --output.")
        result = verify_replay(args.verify_replay)
    else:
        torch.set_num_threads(1)
        result = export_replay(args.checkpoint or SEED3_CHECKPOINT, args.output or SEED3_REPLAY)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

