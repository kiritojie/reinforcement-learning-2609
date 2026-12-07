import csv
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

import train_dqn as dqn


class ContinuationTests(unittest.TestCase):
    def assert_checkpoint_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                with self.subTest(key=key):
                    self.assert_checkpoint_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            for left, right in zip(actual, expected, strict=True):
                self.assert_checkpoint_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def test_epsilon_compatible_with_original_schedule(self):
        for step in (1, 1000, 1001, 250500, 499999, 500000, 1000000):
            progress = min(1.0, max(0, step - dqn.WARMUP_STEPS) / (500000 - dqn.WARMUP_STEPS))
            self.assertEqual(dqn.epsilon_at_step(step, 500000), 1.0 - 0.95 * progress)
            self.assertEqual(dqn.epsilon_at_step(step, 500000, initial_epsilon=0.05), 0.05)
        for invalid in (-0.1, 0.049, 1.1, math.nan):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Initial epsilon"):
                dqn.train(68, "baseline", 1, 1100, "invalid", initial_epsilon=invalid)

    def test_stop_on_success_and_budget_exit(self):
        torch.set_num_threads(1)
        dqn.OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        cases = (
            ("first_success", True, (False, True), (65, 130), "success"),
            ("budget", True, (False, False, False), (65, 130, 150), "budget"),
            ("default", False, (True, False, False), (65, 130, 150), None),
        )
        with tempfile.TemporaryDirectory(dir=dqn.OUTPUT_DIR.parent) as folder, redirect_stdout(StringIO()):
            directory = Path(folder)
            for name, enabled, outcomes, frames, reason in cases:
                with self.subTest(name=name):
                    scores = [{"success": success, "distance": 100.0 if success else 1.0} for success in outcomes]
                    with patch.object(dqn, "OUTPUT_DIR", directory), patch.object(
                        dqn, "evaluate_episode", side_effect=scores,
                    ) as evaluate:
                        options = {"stop_on_success": True} if enabled else {}
                        summary = dqn.train(68, "baseline", 1, 150, name, warmup_steps=64,
                                            eval_every=65, action_repeat=8, **options)
                    self.assertEqual(evaluate.call_count, len(outcomes))
                    self.assertEqual(summary["environment_steps"], frames[-1])
                    self.assertEqual(summary.get("stop_reason"), reason)
                    run = directory / name
                    with (run / "evaluation.csv").open(newline="", encoding="utf-8") as log:
                        self.assertEqual([int(row["environment_steps"]) for row in csv.DictReader(log)], list(frames))
                    model = torch.load(run / "model.pt", weights_only=True)
                    self.assertEqual(model["environment_steps"], frames[-1])
                    self.assertEqual(model["config"]["total_steps"], 150)
                    if reason == "success":
                        self.assertTrue(summary["best_evaluation"]["success"])
                        for filename in ("best_model.pt", "resume_model.pt"):
                            saved = torch.load(run / filename, weights_only=True)
                            self.assert_checkpoint_equal(saved, model)
                        self.assertIsNotNone(model["training_state"]["active_decision"])
                        with patch.object(dqn, "OUTPUT_DIR", directory), patch.object(
                            dqn, "evaluate_episode", return_value=scores[-1],
                        ):
                            continued = dqn.resume_training(run / "resume_model.pt", "after_success")
                        self.assertEqual(continued["environment_steps"], 150)
                        self.assertNotIn("stop_reason", continued)
                    else:
                        self.assertFalse((run / "resume_model.pt").exists())
            with patch.object(dqn, "OUTPUT_DIR", directory), patch.object(
                dqn, "evaluate_episode", return_value={"success": False, "distance": 1.0},
            ) as evaluate:
                dqn.train(68, "baseline", 1, 70, "default_interval", warmup_steps=64, stop_on_success=True)
            evaluate.assert_called_once()
            model = torch.load(directory / "default_interval/model.pt", weights_only=True)
            self.assertEqual(model["config"]["eval_every"], dqn.PROGRESS_INTERVAL)

    def test_collection_only_warmup_preserves_the_starting_model_if_training_regresses(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        weights = dqn.build_q_network(68, 16).state_dict()
        config = {
            "state_dim": 68, "state_encoding": dqn.ENCODINGS[68], "action_dim": 16,
            "hidden_sizes": [dqn.HIDDEN_SIZE, dqn.HIDDEN_SIZE],
        }
        scores = [{"success": False, "distance": float(distance)} for distance in (90, 90, 80)]
        dqn.OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dqn.OUTPUT_DIR.parent) as folder, redirect_stdout(StringIO()):
            directory = Path(folder)
            source = directory / "source.pt"
            torch.save({"model": weights, "config": config, "environment_steps": 1500000}, source)
            with patch.object(dqn, "OUTPUT_DIR", directory), patch.object(dqn, "evaluate_episode", side_effect=scores):
                summary = dqn.train(68, "baseline", 3, 80, "warm", init_checkpoint=source,
                                    warmup_steps=68, eval_initial=True, eval_every=68, checkpoint_every=40,
                                    initial_epsilon=0.05, learning_rate=0.0001, replay_capacity=100000)

            run = directory / "warm"
            with (run / "evaluation.csv").open(newline="", encoding="utf-8") as output:
                evaluations = list(csv.DictReader(output))
            self.assertEqual([int(row["environment_steps"]) for row in evaluations], [0, 68, 80])
            self.assertEqual([int(row["optimizer_updates"]) for row in evaluations], [0, 0, 3])
            self.assertEqual(summary["best_evaluation"]["environment_steps"], 0)
            best = torch.load(run / "best_model.pt", weights_only=True)
            self.assertEqual(best["training_state"]["agent_decisions"], 0)
            self.assert_checkpoint_equal(best["model"], weights)

            last = torch.load(run / "resume_model.pt", weights_only=True)
            self.assertEqual(last["environment_steps"], 80)
            self.assertEqual(last["config"]["warmup_steps"], 68)
            self.assertEqual(last["config"]["replay_capacity"], 100000)
            self.assertEqual(last["config"]["epsilon_start"], last["config"]["epsilon_end"])
            self.assertEqual(last["training_state"]["optimizer"]["param_groups"][0]["lr"], 0.0001)
            with patch.object(dqn, "OUTPUT_DIR", directory), patch.object(dqn, "evaluate_episode", side_effect=scores):
                dqn.resume_training(run / "best_model.pt", "resumed")
            resumed = torch.load(directory / "resumed/model.pt", weights_only=True)
            self.assert_checkpoint_equal(resumed["training_state"], last["training_state"])
            self.assert_checkpoint_equal(resumed["model"], last["model"])

    def test_warm_start_and_exact_resume_of_in_progress_episode(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        source_model = dqn.build_q_network(80, 16, normalize_features=True)
        source_weights = source_model.state_dict()
        source_config = {
            "state_dim": 80, "state_encoding": dqn.ENCODINGS[80], "action_dim": 16,
            "hidden_sizes": [dqn.HIDDEN_SIZE, dqn.HIDDEN_SIZE], "normalize_features": True,
        }
        save_step = 1062
        total_steps = 1230

        dqn.OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dqn.OUTPUT_DIR.parent) as folder, redirect_stdout(StringIO()):
            directory = Path(folder)
            legacy = directory / "legacy.pt"
            torch.save({"model": source_weights, "config": source_config, "environment_steps": 1500000}, legacy)
            original_source = legacy.read_bytes()
            observed_weights = []
            greedy_action = dqn.greedy_action

            def capture_first_greedy(network, observation):
                if not observed_weights:
                    observed_weights.append({key: value.clone() for key, value in network.state_dict().items()})
                return greedy_action(network, observation)

            with patch.object(dqn, "OUTPUT_DIR", directory):
                with self.assertRaisesRegex(ValueError, "weights only"):
                    dqn.resume_training(legacy, "invalid", 1600000)
                with self.assertRaisesRegex(ValueError, "normalize_features"):
                    dqn.train(80, "baseline", 3, total_steps, "wrong_scaling", init_checkpoint=legacy)
                with patch.object(dqn, "greedy_action", capture_first_greedy):
                    dqn.train(80, "baseline", 3, total_steps, "warm", initial_epsilon=0.05,
                              init_checkpoint=legacy, normalize_features=True, replay_capacity=64,
                              action_repeat=8, n_step=3, double_dqn=True, grad_clip_norm=0.5,
                              checkpoint_every=save_step, eval_every=save_step)
                self.assert_checkpoint_equal(observed_weights[0], source_weights)

                periodic = directory / "warm/resume_model.pt"
                saved = torch.load(periodic, weights_only=True)
                self.assertEqual(saved["environment_steps"], save_step)
                self.assertEqual(saved["config"]["training_start"]["mode"], "warm_start")
                self.assertEqual(saved["config"]["epsilon_start"], 0.05)
                self.assertEqual(saved["config"]["epsilon_schedule"], "constant")
                self.assertTrue(saved["training_state"]["episode_actions"])
                self.assertIsNotNone(saved["training_state"]["active_decision"])
                self.assertIsNotNone(saved["training_state"]["pending_steps"])
                self.assertGreater(saved["training_state"]["optimizer_updates"], 0)
                self.assertGreater(saved["training_state"]["replay_count"], 64)
                self.assertEqual(len(dqn.unpack_transitions(saved["training_state"]["replay"])), 64)

                dqn.resume_training(periodic, "resumed")
                original = torch.load(directory / "warm/model.pt", weights_only=True)
                resumed = torch.load(directory / "resumed/model.pt", weights_only=True)
                self.assertEqual(resumed["config"]["training_start"]["mode"], "resume")
                self.assertEqual(resumed["environment_steps"], original["environment_steps"])
                self.assert_checkpoint_equal(resumed["model"], original["model"])
                self.assert_checkpoint_equal(resumed["training_state"], original["training_state"])
                self.assertTrue(torch.load(directory / "warm/best_model.pt", weights_only=True)["training_state"])

                mismatch = directory / "mismatch.pt"
                saved["training_state"]["raw_frame"]["sim_time"] = -1.0
                torch.save(saved, mismatch)
                with self.assertRaisesRegex(ValueError, "Game frame did not match"):
                    dqn.resume_training(mismatch, "mismatch_run")
                self.assertFalse((directory / "mismatch_run").exists())
                with self.assertRaises(FileExistsError):
                    dqn.resume_training(periodic, "resumed")
                extended = dqn.resume_training(directory / "warm/model.pt", "extended", total_steps + 20)
                self.assertEqual(extended["environment_steps"], total_steps + 20)
                self.assertGreater(extended["optimizer_updates"], original["training_state"]["optimizer_updates"])

            self.assertEqual(legacy.read_bytes(), original_source)
