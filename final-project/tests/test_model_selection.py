import unittest
from train_dqn import evaluation_score

class ModelSelectionTests(unittest.TestCase):
    def test_default_keeps_the_original_distance_rule(self):
        result = {"success": True, "distance": 101.3, "sim_time": 74.77}
        self.assertEqual(evaluation_score(result, "success_then_distance"), (True, 101.3))

    def test_speed_rule_prefers_shorter_successful_run(self):
        faster = {"success": True, "distance": 100.3, "sim_time": 70.27}
        slower = {"success": True, "distance": 101.3, "sim_time": 74.77}
        self.assertGreater(evaluation_score(faster, "success_then_time"),
                           evaluation_score(slower, "success_then_time"))

    def test_failure_cannot_beat_a_success(self):
        passed = {"success": True, "distance": 100.3, "sim_time": 70.27}
        failed = {"success": False, "distance": 110.0, "sim_time": 60.0}
        self.assertGreater(evaluation_score(passed, "success_then_time"),
                           evaluation_score(failed, "success_then_time"))

if __name__ == "__main__":
    unittest.main()

