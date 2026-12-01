import unittest

from robot_skills.skills.verify.trajectory_staging import MotionContext, run_staged_trajectory


class TrajectoryStagingTest(unittest.TestCase):
    def setUp(self):
        self.context = MotionContext("boot-session", "scene-1")
        self.executed = []
        self.receipt = {"ok": True, "telemetry_complete": True, "at_start": True}

    def execute(self, speed, expected_context):
        self.assertEqual(expected_context, self.context)
        self.executed.append(speed)
        return self.receipt

    def stage(self, speed):
        return run_staged_trajectory(speed, self.execute, lambda: self.context)

    def test_unverified_and_verified_scenes(self):
        self.assertTrue(self.stage(1.0)["ok"])
        self.assertEqual(self.executed, [0.1, 1.0])
        self.executed.clear()
        self.context = MotionContext("boot-session", "scene-1", scene_verified=True)
        self.assertTrue(self.stage(1.0)["ok"])
        self.assertEqual(self.executed, [1.0])

    def test_lower_targets_do_not_request_higher_or_duplicate_speeds(self):
        for target, expected in [(0.05, [0.05]), (0.1, [0.1]), (0.25, [0.1, 0.25]), (0.5, [0.1, 0.5])]:
            with self.subTest(target=target):
                self.executed.clear()
                self.assertTrue(self.stage(target)["ok"])
                self.assertEqual(self.executed, expected)

    def test_admission_telemetry_and_return_each_block_promotion(self):
        for field in self.receipt:
            with self.subTest(field=field):
                self.executed.clear()
                original = self.receipt.pop(field)
                self.assertFalse(self.stage(1.0)["ok"])
                self.assertEqual(self.executed, [0.1])
                self.receipt[field] = original

    def test_scene_change_or_power_cycle_blocks_promotion(self):
        for update in [MotionContext("boot-session", "scene-2"), MotionContext("new-session", "scene-1")]:
            with self.subTest(update=update):
                initial = self.context

                def changed(speed, context):
                    result = self.execute(speed, context)
                    self.context = update
                    return result

                self.executed.clear()
                result = run_staged_trajectory(1.0, changed, lambda: self.context)
                self.assertFalse(result["ok"])
                self.assertEqual(self.executed, [0.1])
                self.context = initial

    def test_invalid_targets_refuse_before_execution(self):
        for speed in [False, True, 0.0, -0.1, 1.1, float("nan"), float("inf")]:
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                self.stage(speed)
        self.assertEqual(self.executed, [])
