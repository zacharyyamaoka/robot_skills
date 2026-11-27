import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from robot_skills import home_joints


class HomeJointsTest(unittest.TestCase):
    def test_calls_configured_executor_once_and_surfaces_refusal(self):
        calls = []

        def execute():
            calls.append("home")
            return {"homed": False, "result": "reference stale after power cycle", "job": "ok"}

        outcome = home_joints(execute)
        self.assertEqual(calls, ["home"])
        self.assertFalse(outcome.homed)
        self.assertEqual(outcome.detail, "reference stale after power cycle")
        self.assertEqual(outcome.evidence["job"], "ok")

    def test_requires_explicit_homed_and_explanation(self):
        for report in ({"result": "queued"}, {"homed": "true", "result": "queued"}, {"homed": True, "result": " "}):
            with self.subTest(report=report), self.assertRaises(ValueError):
                home_joints(lambda: report)


class ManualInvocationTest(unittest.TestCase):
    def test_skills_return_json_and_match_exit_status(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "deployment.py").write_text(
                "def home():\n"
                "    return {'homed': True, 'result': 'references verified'}\n"
                "def recover():\n"
                "    return {'result': 'refused: support unresolved'}\n"
            )
            environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
            for skill, executor, field, expected in (
                ("home-joints", "home", "homed", True),
                ("recover-to-ready", "recover", "ready", False),
            ):
                with self.subTest(skill=skill):
                    finished = subprocess.run(
                        [sys.executable, "-m", "robot_skills", skill, f"deployment:{executor}"],
                        cwd=folder, env=environment, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(finished.returncode, 0 if expected else 1, finished.stderr)
                    self.assertIs(json.loads(finished.stdout)[field], expected)


if __name__ == "__main__":
    unittest.main()
