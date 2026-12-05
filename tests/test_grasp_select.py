"""select_grasps (the one pure grasp-policy function) and rank(), its thin wrapper.

The golden test holds rank() to the output the pre-refactor rank() wrote (tests/grasp_rank_cases.py's WHY); the rest
pin select_grasps' contract: every proposal back, ranked, each with its terms, total, verdict and (check_grasp_ik on)
the IK answer for that one grasp pose.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from grasp_rank_cases import cases, rows_json
from robot_skills.pick_loop.grasp_rank import rank

GOLDEN = Path(__file__).parent / "data" / "grasp_rank_golden.json"


def _run_cases() -> dict:
    out = {}
    for name, inputs, context, weights, calls in cases():
        rows = rank(inputs, context, weights)
        out[name] = {"rows": rows_json(rows, inputs), "calls": {key: list(value) for key, value in calls.items()}}
    return out


def test_rank_output_is_the_golden_one():
    got = _run_cases()
    if os.environ.get("GRASP_RANK_GOLDEN_WRITE"):
        GOLDEN.write_text(json.dumps(got, indent=1) + "\n")
    want = json.loads(GOLDEN.read_text())
    assert got.keys() == want.keys()
    for name in want:
        assert got[name]["calls"] == want[name]["calls"], name
        assert len(got[name]["rows"]) == len(want[name]["rows"]), name
        for g, w in zip(got[name]["rows"], want[name]["rows"], strict=True):
            assert (g["input"], g["object_id"], g["rejected"]) == (w["input"], w["object_id"], w["rejected"]), name
            assert g["total"] == w["total"], name  # bit for bit: the same floating-point operations in the same order
            assert g["terms"] == w["terms"], name
