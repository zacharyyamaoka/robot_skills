"""Deployment Acceptance Tests: gates per robot model type, a generated behaviour tree, `run_acceptance_test`.

    from robot_skills.tasks.acceptance import run_acceptance_test
    result = run_acceptance_test(("pendulum_can11", "pendulum"))   # mock: proves the tree, not the robot
    result.verdict                                                 # green | amber | red

CLI: `python -m robot_skills.tasks.acceptance run <deployment_id> --rung pendulum [--inject P4]`,
`gates --rung arm`, `tree --rung arm --out file.xml`.
"""

from .gates import ALL, STAGES, RUNGS, Gate
from .models import COMPOSITIONS, MODELS, ModelType, Node, gates_of, plan
from .result import AcceptanceResult, GateResult, load_latest, verdict_of
from .run import resolve, run_acceptance_test, run_ladder
from .tree import all_model_xml, generate, model_xml, tree_id

__all__ = ["ALL", "AcceptanceResult", "COMPOSITIONS", "Gate", "GateResult", "MODELS", "ModelType", "Node", "RUNGS",
           "STAGES", "all_model_xml", "gates_of", "generate", "load_latest", "model_xml", "plan", "resolve",
           "run_acceptance_test", "run_ladder", "tree_id", "verdict_of"]
