"""Invoke one skill using a deployment's explicitly named executor."""

import argparse
from importlib import import_module
import json

from .home.homing import home_joints
from .recover.recovery import recover_to_ready


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=("recover-to-ready", "home-joints"))
    parser.add_argument("executor", metavar="MODULE:CALLABLE", help="configured executor callable with no arguments")
    arguments = parser.parse_args()

    module_name, separator, attribute = arguments.executor.partition(":")
    if not separator or not module_name or not attribute.isidentifier():
        parser.error("executor must be MODULE:CALLABLE")
    try:
        execute = getattr(import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        parser.error(f"could not load executor {arguments.executor}: {error}")
    if not callable(execute):
        parser.error(f"executor {arguments.executor} is not callable")

    if arguments.skill == "home-joints":
        outcome = home_joints(execute)
        print(json.dumps({"homed": outcome.homed, "detail": outcome.detail, "evidence": dict(outcome.evidence)}))
        return 0 if outcome.homed else 1

    outcome = recover_to_ready(execute)
    print(json.dumps({"ready": outcome.ready, "detail": outcome.detail, "evidence": dict(outcome.evidence)}))
    return 0 if outcome.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
