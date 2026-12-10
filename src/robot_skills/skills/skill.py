"""A skill TYPE: an abstract base whose implementations are frozen dataclasses (their settings are the fields) and whose call is pure.

    home = Home.for_robot(description, config, parameters)   # the implementation that fits this robot copy, configured from it
    plan = home(description, config, parameters)             # data out: a typed plan (a JointCommandSequence plus its expectation)
    run = run_sequence(hw, plan.sequence)                    # running is robot_msgs', never the skill's
    result = plan.result(run.states, run.steps)              # pure again: what the recorded run says

WHY a frozen callable under an abstract base per type (Zach, 2026-11-28, pick P2 + P4 of robot_sdk
reports/skill-types-and-pendulum-homing-2026-11-28.html): the base is the semantic type a behaviour tree names ("Home"), so any
robot's Home fits the same node; the frozen fields are the skill's config, so they log, diff and serialize; `for_robot` is the
auto-configure ("I really like auto configuring skills"); the return type (a typed plan) is what every implementation must give.
Prior art: scikit-learn estimators (frozen params, one method, the type is the base class), BehaviorTree.CPP node models, RobMoSys's
skill level.

The call keeps the description's nominal values, this copy's RobotConfig, and the calibrated parameter overlay explicit.
None selects nominal parameters.

WHY nothing here imports robot_msgs at module level: `import robot_skills` must load neither robot_msgs nor numpy (tests/test_calibrate.py
holds it), so a behaviour tree can name a skill type without pulling the control stack in.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Skill(ABC, Generic[T]):
    """A skill type. Subclass it once per TYPE (`Home(Skill[HomePlan])`), then once per implementation as a frozen dataclass:

        @dataclass(frozen=True)
        class HomePendulumBottom(Home):
            speed_deg_s: float = 2.0
            def __call__(self, description, config, parameters=None) -> HomePlan: ...

    An implementation says which robot copies it serves (`fits`) and how it configures itself from one (`configure`); the type's
    `for_robot` picks the first implementation that fits, in definition order."""

    @abstractmethod
    def __call__(self, description: Any, config: Any, parameters: Any = None) -> T:
        """The plan for this robot copy. Pure: the same inputs give the same (byte-identical) plan, and nothing is read from a robot."""

    @classmethod
    def fits(cls, description: Any, config: Any, parameters: Any = None) -> bool:
        """Whether this implementation serves this robot copy. The default: no (an implementation opts in)."""
        return False

    @classmethod
    def configure(cls, description: Any, config: Any, parameters: Any = None) -> Skill[T]:
        """This implementation configured from the copy. The default: its field defaults."""
        return cls()

    @classmethod
    def implementations(cls) -> tuple[type[Skill[T]], ...]:
        """Every concrete implementation of this type imported so far, in definition order."""
        found: list[type] = []
        pending = list(cls.__subclasses__())
        while pending:
            sub = pending.pop(0)
            if not inspect.isabstract(sub) and sub not in found:
                found.append(sub)
            pending[:0] = sub.__subclasses__()
        return tuple(found)

    @classmethod
    def for_robot(cls, description: Any, config: Any, parameters: Any = None) -> Skill[T]:
        """The implementation of this type that fits this robot copy, configured from it (LookupError naming the ones tried)."""
        # WHY discover at selection time: a lane can add a fitting skill without editing package exports.
        package = importlib.import_module("robot_skills")
        # WHY skip tasks/ and missions/ (never even their __init__): an implementation is a skill, and tasks import
        # robot_bt (tests/test_layers.py), which a skill-only install does not have.
        # WHY skip pick_loop/ too (Milestone 2, 2026-12-10, tests/test_import_light.py): it is the pick pipeline on
        # robot_grasp_selector and holds no Skill implementation; walking it made homing a pendulum need the grasp selector.
        skipped = ("robot_skills.tasks", "robot_skills.missions", "robot_skills.pick_loop")
        left_out: list[str] = []

        def load(name: str):
            # WHY only a dependency that is not installed is passed over (and named below if nothing fits): a skill module
            # may need its own package (skills/calibrate/probe_surfaces needs robot_probe); any other failure still raises.
            try:
                return importlib.import_module(name)
            except ModuleNotFoundError as error:
                if not error.name or error.name.split(".")[0] == "robot_skills":
                    raise
                left_out.append(f"{name} (needs {error.name})")
                return None

        def walk(path, prefix: str) -> None:
            for found in pkgutil.iter_modules(path, prefix=prefix):
                if found.name in skipped:
                    continue
                module = load(found.name)
                if module is not None and found.ispkg:
                    walk(module.__path__, f"{found.name}.")

        walk(package.__path__, "robot_skills.")
        tried = cls.implementations()
        for implementation in tried:
            if implementation.fits(description, config, parameters):
                return implementation.configure(description, config, parameters)
        names = [t.__name__ for t in tried]
        robot = getattr(config, "name", "") or getattr(description, "name", "") or type(description).__name__
        missing = f"; left out, a dependency is not installed: {', '.join(left_out)}" if left_out else ""
        raise LookupError(f"no {cls.__name__} implementation fits {robot!r} (tried {names}{missing})")


__all__ = ["Skill"]
