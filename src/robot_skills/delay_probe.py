"""Probe command latency with signed effort steps and timestamped effort feedback."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from itertools import pairwise
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import LatencyModel
    from robot_msgs.control import JointCommandSequence, ServoCommand
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


_PROBE_EFFORT = 0.30
_PULSES = (
    ("baseline", 0.0, 0.15),
    ("positive pulse", 1.0, 0.10),
    ("negative pulse", -1.0, 0.20),
    ("positive return pulse", 1.0, 0.10),
    ("release", 0.0, 0.15),
)


def delay_probe_sequence(rd: Any, config: RobotConfig) -> JointCommandSequence:
    """Plan balanced signed effort pulses over the configured joints, in their joint order."""
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.helpers import wait
    from robot_msgs.control.primitives import Command

    names = config.joints.names
    if not names:
        raise ValueError("delay probe requires at least one configured joint")
    limits = config.components.get("limits")
    effort_limits = {}
    if limits is not None and limits.max_effort is not None:
        effort_limits = dict(zip(limits.joint_names, limits.max_effort, strict=True))
    caps = {joint: min(_PROBE_EFFORT, float(effort_limits.get(joint, _PROBE_EFFORT))) for joint in names}
    if any(cap <= 0.0 for cap in caps.values()):
        raise ValueError("delay probe requires a positive effort limit on each configured joint")

    steps = []
    for name, level, duration in _PULSES:
        # WHY zero-gain hold: it keeps a finite position field; the signed feed-forward alone drives effort.
        commands = tuple(
            JointCommand.hold(joint, max_effort=caps[joint], feedforward_effort=level * caps[joint],
                              stiffness=0.0, damping=0.0)
            for joint in names
        )
        steps.append(Command(commands, name=name))
        steps.extend(wait(duration, name=name))
    return JointCommandSequence(name="command delay probe", joint_names=names, steps=tuple(steps))


def _check_times(times: Sequence[float], source: str) -> None:
    if not all(map(isfinite, times)) or any(first >= second for first, second in pairwise(times)):
        raise ValueError(f"{source} timestamps must be finite and strictly increasing")


def _joint_brackets(
    commands: Sequence[ServoCommand], run: SequenceRun, joint: str, sample_times: Sequence[float]
) -> list[tuple[float, float]]:
    edges = []
    last_effort = None
    end = sample_times[-1]
    for command in commands:
        index = command.name.index(joint)
        sent = float(command.header.stamp)
        if command.mode is not None and command.mode[index] != "position":
            end = sent
            break
        if command.feedforward_effort is None or not isfinite(command.feedforward_effort[index]):
            raise ValueError(f"{joint} is missing commanded effort")
        effort = float(command.feedforward_effort[index])
        if last_effort is not None and effort != last_effort:
            edges.append((sent, last_effort, effort))
        last_effort = effort
    if len(edges) < 2:
        raise ValueError(f"{joint} needs at least two commanded effort edges")

    measured = []
    for state in run.states[:bisect_right(sample_times, end)]:
        index = state.name.index(joint)
        if state.effort is None or not isfinite(state.effort[index]):
            raise ValueError(f"{joint} is missing measured effort")
        measured.append(float(state.effort[index]))

    # WHY measured effort: the donor's position alignment mixes the bus with friction and servo-loop lag.
    # The first sustained halfway crossing after a signed edge brackets the effort response on the host clock.
    brackets = []
    next_edge_times = [edge[0] for edge in edges[1:]] + [end]
    for (sent, before, after), next_sent in zip(edges, next_edge_times, strict=True):
        first_sample = bisect_right(sample_times, sent)
        last_sample = bisect_right(sample_times, next_sent)
        direction = 1.0 if after > before else -1.0
        threshold = (before + after) / 2.0
        for index in range(max(1, first_sample), last_sample - 1):
            previous, current, following = measured[index - 1:index + 2]
            if direction * (previous - threshold) < 0.0 <= direction * (current - threshold) and (
                direction * (following - threshold) >= 0.0
            ):
                brackets.append((max(0.0, sample_times[index - 1] - sent), sample_times[index] - sent))
                break
        else:
            raise ValueError(f"{joint} has no sustained effort response to the edge sent at {sent:g} s")
    return brackets


def identify_delay(rd: Any, runs: Iterable[tuple[Sequence[ServoCommand], SequenceRun]]) -> LatencyModel:
    """Estimate the median command-to-measured-effort delay from completed probe runs.

    Commands and samples need a common clock and feedback in the same units as feed-forward effort. The estimate
    uses the midpoint of each sample bracket. Feedback transport or actuator response time can contribute to the result.
    """
    from robot_models.results import LatencyModel

    brackets = []
    run_count = 0
    for commands, run in runs:
        if run.status != "done" or not commands or not commands[0].name or len(run.states) < 2:
            return LatencyModel(detail="a completed probe with command and effort records is required")
        sample_times = [float(state.header.stamp) for state in run.states]
        try:
            _check_times([float(command.header.stamp) for command in commands], "command")
            _check_times(sample_times, "sample")
            for joint in commands[0].name:
                brackets.extend(_joint_brackets(commands, run, joint, sample_times))
        except ValueError as problem:
            return LatencyModel(detail=f"run {run_count + 1}: {problem}")
        run_count += 1

    if not brackets:
        return LatencyModel(detail="at least one completed probe is required")
    lower, upper = zip(*brackets, strict=True)
    return LatencyModel(
        ok=True,
        delay_s=median((start + end) / 2.0 for start, end in brackets),
        detail="median of command-to-effort edge intervals",
        evidence={"runs": run_count, "effort_edges": len(brackets),
                  "max_bracket_s": max(end - start for start, end in brackets),
                  "median_lower_s": median(lower), "median_upper_s": median(upper)},
    )


__all__ = ["delay_probe_sequence", "identify_delay"]
