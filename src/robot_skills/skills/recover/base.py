"""Pure recovery plans from a robot copy and its observed start."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from ..skill import Skill

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.sensor import JointState


class Recover(Skill["JointCommandSequence"]):
    """The skill type for returning a robot from an explicit joint state."""

    @abstractmethod
    def __call__(
        self, rd: Any, config: Any, parameters: Any, start: JointState
    ) -> JointCommandSequence:
        """Plan a recovery from `start` for the supplied robot copy."""
