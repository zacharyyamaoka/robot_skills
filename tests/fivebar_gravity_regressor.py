"""The CAD five-bar's gravity regressor in every moving body's mass AND first moment: the seam mass_id's first-moment fit reads
(tests/test_mass_id_measured_plant.py, 2026-12-02).

    rd, config = fivebar_description()
    rd.gravity_parameters["l2"]      # (m kg, hx, hy, hz kg.m): the CAD prior, h = m c in the body's own frame
    fixed, columns = rd.gravity_regressor(q)   # holding torque = fixed + columns @ theta, four columns per body in that order

WHY masses and first moments: gravity is linear in each body's (m, m c) (the potential energy is -g . sum(m p_origin + R h)), so a fit
over them is least squares. A mass-only fit at the CAD centres of mass cannot represent a body whose COM moved, and the measured 15c
masses moved several (the shoulder's 32 mm across the plane, l2's ~45 mm along the forearm): on the measured plant the best three-mass
CAD-COM fit misses by > 2 % with l1 3.56 kg and c2 negative. The prior art is bam_ws bam_pid_tunning docs/mass_refit (the 15c file's own
estimator: theta = (m at the body origin, h = m c in the body frame) of every body, ridge around the CAD).

Nominal geometry and CAD priors only (robot_controllers' five-bar at nominal=True): never the plant's masses. The mass-only seam
(`nominal_masses_kg`, `gravity_terms`) is test_mass_id._fivebar_copy's, unchanged, so the planner's feed-forward and every other
consumer of it (CalibrateKt, CalibrateFriction) see the same CAD gravity as before.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from test_mass_id import JOINTS, _fivebar_copy


@dataclass(frozen=True)
class FivebarGravityDescription:
    """test_mass_id's five-bar copy (its mass-only seam, its joint names) plus the first-moment seam.

    gravity_parameters: body -> the CAD prior (m, hx, hy, hz), h = m c in the body's frame (kg, kg.m), every body that moves.
    gravity_regressor(positions) -> (fixed (6,), columns (6, 4 x bodies)): N.m per kg at the body's origin, then N.m per kg.m of first
    moment along the body's x, y, z; joint order mass_joint_names. fixed is what no listed body carries (zero to rounding here).
    """

    inner: object
    gravity_parameters: Mapping[str, tuple[float, float, float, float]]
    _regressor: Callable[..., tuple[np.ndarray, np.ndarray]]
    mass_joint_names = JOINTS

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def nominal_masses_kg(self):
        return self.inner.nominal_masses_kg

    def gravity_terms(self, positions):
        return self.inner.gravity_terms(positions)

    def gravity_regressor(self, positions):
        return self._regressor(positions)


def fivebar_description():
    """(rd, config): the CAD five-bar with the mass-only seam and the first-moment seam (nominal geometry, CAD priors)."""
    import mujoco
    from robot_controllers.bench import fivebar

    mass_rd, config = _fivebar_copy()
    model = fivebar.load_model(nominal=True)
    chain = fivebar._Chain(model)
    gravity = fivebar.fivebar_feedforward("gravity")
    # every body that moves with a drive and has mass: the base is fixed to the world, so its gravity reaches no drive
    bodies = [body for body in range(1, model.nbody) if model.body_mass[body] > 0 and _moving_ancestors(model, body)]
    priors = {model.body(body).name: (float(model.body_mass[body]), *(float(model.body_mass[body]) * model.body_ipos[body]))
              for body in bodies}
    theta = np.concatenate([priors[model.body(body).name] for body in bodies])
    zero = np.zeros(len(JOINTS))
    origin_jac = np.empty((3, model.nv))
    axis_jac = np.empty((3, model.nv))

    def regressor(positions):
        _, _, _, basis = chain.state(positions, zero, zero)
        data, down = chain.data, -model.opt.gravity
        columns = []
        for body in bodies:
            origin = data.xpos[body].copy()
            frame = data.xmat[body].reshape(3, 3)
            mujoco.mj_jac(model, data, origin_jac, None, origin, body)
            columns.append(down @ origin_jac @ basis)
            for axis in range(3):
                # WHY a point one metre along the body's own axis: mj_jac is linear in the point, so the difference is exactly the
                # rotation's derivative d(R e_k)/dq, the column of that first-moment component (no finite-difference step)
                mujoco.mj_jac(model, data, axis_jac, None, origin + frame[:, axis], body)
                columns.append(down @ (axis_jac - origin_jac) @ basis)
        matrix = np.column_stack(columns)
        return gravity(positions, zero, zero) - matrix @ theta, matrix

    rd = FivebarGravityDescription(mass_rd, MappingProxyType(priors), regressor)
    return rd, config


def _moving_ancestors(model, body) -> int:
    """How many degrees of freedom sit between `body` and the world (0: welded to the base)."""
    count = 0
    while body > 0:
        count += int(model.body_dofnum[body])
        body = int(model.body_parentid[body])
    return count


__all__ = ["FivebarGravityDescription", "fivebar_description"]
