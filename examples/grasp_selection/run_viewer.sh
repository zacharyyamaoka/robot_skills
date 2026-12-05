#!/usr/bin/env bash
# The grasp selection viewer (viewer.py): select_grasps on recorded looks, both arms, in the five-bar's rack venv (its IK is the
# planner's own, bam_rack_twin) with viser from the grasp viewer's venv appended (same Python 3.14, the rack's numpy first).
#
#   examples/grasp_selection/run_viewer.sh [--looks FOLDER] [--port 8815] [--look STEM]
#
# GRASP_RACK: the bam_rack_twin checkout whose venv runs it (default the arm-hold checkout, as pick_loop_agent scripts/pick20_fivebar.sh).
# The sidebar drag handle and the order colours are bam_traj_gen's viewer helpers, read from bam_ws origin/main into a cache.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
skills="$(cd "$here/../.." && pwd)"
rack="${GRASP_RACK:-/home/bam/bam_ws-armhold/src/dev/bam_rack_twin}"
helpers="${XDG_CACHE_HOME:-$HOME/.cache}/grasp_selection_viewer/traj_gen_helpers"
mkdir -p "$helpers"
for f in sidebar_resize.py waypoint_markers.py; do
  git -C "${BAM_WS:-$HOME/bam_ws}" show "origin/main:src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/examples/$f" > "$helpers/$f.new" 2>/dev/null \
    && mv "$helpers/$f.new" "$helpers/$f" || true
done
export BAM_TRAJ_GEN_EXAMPLES="$helpers"
# pick_loop_agent: the five-bar sim's own J1 range (sim_envelope.widen_j1), read-only
export PYTHONPATH="$skills/src:${ROBOT_REACH_SRC:-/home/bam/robot_reach/src}:${PICK_LOOP_AGENT_SRC:-/home/bam/pick_loop_agent/src}${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYTHONDONTWRITEBYTECODE=1
exec env -u VIRTUAL_ENV "$rack/.venv/bin/python" -P "$here/viewer.py" "$@"
