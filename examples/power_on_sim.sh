#!/bin/bash
# Plug the bam_fb_v2 sim twin in four times (examples/power_on_sim.py): PowerOn decides what runs, the routines write the
# deployment folder. The full-arm twin's Python (conveyor_cell_sim.sh's recipe: bam_rack_twin's venv + sim2real's
# site-packages, the sibling repos on the path, bam_belt_background, robot_diagnostics):
#
#   /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- /home/bam/robot_skills/examples/power_on_sim.sh --seed 7 --out /tmp/power-on-sim
#
# WHY through no_device_run.py: a sim lane never opens the real bus (bam_ws feedback-lanes-no-device-sandbox).
# `--media <run folder>` instead renders that run's hero video and arm figures (examples/power_on_media.py).
H=/home/bam
# WHY this checkout, not $H/robot_skills: a worktree must run its own tree and leaves (setup-routines-sim, 2026-12-06)
RS="$(dirname "$(dirname "$(readlink -f "$0")")")"
SCRIPT=power_on_sim.py
if [ "$1" = "--media" ]; then shift; SCRIPT=power_on_media.py; fi
exec env -u VIRTUAL_ENV BAM_LANE_NO_DEVICES=1 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=$RS/src:$RS/tests:$H/robot_msgs/src:${ROBOT_MODELS_SRC:-$H/robot_models/src}:${SIM2REAL_SRC:-$H/sim2real/src}:$H/robot_controllers/src:$H/bam_ws/src/dev/bam_cad_descriptions:$H/bam_ws/src/core/bam_robot_descriptions/src:$H/robot_bt/src:$H/data_recorder/src:$H/bam_ws/src/core/mdp/agent/world_model/bam_belt_background:$H/robot_diagnostics/src \
  nice -n 19 $H/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -c 'import site,sys,runpy; site.addsitedir("/home/bam/sim2real/.venv/lib/python3.14/site-packages"); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
  "$(dirname "$(readlink -f "$0")")/$SCRIPT" "$@"
