# Robot Skills

Reusable robot operations that a script, operator interface, or behavior tree can call. The deployment supplies the robot-specific executor. A behavior tree can invoke one skill through an action leaf or compose several as a subtree.

## Recover to Ready

`recover_to_ready(execute)` calls one configured recovery executor and returns a `RecoveryResult` with `ready`, the original result text, and the executor's evidence. The first executor is BAM FB's existing full-arm `recover_to_ready`, bound with the twin, joint reference map, bench, gravity compensation, and cell.

The first integration uses the stock simulated plant and its existing Ready criterion. The near-fold refusal remains a failed recovery. The [Robot Recovery track](https://robot-recovery-skill-agent.zacharyyamaoka.com/) develops and scores expanded recovery coverage.

## Verify against the BAM FB twin

Run with the existing BAM rack twin environment. The example checks a tray start that lifts and reaches Ready and a near-fold start that refuses.

```bash
PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_models/src:/home/bam/robot_msgs/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/verify_bam_fb.py
```

See the [simulation review](reports/recover-to-ready.html) for the two outcomes and package boundaries.

### Replay the measured cold start

This replay takes the recorded optical shoulder angles and the archived homing check as separate inputs. The optical pose is timestamped November 25 and the reference check November 27. The twin's valid truth map isolates the software pose refusal. The later homing record independently shows that the real arm's references were stale.

```bash
PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_models/src:/home/bam/robot_msgs/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/replay_bam_fb_cold.py /archive/datasets/bam_rig/full_arm/return_home/cold_recovery_20261126T0536Z/optical_sag.json /archive/datasets/bam_rig/full_arm/return_home/arm-priority-recheck-20261127T1124Z.S5gnQF/current-homing.json
```

The stock assembly's start is past straight with J3 at +3.10° and a closure fold margin of 0.01962. The stock Ready target is on the working configuration. Warm recovery requires a margin of 0.030. The stock sample check requires 0.050 and J3 at or below −3°. The replay checks the stock button's refusal before any five-bar command or simulation time step. The wrist, claw and support geometry are outside the scope of this shoulder admission replay.

A separate geometry screen used the archived measured-pose CAD scene and the three nearest stock-admitted endpoints from the cold-run path search. Each straight actuator-space path was sampled at 41 points with J1, wrist and claw fixed. All three paths deepened support penetration in each modeled scene, by 4.78–5.00 mm on the belt and 0.24–0.36 mm in the marker-under-jaw stress model. Two belt paths ended with positive clearance despite penetrating the belt along the way. A safe full-arm egress needs trajectory and contact evidence beyond these endpoint checks.
