import json, os, re, time, calendar, collections, statistics
SP = "/home/bam/.cache/robot_skills_uptime"; __import__("os").makedirs(SP, exist_ok=True)
o=json.load(open(SP+"/census_out.json"))
runs=json.load(open(SP+"/runs.json"))
def ep(s): return calendar.timegm(time.strptime(s[:19],"%Y-%m-%dT%H:%M:%S"))
NOW=ep(o["now"]); W24=NOW-86400
PIN="/home/bam/bam_rig_runtime/armhold-c4f6d30ef/src/dev/bam_rack_twin/bam_rack_twin/hardware/"
LIVE="/home/bam/bam_rig_plans_live/pick_fast/"
LOG="/home/bam/.local/share/bam_rig_plans/pick_fast/coordinator/lift_drop_loop.log"
TRIPREC=PIN+"trip_recover.py (--session-trip-recover 3; repick.py:5955-6020)"
RH=LIVE+"lift_drop_loop.sh:53-66 (bam_robot_activity.runner --return-home, 3 tries then PAUSE)"
BRAKED=LIVE+"lift_drop_loop.sh:43-51 (since 12-03 11:54Z a braked hand-back gets no auto return-home: OBSBOT snap + PAUSE + coordinator inspection)"
META={
 "bus_exchange_timeout":dict(name="Bus exchange timeout (fdcanusb OUT stall / one board's reply lost, feed starved)",
   signature="PlantTrip: bus exchange failed (TimeoutError: ) after 0.15-1.2 s; ... (a lost frame) | PlantTrip: held start: the hold exchange failed (TimeoutError: )",
   detected_at=[PIN+"fivebar_plant.py:2267 (what = 'bus exchange failed ...')", PIN+"fivebar_plant.py:2918-2972 (_lost_exchange -> PlantTrip)", PIN+"fivebar_plant.py:1353,1404 (held start)"],
   recovered_by="Held ('a lost frame') trips mid-session: none recovered in-session in 7 d (trip_recover only took wrist trips that ended as held + recovered; 6 bus trips were 'recovered': false or ended the session). Session-ending: launcher stock return-home (auto) or, since 12-03 ~11:48Z, braked hand-back -> PAUSE -> coordinator inspection + deliberate --keep-out none return-home (manual)."),
 "board_watchdog_mode11":dict(name="Board command watchdog trip (moteus mode 11 = timeout; fault 104 is a flux-braking limiter flag, fault 0 = none)",
   signature="PlantTrip: CAN 11|12 mode 11 fault 104|0; J2 and C1 braked ... CAN [14, 15, 16] braked with them",
   detected_at=[PIN+"fivebar_plant.py:2648-2653 (_judge: mode in (MODE_FAULT, MODE_TIMEOUT) -> PlantTrip)", PIN+"fivebar_plant.py:351 (fault 96-105 = limiter flags, 104 flux braking)"],
   recovered_by="Braked, never in-session. Launcher stock return-home (auto) before 12-03 11:54Z; since then braked hand-back -> PAUSE -> coordinator inspection (manual). The 12:56-13:44Z hold for the route_clearance fix (c4f6d30ef) is counted here. Sim-only tree recovery: robot_skills Recover.xml ResetWatchdog branch (not live). Peer lane claude/watchdog-reset-1203 (STOP + held re-take for mode-11 trips in fivebar_plant/fivebar_homed/trip_recover): branch has no commits past c4f6d30ef yet; not live. Current state: the 13:50Z trip (run 134550) is not recovered - stock return-home still refusing at the census time."),
 "wrist_tracking_trip":dict(name="Wrist tracking trip (W1/W3 error step or tracking error over the line, often with a late reply)",
   signature="PlantTrip: W1's|W3's error stepped +-X deg in one tick (over 0.45|0.7 + late credit for a reply N ms late) ... | W1 is +1.22 deg off its commanded position (over 1.2)",
   detected_at=[PIN+"full_arm.py:979 (step rule)", PIN+"full_arm.py:967 (track rule)", PIN+"full_arm.py:786-807 (WRIST_STEP_TRIP_DEG 0.45, ceiling 0.55; live loop passes --wrist-step-trip-deg 0.7)", PIN+"full_arm.py:1362 (PlantTrip held=True)"],
   recovered_by="Held stop. In-session: trip_recover.py (--session-trip-recover 3, on since 12-03 ~02:xxZ) walks to the park and continues - 8 recovered in-session in 7 d. Past N or a re-trip: session ends -> launcher stock return-home (auto)."),
 "handoff_off_ready":dict(name="Start refused: arm-hold hand-off off READY (sag after bus lapses under a stale gravity-follow marker)",
   signature="RealRefused: REFUSED: the hand-off from arm-hold: off READY by {'C1': 4-13 deg} (over 3 there)",
   detected_at=[PIN+"repick.py:10981 (RealRefused)", PIN+"full_arm_homed.py:971,975 (off READY by ...)"],
   recovered_by="Auto since 12-03 ~11:3xZ: launcher clears the stale arm_hold.gravity_follow marker and waits for a rigid hold (lift_drop_loop.sh:70-78); pin c487a089a+ adds --session-handoff-reready (handoff_reready.py). Before that, launcher stock return-home + new session."),
 "startup_crash_attributeerror":dict(name="Software crash at session start (FirstGraspClaw opening None)",
   signature="AttributeError: 'NoneType' object has no attribute 'board_rad'",
   detected_at=["first_grasp.py:5771 _set_fraction (pin 4b0b64452 traceback in /archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_real_011505.log:150-161)"],
   recovered_by="Next session (launcher loop); the cause was fixed by a pin switch (13048270d 'crash + blind belt step fixes', lift_drop_loop.log 03:17Z). Manual code fix."),
 "board_overtemp":dict(name="Board over-temperature trip",signature="PlantTrip: board temperature [60. 50.] degC at or above 60.0; a controlled stop",
   detected_at=[PIN+"fivebar_plant.py:2806"],recovered_by="Launcher stock return-home + new session after cool-down (no dedicated recovery)."),
 "start_route_refused":dict(name="Start refused: no admitted route from the measured pose",signature="RouteRefused: REFUSED: no admitted route from the measured pose: start: wrist -> READY's orientation ...",
   detected_at=[PIN+"repick.py:7341"],recovered_by="Next session (no motion happened)."),
 "collision_guard_stop":dict(name="Collision guard stop in a leg (host loop aborted)",signature="StageStopped: park->hover: the host loop aborted: ... collision l2_tube",
   detected_at=[PIN+"repick.py:5408", PIN+"pick_stops.py:110"],recovered_by="Launcher stock return-home (auto)."),
 "fivebar_envelope_stop":dict(name="Five-bar envelope check refused a planned leg",signature="FirstGraspStopped: hold empty->park: N five-bar samples outside the envelope",
   detected_at=[PIN+"repick.py:2220"],recovered_by="Launcher stock return-home (auto)."),
 "claw_seek_mismatch":dict(name="Claw seek mismatch at start (claw zero off by a turn)",signature="ClawError: REFUSED (--first-grasp): CLAW_SEEK_MISMATCH",
   detected_at=[PIN+"first_grasp.py:660", PIN+"repick.py:8922"],recovered_by="Manual (pre-launcher session 12-01; launcher now passes --claw-seek-check=off)."),
 "host_reboot":dict(name="Host reboot (boards stayed powered, arm-hold resumed)",signature="lift_drop_loop.log: 'RECOVERED after the 05:44Z host reboot: boards stayed powered (power_on_check all 7 mode 11 ...)'",
   detected_at=[LOG+" (no detector; inferred by the coordinator)"],recovered_by="Manual: coordinator return-home --keep-out none, loop restarted 06:22Z."),
 "session_no_powered_run":dict(name="Session ended before any powered run (seed/hover/preflight refused, or nothing admissible at the look stage)",
   signature="lift_drop_loop.log: 'session N rc 0 ... RESULT: held 0 of 0 cycles; ... run none' | 'seed 2: ... refused: REFUSED: no hover for this spot' | '[preflight-static] REFUSED NO_YAW_ADMITS'",
   detected_at=[LIVE+"lift_drop_session.sh (RESULT line)", PIN+"repick.py (hover/preflight refusals)"],recovered_by="Next session after the launcher back-off (LOOP_BACKOFF_MAX_S 5). Not a fault of the arm: a planning/perception stall."),
 "no_graspable_target":dict(name="Look found no graspable target (belt empty / all refused)",signature="lift_drop_loop.log: 'session N rc 2 : REFUSED: the look: NONE no graspable target (K targets)'",
   detected_at=[LIVE+"lift_drop_session.sh:174"],recovered_by="Next session after back-off; belt step after 2 empty (session rules). No item-feed recovery."),
 "session_timeout_nothing_admissible":dict(name="Session time budget ran out with (almost) no cycle (not settled / nothing admissible)",
   signature="stopped_by: '--session-picks: X min, no cycle starts past --session-max...'",
   detected_at=[PIN+"pick_lift_drop.py:2140", PIN+"pick_session.py:2121"],recovered_by="Next session; then coordinator PAUSE to diagnose (counted under planned_hold)."),
 "planned_session_end":dict(name="Planned session end -> turnaround (return-home + start-up of the next session)",
   signature="summary.result 'complete' with stopped_by '--session-picks N: N cycles run' or none",
   detected_at=[PIN+"pick_session.py (session rules)"],recovered_by="Launcher starts the next session (lift_drop_loop.sh). Pure overhead of session-sized runs."),
 "planned_pause_or_stop":dict(name="Session ended by the PAUSE/STOP file (coordinator)",signature="stopped_by: '--session-stop-file: .../pick_fast/runs/PAUSE exists at the cycle boundary ...'",
   detected_at=[PIN+"pick_session.py:215-218 (STOP_FILE_FLAG)"],recovered_by="Coordinator removes PAUSE (manual). Time after the end that falls inside a logged PAUSE is counted under planned_hold."),
 "arm_busy_other_job":dict(name="Arm busy with another job (rackq job / YIELD / hover run)",signature="lift_drop_loop.log: 'the arm is someone else's right now: wait 60 s'",
   detected_at=[LIVE+"lift_drop_loop.sh:106-107"],recovered_by="Automatic: retries every 60 s."),
 "host_guard_refused_start":dict(name="Host guard refused session start (ClaudeParty YIELD, < 4 GB free RAM, shared supply busy)",
   signature="lift_drop_loop.log: 'REFUSED: a YIELD stands' | 'REFUSED: only 3.8 GB available (< 4.0)' | 'REFUSED: the shared supply stayed busy for 10 min'",
   detected_at=[LIVE+"lift_drop_session.sh:42,51"],recovered_by="Automatic retry by the launcher."),
 "session_killed_by_coordinator":dict(name="Session killed (rc 143) by a coordinator restart",signature="lift_drop_loop.log: 'session N rc 143 : no result line'",
   detected_at=[LOG],recovered_by="Manual restart of the loop."),
 "loop_not_running":dict(name="Pick loop not running (arm unpowered / re-home / commissioning; no session launched)",
   signature="no pick_loop_*_real_* run folder 2026-11-25 20:43Z -> 2026-12-01 21:32Z; journalctl --user -u arm-hold: 'REFUSED: the newest power-on check ... did not find CAN 11 on 0607623A' (11-26 04:24-10:36Z, ~15k restarts)",
   detected_at=["arm-hold unit power-on check (journal); no detector for 'loop not running'"],recovered_by="Manual: Zach power cycle + full 7-joint re-home 11-28 12:37-12:49Z (memory rehome-after-power-cycle-1128); loop restarted by an agent 12-01 21:32Z. No automatic restart."),
}
d7=o["7d"]; d24=o["24h"]
per7=collections.defaultdict(list)
events7=o["events_7d"]
kinds=[]
# evidence: run dirs per kind
ev_paths=collections.defaultdict(list)
for e in events7:
    p=e["source"]
    if p not in ev_paths[e["kind"]] and len(ev_paths[e["kind"]])<8: ev_paths[e["kind"]].append(p)
allk=set(d7["down_by_kind"])|set(d7["counts"])
allk.discard("planned_hold")
for k in sorted(allk, key=lambda k:-d7["down_by_kind"].get(k,0)):
    m=META.get(k, dict(name=k,signature="?",detected_at=[],recovered_by="?"))
    c7=d7["counts"].get(k,0); c24=d24["counts"].get(k,0)
    if k=="loop_not_running": c7=1; c24=0
    kinds.append(dict(id=k, name=m["name"], signature=m["signature"], detected_at=m["detected_at"],
        count_24h=c24, count_7d=c7,
        in_session_recovered_24h=d24["in_session_recovered"].get(k,0), in_session_recovered_7d=d7["in_session_recovered"].get(k,0),
        downtime_s_24h=round(d24["down_by_kind"].get(k,0)), downtime_s_7d=round(d7["down_by_kind"].get(k,0)),
        recovered_by=m["recovered_by"], recovery_observed_7d=o["recovery"].get(k,{}),
        is_arm_fault=k in ("bus_exchange_timeout","board_watchdog_mode11","wrist_tracking_trip","handoff_off_ready","startup_crash_attributeerror","board_overtemp","start_route_refused","collision_guard_stop","fivebar_envelope_stop","claw_seek_mismatch","host_reboot","loop_not_running"),
        evidence=ev_paths.get(k,[])[:8] + ([LOG] if LOG not in ev_paths.get(k,[]) else [])))
kinds.append(dict(id="planned_hold", name="Coordinator / operator PAUSE not caused by a fault (pin switches, reviews, diagnosis holds, hand-teach, calibration, rack slot, Zach's hold)",
    signature="lift_drop_loop.log: 'PAUSE (<reason>): holding at READY until it is removed' ... 'PAUSE removed' (also 'STOP file (HOLD (Zach ...' ... 'STOP lifted')",
    detected_at=[LIVE+"lift_drop_loop.sh (PAUSE/STOP files)"], count_24h=None, count_7d=len([p for p in o["planned_pauses"]]),
    downtime_s_24h=round(d24["down_by_kind"].get("planned_hold",0)), downtime_s_7d=round(d7["down_by_kind"].get("planned_hold",0)),
    breakdown_s_24h={k:round(v) for k,v in d24["planned_sub"].items()}, breakdown_s_7d={k:round(v) for k,v in d7["planned_sub"].items()},
    recovered_by="Manual (coordinator removes PAUSE). PAUSEs caused by a fault (braked inspection, return-home deadlock, 3 refused return-homes, the route_clearance hold) are NOT here: they stay on the fault that caused them.",
    is_arm_fault=False, evidence=[LOG]))
# arm-hold alarms (not attributable to pick downtime)
alarms=collections.Counter(); alarms24=collections.Counter()
for l in open("/home/bam/.local/state/rack/arm_hold_alarms.jsonl"):
    r=json.loads(l); s=r.get("started_utc") or r.get("utc"); t=calendar.timegm(time.strptime(s[:19],"%Y-%m-%dT%H:%M:%S"))
    if t>=NOW-7*86400: alarms[r["kind"]]+=1
    if t>=W24: alarms24[r["kind"]]+=1
for ak,nm,det in (("watchdog_lapse","arm-hold READY-hold watchdog lapse (boards unheard > 0.25 s, re-taken)","arm_hold.py (alarm kind watchdog_lapse)"),
                  ("lapse","arm-hold lapse (all boards timed out, ramped back)","arm_hold.py (alarm kind lapse)"),
                  ("drift","arm-hold drift alarm (> 2 deg)","arm_hold.py (alarm kind drift)"),
                  ("return_home_failed","Recovery failure: stock return-home tripped/refused","fullarm_return_home (alarm kind return_home_failed)")):
    kinds.append(dict(id="armhold_"+ak, name=nm, signature=f"~/.local/state/rack/arm_hold_alarms.jsonl kind '{ak}'", detected_at=[det],
        count_24h=alarms24.get(ak,0), count_7d=alarms.get(ak,0), downtime_s_24h=None, downtime_s_7d=None,
        recovered_by="arm-hold re-takes the boards itself (lapses); return_home_failed -> launcher retries 3x then PAUSE for manual one-off" if ak!="drift" else "none (alarm only)",
        is_arm_fault=True, evidence=["/home/bam/.local/state/rack/arm_hold_alarms.jsonl"],
        note="Happens while the arm waits at READY or during recovery; its downtime is already inside the pick-loop kinds (e.g. handoff_off_ready, board_watchdog_mode11), so it is not double-counted."))
# start trips cross-cut
start=[]
for r in runs:
    if not r["cycles"] and (r["result"] or "").startswith("PlantTrip") and r["end"]>=NOW-7*86400: start.append(r)
fault_rank=sorted([k for k in kinds if k.get("is_arm_fault") and k["downtime_s_7d"]], key=lambda k:-k["downtime_s_7d"])
rank24=sorted([k for k in kinds if k["downtime_s_24h"]], key=lambda k:-k["downtime_s_24h"])
rank7=sorted([k for k in kinds if k["downtime_s_7d"]], key=lambda k:-k["downtime_s_7d"])
res=dict(
 schema="robot_skills/uptime-fault-census/1",
 written_utc=o["now"], written_by="read-only census (Claude Opus 5.5); builder: robot_skills docs/uptime runs.py -> census.py -> build.py, method below",
 window=dict(last_24h=d24["W"], last_7d=d7["W"], since_first_pick_session_in_window=o["since_first_session"]["W"]),
 uptime_pct_24h=round(d24["uptime_pct"],2), uptime_pct_7d=round(d7["uptime_pct"],2),
 uptime_pct_since_first_session=round(o["since_first_session"]["uptime_pct"],2),
 picking_s_24h=round(d24["up_s"]), downtime_s_24h=round(d24["span_s"]-d24["up_s"]),
 picking_s_7d=round(d7["up_s"]), downtime_s_7d=round(d7["span_s"]-d7["up_s"]),
 attempts_24h=d24["attempts"], attempts_7d=d7["attempts"],
 definitions=dict(
  attempt="a cycle that descended and closed the claw, held or not: attempt_rate.classify (~/.local/share/bam_rig_plans/pick_fast/coordinator/attempt_rate.py), on attempts.jsonl of every pick_loop_*_real_* run folder (/home/bam/bam_rig_runs + /archive/datasets/bam_rig/rack_2026-11-10/fivebar_real, one copy per run)",
  picking_time="union over runs of [attempt_k start, attempt_k+1 start] within one run (cut at an in-session trip), plus the last attempt's own duration. Refused/hover cycles between attempts inside a run count as picking.",
  downtime="everything else in the window. Each downtime second goes to the most recent stop event before it (a run's end reason, an in-session trip, a launcher-level refusal, a host reboot), except seconds inside a coordinator PAUSE not caused by a fault -> planned_hold. So 'from the fault until the next attempt' is split, not double-counted, when a second event (e.g. a failed restart) happens before the next attempt.",
  fault_time="in-session trip: trip_recovery.wall_start; session-ending: the last attempt's wall_end if the run had attempts (the trip came in the next cycle), else the run's summary.json time"),
 top5_by_downtime_24h=[dict(id=k["id"],downtime_s=k["downtime_s_24h"],count=k["count_24h"]) for k in rank24[:5]],
 top5_by_downtime_7d=[dict(id=k["id"],downtime_s=k["downtime_s_7d"],count=k["count_7d"]) for k in rank7[:5]],
 top5_arm_faults_by_downtime_7d=[dict(id=k["id"],downtime_s=k["downtime_s_7d"],downtime_s_24h=k["downtime_s_24h"],count_7d=k["count_7d"]) for k in fault_rank[:5]],
 start_trips_cross_cut=dict(note="PlantTrips with 0 cycles (tripped on the READY->park start route) - the route_clearance feed-starvation family spans two signatures (mode 11 and bus exchange timeout) plus wrist steps; lift_drop_loop.log 13:15Z: 5 of 9 start trips were inside route_clearance; fix c4f6d30ef pinned 13:44Z, first session after it (134550) made 6 attempts then a CAN 11 mode 11 trip.",
   count_7d=len(start), count_24h=sum(1 for r in start if r["end"]>=W24), runs=[r["run"]+" : "+(r["result"] or "")[:70] for r in start]),
 live_work_in_flight=dict(watchdog_reset_lane="branch claude/watchdog-reset-1203 (worktree in another session's scratchpad), no commits past c4f6d30ef at census time; announced in lift_drop_loop.log 13:53:18Z: mode-11/fault-0 trips become STOP + held re-take. The coordinator noted most of today's mode-11 trips carry fault 104, not 0 (here: 6 of 11 in 24 h carry fault 104, 5 carry fault 0).",
   robot_skills_recover_xml="/home/bam/robot_skills/src/robot_skills/skills/trees/Recover.xml lines 50-66: ResetWatchdog branch (sim only)"),
 minipc=o.get("minipc"),
 kinds=kinds,
 planned_pauses_7d=o["planned_pauses"],
 gaps=[
  "Window start (11-26 14:00Z) to 12-01 21:32Z: no pick session ran (459,209 s = 76% of the 7-day window). Attributed to 'loop_not_running'; the reason is reconstructed from the arm-hold journal (boards silent 11-26 04:24-10:36Z), memory rehome-after-power-cycle-1128 and the 12-01 19:40Z coordinator hand-over, not from a ledger - the split between 'unpowered' and 'powered but no one started the loop' is not measured.",
  "Launcher log (lift_drop_loop.log) starts 2026-12-01 23:20Z: sessions 12-01 21:32-23:20Z have run folders but no launcher context (no PAUSE / return-home records).",
  "PAUSE intervals: a few PAUSEs were removed without a 'PAUSE removed' line (e.g. 12-02 23:12Z rack slot); they are closed at the next session start or loop START, so ~1 h on 12-02 23:12Z-12-03 00:22Z (estimate) may be over-counted as planned_hold when the loop process was simply not running.",
  "Return-home / recovery duration per fault is not separated from the following session's start-up: both sit in the fault's downtime. return_home reports exist per run (/archive/datasets/bam_rig/full_arm/return_home/run_*/report.json) but were not joined.",
  "Fault time for a session-ending trip is approximated by the last attempt's end (the trip came in the next cycle, ~10-15 s later) - error per event < one cycle.",
  "Fault classes are by signature, not root cause: one cause (start-route feed starvation, host load, fdcanusb stall) shows up as mode 11, bus exchange timeout and wrist step trips; the cause split is only in per-run bus_trip_diagnostics/CODEX notes and was not quantified here.",
  "Downtime 'until the next attempt' credits a later planning/perception stall (no_graspable_target, session_no_powered_run) only from the moment it is logged; the start-up time before that refusal stays with the preceding fault.",
  "bam_interventions ledger (~/.local/state/bam-interventions/ledger.jsonl) records agent hand-backs to Zach, not robot interventions - no per-fault human-intervention count was available.",
  "RobotDx (io-diagnostics) recovery ledger and history.json were not joined (no fdcanusb wedge/reset in the run results this week; ~/.local/state/io-diagnostics/recovery not read).",
  "rackq submissions and bam_robot_activity runner spool were not used to time return-homes; the launcher log's 'READY after return-home' / 'DELIBERATE' / 'INSPECTED' lines are the only recovery-mode evidence.",
  "The current trip (run 134550, 13:50Z, CAN 11 mode 11) was still not recovered at the census time; its downtime runs to now and keeps growing.",
  "arm-hold alarm counts (watchdog_lapse 369 in 24 h) appear only from 12-03 - the alarm kind looks new, so 7 d vs 24 h is not comparable.",
 ],
 method_files=dict(runs_root=["/home/bam/bam_rig_runs","/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real","/archive/datasets/bam_rig/minipc/runs"], launcher_log=LOG,
   attempt_rule="/home/bam/.local/share/bam_rig_plans/pick_fast/coordinator/attempt_rate.py", arm_hold_alarms="/home/bam/.local/state/rack/arm_hold_alarms.jsonl",
   journal="journalctl --user -u arm-hold"),
)
os.makedirs("/home/bam/robot_skills/docs/uptime",exist_ok=True)
json.dump(res,open("/home/bam/robot_skills/docs/uptime/fault_census.json","w"),indent=1)
print(json.dumps({k:res[k] for k in ("uptime_pct_24h","uptime_pct_7d","uptime_pct_since_first_session","picking_s_24h","picking_s_7d","attempts_24h","attempts_7d","top5_by_downtime_24h","top5_by_downtime_7d","top5_arm_faults_by_downtime_7d")},indent=0))
print(res["start_trips_cross_cut"]["count_24h"], res["start_trips_cross_cut"]["count_7d"])
for k in kinds: print(k["id"], k["count_24h"], k["count_7d"], k["downtime_s_24h"], k["downtime_s_7d"], k.get("recovery_observed_7d"))
