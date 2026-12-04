# Watchdog gap root cause — real five-bar pick runs, 2026-12-03/04

Read-only analysis (no code or hardware touched). Pin `armhold-next11` @ bam_ws `3aa21af64`.
Sources: each run's `pick_loop.json` (`keep_fed.stalls`, `plant_watchdog_resets`, `realtime`,
`fdcanusb_nudge`), `profile.trace.json` (bam_trace), the run log and `*.host_snapshot.txt`, all from
`/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/`. Scripts and copies:
`/tmp/claude-1000/-home-bam-bam-ws/1676f31c-c628-4e97-b760-54e9ab9545fc/scratchpad/` (`ext.py`, `gap.py`, `open.py`, `win.py`).

## Caveats on the evidence

- **The trace stops recording a function after its first 256 calls** (`otherData.bam_trace.capped`, `cap: 256`). In
  long runs (070538, 071807) the hot path (`ArmPlant.step`, `BusPlant._cycle`, `feed_keep.tick`) has no spans near the
  trip. Only 071321, which tripped 3.7 s in, has a complete per-exchange trace.
- **Trace thread labels are stale.** bam_trace keys threads by Python ident, and pthread idents are reused, so the
  KeepFed thread shows up as "fdcanusb-nudge-fd17". In 070538 its tid in the trace is 3451170, while the real one in
  `realtime.tid` is 3451986. Identify threads by span names (`KeepFed._feed`), not by label.
- **`keep_fed.stalls` is the most reliable per-trip evidence.** Each stall record holds the change in
  `/proc/<tid>/schedstat` run-queue time, for both the stage thread and the feeder, over exactly that gap.

## (1) Per trip: the gap, and what overlapped it

The run-queue columns are seconds the thread was runnable but not on a CPU during the gap. Load is the 1-minute load
average at the powered start, on 24 threads.

| run | trip | stall gap | stage run-queue | feeder run-queue | GC / major faults | load | class |
|---|---|---|---|---|---|---|---|
| 033928 | watchdog CAN 11-16, 0.421 s, then the hold exchange timed out | 0.540 | 0.429 | 0.245 | 0 / 0 | 77.6 | A |
| 045317 | watchdog CAN 11, 0.369 s (t = 136.68 s) | 0.297 | 0.284 | 0.060 | 0 / 0 | 58.8 | A |
| 045317 (end) | bus exchange TimeoutError after 0.173 s | - | - | - | - | 58.8 | B |
| 054952 | bus exchange TimeoutError 0.152 s, then watchdog 0.045 s | 0.993 | 0.016 | 0.404 | 0 / 0 | 58.7 | B; nudge: adapter silent, unfed 1032 ms |
| 060757 | bus exchange TimeoutError 0.152 s, then watchdog 0.192 s | 1.305 | 0.012 | 0.406 | 0 / 0 | 57.6 | B; adapter unfed 1335 ms |
| 070538 | watchdog CAN 11-16, 0.393 s | 0.435 | 0.356 | 0.200 | 0 / 0 | 57.4 | A |
| 071321 | watchdog CAN 14, 0.212 s | 0.234 | 0.156 | 0.120 | 0 / 0 | 69.8 (rising from 38) | A |
| 071807 | bus exchange TimeoutError 0.168 s, then watchdog 0.163 s | 0.634 | 0.118 | 0.148 | 0 / 0 | 10.3 | B; adapter unfed 664 ms, first byte back after 104 ms |

Every run had the real-time setup in place: the feed thread on SCHED_RR 20, every bus call relayed to it, and the
cyclic GC held and frozen (`gc_max_pause_s` 0). No SIGXCPU demotion was recorded.

### 071321: complete trace, times in ms relative to the trip (0 = `_watchdog_reset`)

- -275.1: a feeder exchange (`BusPlant._cycle`) takes **64.9 ms**. A normal exchange takes 15-20 ms.
- -207.9 to -63.7: the stage thread (MainThread, inside a move: `PanDriver.send`, then `KeepFed.send_j1`) waits
  **144.2 ms** for the relay. When the relayed `BusPlant.send_j1` finally runs on the feeder at -63.7, it takes 0.01 ms.
- **No traced span starts or ends on any thread during those 144 ms:**
  - the stage was blocked in the relay wait;
  - the feeder was at the top of `KeepFed._feed`;
  - the nudge thread was in `_poll_nudges`;
  - the file writer was in `BackgroundWriter._run`, idle.
- The plan worker and the record writer are separate processes, so they share no GIL with the run.
- In short, no numpy, heightmap, planning, file write, fork or GC was running in the process. The process was simply
  off the CPU: stage run-queue 156 ms, feeder run-queue 120 ms.
- -62.7: the next exchange finds CAN 14 in mode 11. Its gap since the last command was 212 ms, against the board's
  0.2 s timeout.

### 070538: the trace is capped, so this rests on the stall record

- Over the gap, MainThread is inside `MoteusClaw._settle`: the claw opening after the grasp, polling through
  `mover.dwell` and `driver.read`, which is relayed.
- No other traced work was open on any thread.
- The trip surfaced on the dwell's relayed read (`fivebar_plant._judge` -> `_watchdog_reset`).
- The stall record says the stage thread spent 356 ms and the feeder 200 ms of the 435 ms gap waiting on the run queue.

### 071807: the adapter class

- The stage was mid-move (`run_tape_on_the_clock`).
- The nudge helper wrote a silence nudge at -130.8 ms, and `_lost_exchange` raised TimeoutError at 0.
- The host had nothing busy; the fdcanusb adapter stopped answering.

## (2) Common cause

There are two separate classes.

### A: host CPU starvation of the whole pick process (033928, 045317 CAN 11, 070538, 071321)

- Run-queue time covers 52-96 % of each gap for the stage thread, and 20-51 % for the SCHED_RR feeder.
- GC pauses 0, major faults 0, no traced computation holding the GIL.
- Every one of these ran at load 57-78. The load came from `rgbm_train` (4-5 processes at 2-7 GB each, in
  `app.slice/rgbm-train-ftkinect.service`) plus sim jobs.
- The trigger is the GIL inversion that was suspected, but nothing in the process was *computing* when it happened:
  - With relay on, the feeder needs the GIL for every step.
  - The SCHED_OTHER stage thread wakes every 50 ms (`RELAY_WAIT_POLL_S`) and briefly holds the GIL, as do the writer
    and the nudge thread.
  - Under this load, any of them gets preempted while holding the GIL and stays queued for 100-400 ms.
  - On top of that, the RR feeder itself shows 60-245 ms of run-queue time, so SCHED_RR is not protecting it on this
    host.
- Supporting evidence:
  - The kernel logged `sched: RT throttling activated` at Dec 03 22:58:08 MST. That message prints only once per boot.
  - Right now the live `keep-fed` thread shows 2552 involuntary switches in 265 s, and IRQ threads at FIFO 50
    (`irq/106-nvidia`, `card2-crtc*`) outrank it.
- `POWERED_CPU_AFFINITY` (0-1, 6-15, 18-21) confines the arm process, but nothing keeps the training job off those
  same CPUs.

### B: fdcanusb adapter silence (054952, 060757, 071807, and the end of 045317)

- The exchange itself got no reply: the nudge ledger shows the adapter silent for 664-1335 ms, and the stage
  run-queue time is small.
- 071807 hit this at load 10.
- This is not a host-scheduling problem. It is the known shared-USB-controller adapter stall.

Side finding: the boards are configured with `servo.default_timeout_s` = 0.2 s (`gains_check` reads 0.2 on every
board), but `fivebar_plant.WATCHDOG_S` = 0.25. So the trip text says "watchdog 0.25 s", and every budget built on
0.25 s is 50 ms too generous. CAN 14 lapsed at 0.212 s.

## (3) Smallest fixes, in order

1. **Keep bulk CPU work off the arm's CPUs while a `fivebar-powered-*` unit is active.** Set
   `AllowedCPUs=2-5,16-17,22-23` on `rgbm-*` and sim units, in fleet-throttle or the units themselves, or pause
   `rgbm_train`.
   - Changes no arm code, and closes class A by evidence: all four class-A trips were at load ≥ 57; the load-10 run
     (071807) had none.
2. **In code: stop the feed depending on the GIL.** Today `keep_fed.KeepFed._feed` -> `_feed_step` ->
   `BusPlant._cycle` runs Python per frame.
   - The minimum is a GIL-free re-send of the last encoded frame, pinned to one reserved CPU. That is a native or
     ctypes thread, or a separate process holding the fdcanusb, with arm-hold's split as the model.
   - Raising `POWERED_SWITCH_INTERVAL_S` or adding `gc.freeze` will not help: GC is already frozen, and the gaps are
     scheduler time, not bytecode.
3. **Stopgap: line up the watchdog constants.** Set `fivebar_plant.WATCHDOG_S` to 0.2 to match the boards. Raising
   the boards' `default_timeout_s` toward 0.4-0.5 s would have absorbed 071321, 045317 CAN 11, 070538 and 071807's
   watchdog part, but not the class-B adapter stalls. It also lengthens how long a board coasts on its last command
   when the host dies, so that is the arm owner's call.
4. **Class B is separate work.** It is the fdcanusb or USB stall: move one adapter to another controller, or the
   PPPS 5 V cut recovery. No host change closes it.
