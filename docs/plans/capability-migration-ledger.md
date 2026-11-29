# Capability migration ledger

Device-free migration. PASS requires the dispatcher’s independent §7 checks.
Pending means the lane has no acceptance verdict yet.

The first ten candidate implementations ran after their own acceptance was pinned. The remaining implementations wait for the complete Wave 1 acceptance set.

## Wave 0 bases

| Repository | Committed base |
| --- | --- |
| robot_msgs | `06da7ad25bbf34f352afed62507288d29a6f8d28` |
| sim2real | `b478f696ee55fb1eaffbe077ed4bc219df10e1b6` |
| robot_models | `2d65d4aa08af58e58de8db82c5b7dfa7940fb837` |
| robot_skills | `8c5009c217179a45f8be5167f49ae031af5e8dce` |
| robot_bt | `1561de7e97960f2ed21f108f9f7683a3a5bdcbc5` |

The robot_msgs channel commit is in the original base. The sim2real Hardware Interface changes landed at `90f97e026cc650d377fa11781a57ef31d1d0a134`. The dispatcher checked the shared paths were clean and rebased the integration worktree onto that commit before W0.7.

## Barrier verification

| Step | Integration head | Dispatcher evidence | Outstanding |
| --- | --- | --- | --- |
| W0.0 | Bases above, sim2real advanced to `90f97e0` | Five clean integration worktrees. Shared Hardware Interface work committed in both repositories. | — |
| W0.1 | robot_msgs `d7353b3` | 10 new cases red on the base. 1,729 robot_msgs tests and 25 robot_skills tests plus 21 subtests passed after implementation. | Three Viser cases require a loopback server. They failed on the unchanged base with socket permission denied and were excluded from the device-free rerun. |
| W0.2 | robot_msgs `f188809` | Four new cases red on W0.1. 1,733 robot_msgs tests and 25 robot_skills tests plus 21 subtests passed after implementation. | Same three Viser cases excluded. |
| W0.3 | robot_msgs `62e20e0` | Both acceptance files red on W0.2. 1,764 robot_msgs tests and 25 robot_skills tests plus 21 subtests passed. New predicates covered by the existing message catalog and ROS rejection checks. | Same three Viser cases excluded. |
| W0.4 | robot_msgs `193e926` | Acceptance red on W0.3. 1,787 robot_msgs tests and 25 robot_skills tests plus 21 subtests passed. Fake-backend tests checked heat admission and shutoff. Relay tests counted emitted switches. | Same three Viser cases excluded. Bench experiments and thermal identification remain lane acceptance work. |
| W0.5 | robot_msgs `b871e3c` | Acceptance red on W0.4. 1,800 robot_msgs tests and 25 robot_skills tests plus 21 subtests passed. Separate 0.9.0 version commit. | Same three Viser cases excluded. |
| W0.7 | sim2real `3f4c67a` | Unchanged G1 base had 11 failures and one pass on the define tests. The candidate passed all 17 define and G1 configure tests. The fake board rejects ignored and partial defines inside the normal travel window. | H2's frozen assertion expects the pre-define frame in the post-write sample. Repository-wide collection on the G1 base hit eight errors for missing Playwright, data-ui fixture and robotdx modules. Physical define runs belong to Robot Activity. |
| W0.8 | sim2real `fdd1184` | Acceptance red on W0.7. Independently ran 25 twin, define and configure tests. Worst hidden frame error was 0.00280° on the five-bar and 0.00968° on UR5e. Full-arm push moved the limp joint 0.07737° relative to the control and had zero effect during hold. Claw contact width error was under 0.00005 mm and opening error was 0.00121°. Belt roll error was 0.00000°. | Package suite passed 1,008 tests. All seven remaining failures reproduced on unchanged G1 under the same runtime. Two service tests excluded, 62 skipped, one expected failure. Lane end-to-end skill gates are pending. |
| W0.9 | robot_models `4c2744e` | Acceptance red on base. Full robot_models suite passed 316 tests with two existing expected failures. All 23 result types preserve typed data across round trips. Separate 0.4.0 version commit. | Existing skills suite passed 24 cases and 21 subtests. The only failure was the frozen H2 frame assertion. |
| W0.10 | robot_skills `59b99b7`, robot_msgs `9f7e2e6` | Acceptance red before scaffolding. Nineteen focused tests passed. The full runs gave 1,800 robot_msgs passes and 43 robot_skills passes plus 21 subtests. Single-stop polarity is a declared reducer field so a measured angle never supplies the side. | The skills suite still fails the frozen H2 assertion. Same three Viser cases excluded. Camera fixture execution waits for W0.M. |
| W0.11 | robot_bt `e3bcd4d` | Acceptance red on base. Five focused cases and full robot_bt suite of 96 passed, six skipped. Leaf passed a pure plan to the driver, recorded the identifier's declared writes and restored saved typed outputs. | Actual mixed sequences await W0.M. The skills suite still fails the frozen H2 assertion. |
| W0.M | robot_msgs `591b166`, sim2real `9fd7030` | The mixed-runner and camera acceptance tests first failed on the preceding bases. Independently ran 22 robot_msgs and 17 sim2real focused checks. A UR5e capture at 2.29 s matched the arm clock and had 0 px projection error against the independent oracle. The broad device-free runs had 1,834 robot_msgs passes, 1,012 sim2real passes and 43 robot_skills passes plus 21 subtests. | Remaining failures reproduced on earlier bases. Sim2real had seven failures, 62 skips and one expected failure. Skills had the frozen H2 failure. Three robot_msgs Viser tests and two sim2real attach-service tests were excluded. The camera twin emits projected corners. |
| H4 contact fixture | sim2real `3cd7196` | Filled the H4 request for a simulator-only shift of the physical C1 upper stop. For a +0.5° shift, the physical gap at 195° increased from 1.7012 to 2.0129 mm. Independent angle compensation restored the gap within 1 nm. Initial encoder, physical angle and lower-stop gap matched across the two worlds. | Eighteen focused tests passed. The package suite had 1,013 passes and the same seven base failures. The simulator offset gives no measurement for the real C1 stop. |
| C8 contact fixture | sim2real `1e492cf` | Before the fix, direct geometry measured 7.9306918 mm of penetration and the solver reported no belt contact. The cloned world now reports the same depth in the real collision pair, and the nominal level world remains clear. Thirty-one focused tests passed. | Broad package and skills reruns in progress. The fix addresses simulated collisions for a belt whose height or tilt changes after scene compilation. |

All four configured GitHub origins failed DNS resolution from this session.

Unchanged baselines under the device-free runtime were 290 passed and two expected failures for robot_models, and 91 passed and six skipped for robot_bt.

The W0.8 runtime is the rack twin Python with the sim2real environment's site-packages added for collection and contact dependencies. The adapter tests used bam_ws checkout `f4810e4a`, the pilot donor from `c9014aeb5`, and robot_controllers `f32ab2bb`.

The broader W0.7 package run produced 995 passes, seven failures, five setup errors, 62 skips, two service cases excluded and one expected failure. The remaining failures included an existing absolute-path check, the archived READY fingerprint, source imports from the lagging rack checkout and a denied Python forkserver socket.

The independent H2 diagnostic at `fdd1184` found a 0.0091146642° bottom error. The requested define matched the prior sample minus the measured zero, and the final encoder matched the final physical sample minus the measured zero, both to ten decimal places in degrees. The same frozen case passed on sim2real `90f97e0` using the same W0.M robot_msgs. The H2 assertion fails after the simulator begins reporting the defined frame.

The W0.11 lane identified a repository gate for the later tree lanes. The existing production layout checker requires literal `ID`, `KIND` and `tick` definitions, while the plan calls for stock one-line `skill_leaf` wrappers. The node model also needs regeneration when new leaves are integrated.

## Capabilities

| ID | Capability | Form | Lane head | Verdict | Error against hidden truth | Verification outstanding |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | Hard-stop homing | skill, `Home` implementation | `5d6694b3ef71e76037aa58f9f448f68d1bbd09c0` | PASS | Worst frame 0.003045°, physical stop distance 0.016322°, held READY error 0.517796°. One-degree mutant produced 1.002360° frame error. | Eight pinned checks passed in a fresh checkout. Whole skills suite had 51 passes and the existing H2 failure, plus 21 subtests. Plan bytes matched across processes. On integration branch. Real arm, claw and other twin executions remain unverified. |
| P4 | Return to READY | skill, `Recover` implementation | `f95a3a55a7d78febcd253796095fb35b92e8596f` | PASS | Worst five-bar READY error 1.037166°. Exact ratchet held on all ten starts. Pendulum error 0.769687°. The lie left 20.000732° wrist error and was refused. | Thirteen pinned checks and the discovery regression passed. Combined H1/P4 full run had 64 passes and the existing H2 failure, plus 21 subtests. Plan bytes matched across processes. On integration branch. The ratchet was verified with stock reply timing and zero command delay. Nonzero delay and hardware remain unverified. |
| H3 | Five-bar fold escape | skill, `Recover` implementation | `5468ff296302ae62443e407c59e4de8fad3c416c` | PASS | On F08, powered handoff was on the working assembly. Final truth errors were −1.284° at J2 and −1.647° at C1, on the correct drive assembly. Deleting limp settle left the handoff folded and tripped the J2 guard at 3.01 s. | Seven pinned checks and the discovery regression passed in a fresh checkout. Plan bytes agreed across processes. Combined full skills run passed 71 cases and 21 subtests, with the existing H2 failure. On integration branch. Other folded starts, belt load and real hardware remain unverified. |
| H4 | Blind recovery | skill, `Recover` implementation | `fd5e6e267482e0b248f14a3cd93934e92e9f44c7` | FAIL | One of eight hidden starts recovered, with worst define error 0.00413° and home error 1.92486°. The independent +0.0200° C1 perturbation passed. A false contact caused 46.31455° J2 and 66.91040° C1 define errors. Five starts tripped from 92 to 818°/s. | Five pinned cases passed and seven failed in the dispatcher rerun. Plan was deterministic. Contact warrants a named independent witness or a checked two-stop span before a blind define. C1 contact is unmeasured on the real arm. Candidate held on `lane/H4`. |
| H7 | Manual stall zero | identify-first skill | `978e72a566b0d23a2290f02d5bbe4705c5b18adc` | FAIL | Six frozen tests passed. Largest corrected stop error was 0.001550°. Without a hand, gravity moved the claw 62.29175° onto its upper stop, and J2 moved 23.97114° away from its upper stop. Both sequences finished. | The wrist independently aborted by name at 240 s with no push. Removing Drift left it 78.15° from the stop. The J2 identifier refused the off-stop sample, and the claw returned a valid offset with no hand. Explicit operator evidence is needed to distinguish deliberate touch from gravity. A stop-contact witness can reject off-stop plateaus. Held on `lane/H7`. |
| C5 | Cogging / J2 detent fit | identify-first skill | `a4f084cbe6167727ef468a8ddfa0cf99dfadf37c` | PASS | Worst hidden 50-per-revolution phase error 0.3923% of one period (0.02825°), amplitude error 2.7087%. One-way sweeps exceeded both gates and were refused. | Five pinned cases passed and both subprocess plans agreed. Full skills run passed 84 cases and 21 subtests, with the existing H2 failure. On integration branch. Fixed detent torque was verified on the pendulum. Load-sensitive BAM J2, UR5e and feed-forward deployment remain unverified. |
| T2 | Tracking check | skill | `6e401eefdd051c090b695458417caaa310b92f2c` | PASS | Worst sensor-to-physical RMS disagreement 4.685%. Halving gain raised physical RMS from 0.282791° to 0.460748° on five-bar and 0.262734° to 0.377089° on UR5e. Both degraded runs were refused. | Four pinned cases passed and plan bytes matched across processes. Full skills run passed 88 cases and 21 subtests, with the existing H2 failure. On integration branch. The UR5e fixture used the stock tape at 1.4 s per leg. Arbitrary lead-in motion, clock alignment and physical hardware remain open. |
| C7 | Backlash identification | skill | `0721d963484f2009ca07dea95eb64c6309a19467` | PASS | 0.190000° measured as 0.190397° (0.209%). 0.360000° measured as 0.360402° (0.112%). The one-way mutation estimated zero. | Four pinned cases passed and plan bytes matched across processes. Full skills run passed 92 cases and 21 subtests, with the existing H2 failure. On integration branch. Twin rotor and effort evidence covered the rack near its gravity bottom. Loaded outputs and physical hardware unverified. |
| C10 | Command / bus delay | identify-first skill | `a7d6a10` | Pending | — | Pinned acceptance. Two expected missing-module failures independently reproduced. Implementation awaits the complete Wave 1 set. |
| T4 | Claw soak | skill | `5000352` | Pending | — | Pinned acceptance. Five expected missing-module failures independently reproduced. The twin covers stale replies while writes continue. Real transport exceptions need partial-run or exchange evidence. |
| P6 | Self-weigh | identify-first skill | `45b8e79` | Pending | — | Pinned acceptance. Three expected missing-module failures independently reproduced. The fixture supplies nominal attachment geometry and two named endpoints. |
| P8 | Fast legs retime | plan transform | `2af3c7f` | Pending | — | Pinned acceptance. Four expected missing-module failures and the independent speed, acceleration and jerk mutation passed before implementation. |
| C4 | Gravity / mass identification | skill, plus one BT outer loop | skills `cb0203a`, BT `73268cb` | Pending | — | Both acceptance files pinned. Five expected missing-module failures in the physics file. The fixture supplies hidden physical masses and a nominal gravity regressor. Production copy wiring remains open. |
| C6 | Servo dynamics and friction ID | skill | `d3d35c2` | Pending | — | Pinned acceptance. Two expected missing-module failures independently reproduced. The Coulomb rack fixture uses a supported zero-gain torque tape. Native open-loop excitation on the stock rack still needs adapter work. |
| C8 | Belt plane probe | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| C9 | Thermal ID and burst budget | skill | `4cc4a13` | Pending | — | Pinned acceptance. Four expected missing-module failures independently reproduced. Synthetic two-node winding response, active cutoff and mutation. Physical thermal budget remains unverified. |
| C11 | Breakaway torque | skill | `d8f5265` | Pending | — | Pinned acceptance. Three expected missing-module failures independently reproduced. The test keeps native signed effort ramps. The rack's open-loop wire mismatch remains an implementation gate. |
| C12 | Physical joint-limit probe | skill, plus one BT outer loop | skills `c909eab`, BT `fc98121` | Pending | — | Both acceptance files pinned. Two expected missing-module failures in the physics file. The fixture records applied motor effort from the simulator independently of commanded effort. |
| T1 | PID auto-tune / gain ladder | skill, plus one BT outer loop | BT `8db5584` | Pending | — | Supplementary BT acceptance pinned. Primary physics test pending. |
| P1 | Grasp and lift | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| P2 | Place / release | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| P7 | Lift slip / carry drop watch | Condition | — | Pending | — | Wave 0 dependencies and acceptance |
| D1 | Contact / collision detection | Condition | `623a5ed31d461e93d87476164e94fa7d51fa0b68` | PASS | Two true UR5e impacts detected in 24.50 and 23.50 ms. Zero alarms in ten free moves, with 0.04352° worst endpoint error. Mutation ran 534.50 ms after impact. | All five pinned checks passed. Plans matched across processes. Full skills run passed 79 cases and 21 subtests, with the existing H2 failure. On integration branch. The stock diagnostic bridge was used in tests. Production stateful detector belongs in robot_controllers. BAM FB measured latency and real hardware remain unverified. |
| D2 | JTC fault detection | Condition | — | Pending | — | Wave 0 dependencies and acceptance |
| D3 | ArmSafety abort classes | Condition and controller policy | — | Pending | — | Wave 0 dependencies and acceptance |
| H2 | Pendulum bottom home (done) | skill, already pure | `73173ac` | FAIL | 0.0091° bottom error. Post-define assertion differs by 3.7091°. | The frozen test expects a reading in the old frame after W0.7 shifts it. Test SHA-256 `64b4fb187a3e15c0a7b61bace49acd9da7704a0208bf7c7a77088903c3ee45bd`. Failure independently reproduced through W0.M. Real CAN 11 remains unverified. |
| H8 | Frame check / frame carry / zero writer | non-skill (homed-state bookkeeping) | — | Pending | — | Wave 0 dependencies and acceptance |
| P10 | Belt look / sighting | non-skill (a skill input) | — | Pending | — | Wave 0 dependencies and acceptance |
| O2 | Grasp pose synthesis | non-skill (a skill input) | — | Pending | — | Wave 0 dependencies and acceptance |
| C2 | Hand-eye / overhead camera pose | skill, plus one BT outer loop | skills `6d6c6f221f8858d5f8181307041660d4e3eff1a9`, BT `3eacb3c110dd87f566ba1a03fda81b3ce0ce42d9` | PASS | Two hidden cameras recovered within 0.3074 mm and 0.02364°. Independent held-out error peaked at 0.1827 px. The full tree promoted a pose at 19.82 s with 0.251920 mm and 0.019587° error. A corrupted capture was refused at 4.078485 px. | Six pinned cases passed. Direct static check passed and plan bytes matched across processes. Combined skills run passed 74 cases and 21 subtests, with the existing H2 failure. BT full suite passed 99 cases with six skips after catalog sync at `7f248c1`. On both integration branches. Real camera intrinsics, mount, time alignment and encoder FK remain open. |
| C1 | Kinematic calibration | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| C3 | ArUco as-built check | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| P3 | Hover probe and gates | skill, with a plan transform for the J2 aim | — | Pending | — | Wave 0 dependencies and acceptance |
| H5 | Power-up turn resolution | identify-first skill | — | Pending | — | Wave 0 dependencies and acceptance |
| H6 | J1 sign check | identify-first skill | — | Pending | — | Wave 0 dependencies and acceptance |
| O1 | Camera exposure / intrinsics wizards | non-skill (camera device's settings through `Configure`) | — | Pending | — | Wave 0 dependencies and acceptance |
| P5 | Claw prepare / claw stop find | skill, a `HomeHardstops` implementation | — | Pending | — | Wave 0 dependencies and acceptance |
| T5 | Sleep limp / wake | skill | — | Pending | — | Wave 0 dependencies and acceptance |
| R1 | Recover to READY (state-chosen) | robot_bt subtree | — | Pending | — | Full twin execution waits for H4's blind recovery gate. |
| T3 | Speed ladder / warm-up | robot_bt subtree over a pure skill | BT `056f880` | Pending | — | Supplementary BT acceptance pinned. Primary physics test pending. Full execution depends on T2 and D2. |
| P9 | Multi-pick session | robot_bt subtree | — | Pending | — | Full dependency gate includes R1. |

## Open contract requests

- H4 needs an independent witness for the named hard stop, or a checked two-stop span, before the runner writes an unreferenced frame. A folded obstruction can satisfy a stall. The independent C1 geometry perturbation was implemented for the simulator.
- H7 needs operator evidence to distinguish a deliberate touch from gravity seating a joint. A named physical stop signal can reject off-stop plateaus, including the J2 case.
- D1 needs a production stateful detector in robot_controllers behind the controller’s existing detector interface. The lane’s timing evidence used a stock monitor bridge in a test.
- The rack adapter interprets native open-loop excitation as STOP. The dispatcher recorded a 0.517132 N·m `excite` command with a NaN position and less than 0.000004 N·m measured throughout the run. C10 found the same wire mismatch with a raw effort pulse and used the stock finite-position, zero-gain path in its fixture.
- C9 needs measured d-axis current or a validated applied-current record, plus temperature sensor provenance, before fitting a real winding model. Its simulator applies the recorded current command exactly.
- C12 needs applied-effort or current telemetry to identify a physical saturation envelope. Its author found the stock rack reported 4.0 N·m requested in two worlds that actually applied 1.87 and 2.88 N·m.
- T4 needs partial-run transport evidence to score failed writes or reads that raise. Its acceptance fixture measures missing replies while simulated actuation continues.
- Later behavior-tree lanes need a supported layout for the plan’s one-line stock skill wrappers. C2 passed the existing layout check and the complete catalog gate.
