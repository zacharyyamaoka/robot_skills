import json, re, time, calendar, collections, os, statistics
SP = "/home/bam/.cache/robot_skills_uptime"; __import__("os").makedirs(SP, exist_ok=True)
LOG=os.path.expanduser("~/.local/share/bam_rig_plans/pick_fast/coordinator/lift_drop_loop.log")
NOW=float(os.environ.get("NOW") or time.time())
W7=(NOW-7*86400, NOW); W24=(NOW-86400, NOW)
def ep(s): return calendar.timegm(time.strptime(s[:19],"%Y-%m-%dT%H:%M:%S"))
def iso(t): return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(t))
runs=json.load(open(SP+"/runs.json"))

def kind_of(text, stopped_by=None):
    t=text or ""
    if "bus exchange failed" in t or "hold exchange failed" in t: return "bus_exchange_timeout"
    if re.search(r"CAN \[\d+(, \d+)*\] did not reply", t): return "board_missing_reply"
    if re.search(r"CAN \d+ mode 11 fault", t): return "board_watchdog_mode11"
    if "error stepped" in t or "off its commanded position" in t: return "wrist_tracking_trip"
    if "newest power-on check" in t: return "power_on_check_refused"
    if "hand-off from arm-hold: off READY" in t: return "handoff_off_ready"
    if "did not answer there" in t or ("silent" in t and "CAN" in t and "REFUSED" in t): return "boards_silent_at_start"
    if "board_rad" in t: return "startup_crash_attributeerror"
    if "board temperature" in t: return "board_overtemp"
    if "no admitted route" in t: return "start_route_refused"
    if "host loop aborted" in t: return "collision_guard_stop"
    if "outside the envelope" in t: return "fivebar_envelope_stop"
    if "CLAW_SEEK_MISMATCH" in t: return "claw_seek_mismatch"
    if t=="complete":
        sb=stopped_by or ""
        if "stop-file" in sb: return "planned_pause_or_stop"
        if "no cycle starts past" in sb: return "session_timeout_nothing_admissible"
        return "planned_session_end"
    return "other:"+t[:60]

events=[]   # (t, kind, text, source, extra)
attempts=[] # (t0,t1,run)
up=[]
for r in runs:
    cyc=[c for c in r["cycles"]]
    att=sorted([c for c in cyc if c["att"]], key=lambda c:c["t0"])
    trips=[]
    end_text=r["result"]
    end_kind=kind_of(end_text, r.get("stopped_by"))
    end_t=r.get("sess_end") or r["end"]
    end_t=max(end_t, r["end"]) if r.get("sess_end") is None else r["end"]
    if att: end_t_attr=att[-1]["t1"]
    else: end_t_attr=r["end"]
    try:
        for l in open(r["dir"]+"attempts.jsonl"):
            try: e=json.loads(l)
            except ValueError: continue
            if e.get("event")=="trip_recovery":
                trips.append(e)
    except OSError: pass
    session_end_trip=None
    for e in trips:
        if e.get("recovered") and not e.get("ends_session"):
            events.append((e["wall_start"], kind_of(e["trip"]), e["trip"], r["dir"]+"attempts.jsonl", {"in_session":True,"run":r["run"]}))
        else:
            session_end_trip=e
    if session_end_trip is not None:
        end_t_attr=session_end_trip["wall_start"]
        if session_end_trip.get("ends_session") and session_end_trip.get("recovered"):
            # recovered in place but N exceeded: the session ended through its normal end
            events.append((end_t_attr, kind_of(session_end_trip["trip"]), session_end_trip["trip"], r["dir"]+"attempts.jsonl", {"in_session":False,"run":r["run"],"note":"trip N+1 of --session-trip-recover: session ended"}))
            end_t_attr=None
    if end_t_attr is not None:
        events.append((end_t_attr, end_kind, end_text if end_text!="complete" else "complete; stopped_by: "+str(r.get("stopped_by")), r["dir"]+"summary.json", {"in_session":False,"run":r["run"],"run_end":r["end"]}))
    for a in att: attempts.append((a["t0"],a["t1"],r["run"]))
    # up intervals: consecutive attempts in the same run, cut at an in-session trip
    tts=sorted(e["wall_start"] for e in trips)
    for a,b in zip(att, att[1:]):
        cut=[x for x in tts if a["t1"]<=x<=b["t0"]]
        up.append((a["t0"], cut[0] if cut else b["t0"]))
    if att:
        up.append((att[-1]["t0"], att[-1]["t1"]))

# launcher log
pauses=[]; open_pause=None
lines=[]
for line in open(LOG):
    m=re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (.*)", line)
    if not m: continue
    t=ep(m.group(1)); s=m.group(2); lines.append((t,s))
FAULT_PAUSE=re.compile(r"braked|inspect|return-home|keep-out|deadlock|refused in a row|route_clearance", re.I)
def pause_class(reason):
    r=reason
    if FAULT_PAUSE.search(r): return None
    if re.search(r"ARM WORK STOPPED|arm being lowered|robot_moved", r): return "Zach's hardware work (arm moved on the rack; re-commission)"
    if re.search(r"hand-teach", r): return "hand-teach (Zach at the arm)"
    if re.search(r"HOLD \(Zach", r): return "Zach's hold (curtain added, D435 unplugged)"
    if re.search(r"rack_yield|rack slot", r): return "rack slot yield (shared 24 V supply; retired 12-03)"
    if re.search(r"hand-eye|AIR stop|air session|e5 V1|background", r): return "calibration / experiments on the arm"
    if re.search(r"item-starved|systematic miss|NOT SETTLED|diagnose", r): return "coordinator diagnosis hold (item-starved / systematic miss)"
    if re.search(r"pin|swap|reload|review|verifier|moving bam_rig_plans", r, re.I): return "pin switch / launcher reload / film review"
    if re.search(r"end (the|this).*session|end session", r): return "coordinator ends a session to switch chooser"
    return "other coordinator hold"
for idx,(t,s) in enumerate(lines):
    if (s.startswith("PAUSE (") or s.startswith("STOP file (") or s.startswith("ARM WORK STOPPED")):
        if open_pause is None: open_pause=(t, s)
    elif s.startswith("PAUSE removed") or s.startswith("STOP lifted") or re.match(r"session \d+: ", s) or (
            s.startswith("loop START") and not (idx+1<len(lines) and lines[idx+1][1].startswith("PAUSE ("))):
        # WHY session start / loop START also close it: a session never starts under PAUSE, and the loop re-logs a standing PAUSE at START
        if open_pause:
            pauses.append((open_pause[0], t, open_pause[1])); open_pause=None
if open_pause: pauses.append((open_pause[0], NOW, open_pause[1]))
# WHY (2026-12-07): the workstation loop's last PAUSE (the cutover hold) is never removed, because the arm moved to the mini PC; from the
# cutover on, downtime belongs to the box's own session endings, not to that stale hold, so clip every workstation pause there.
CUTOVER=ep("2026-12-04T21:22:17Z")
planned=[(a,min(b,CUTOVER),pause_class(s),s) for a,b,s in pauses if pause_class(s) and a<CUTOVER]

for t,s in lines:
    if re.match(r"session \d+ rc", s):
        if "REFUSED: the look: NONE" in s: events.append((t,"no_graspable_target",s[:200],LOG,{}))
        elif re.search(r"YIELD stands|GB available|supply stayed busy", s): events.append((t,"host_guard_refused_start",s[:200],LOG,{}))
        elif "run none" in s or ("refused" in s and "run pick_loop" not in s and "pick_loop_" not in s): events.append((t,"session_no_powered_run",s[:200],LOG,{}))
        elif "rc 143" in s: events.append((t,"session_killed_by_coordinator",s[:200],LOG,{}))
    elif s.startswith("the arm is someone else's"):
        events.append((t,"arm_busy_other_job",s[:120],LOG,{}))
    elif s.startswith("RECOVERED after the 05:44Z host reboot"):
        events.append((ep("2026-12-03T05:44:00Z"),"host_reboot",s[:200],LOG,{}))
# arm not running before first run in the window
events.append((ep("2026-11-25T20:43:39Z")+60,"loop_not_running","no pick session from 11-25 20:43Z (run 203734) to 12-01 21:32Z (run 213139); arm-hold refused 'no board answer' 11-26 04:24Z-10:36Z (journalctl --user -u arm-hold); power cycle + full re-home 11-28 12:37-12:49Z; 12-01 19:40Z hand-over: 'no pick_loop.sh pid'", "journalctl --user -u arm-hold", {}))
events.sort(key=lambda e:e[0])

# merge up intervals
up.sort(); merged=[]
for a,b in up:
    if b<=a: continue
    if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
    else: merged.append([a,b])
def overlap(a,b,lo,hi): return max(0.0, min(b,hi)-max(a,lo))
def uptime(W):
    u=sum(overlap(a,b,*W) for a,b in merged); return u, (W[1]-W[0])
# downtime segments
def down_segments(W):
    lo,hi=W; segs=[]; cur=lo
    for a,b in merged:
        if b<=lo or a>=hi: continue
        if a>cur: segs.append((cur,min(a,hi)))
        cur=max(cur,b)
    if cur<hi: segs.append((cur,hi))
    return segs
ev_t=[e[0] for e in events]
import bisect
def attribute(W):
    tot=collections.defaultdict(float); sub=collections.defaultdict(float)
    per_event=collections.defaultdict(float)
    for a,b in down_segments(W):
        # split at planned pauses and at events
        cuts={a,b}
        for e in events:
            if a<e[0]<b: cuts.add(e[0])
        for pa,pb,_,_ in planned:
            if a<pa<b: cuts.add(pa)
            if a<pb<b: cuts.add(pb)
        cuts=sorted(cuts)
        for x,y in zip(cuts,cuts[1:]):
            mid=(x+y)/2
            p=[pl for pl in planned if pl[0]<=mid<pl[1]]
            if p:
                tot["planned_hold"]+=y-x; sub[p[0][2]]+=y-x; continue
            i=bisect.bisect_right(ev_t, mid)-1
            k=events[i][1] if i>=0 else "unknown_before_first_event"
            tot[k]+=y-x
            if i>=0: per_event[i]+=y-x
    return tot, sub, per_event
def counts(W):
    c=collections.Counter(); ins=collections.Counter()
    for e in events:
        if W[0]<=e[0]<=W[1]:
            c[e[1]]+=1
            if e[4].get("in_session"): ins[e[1]]+=1
    return c, ins
out={}
for name,W in (("24h",W24),("7d",W7)):
    u,span=uptime(W); tot,sub,per=attribute(W); c,ins=counts(W)
    out[name]={"W":[iso(W[0]),iso(W[1])],"up_s":u,"span_s":span,"uptime_pct":100*u/span,"down_by_kind":dict(tot),"planned_sub":dict(sub),"counts":dict(c),"in_session_recovered":dict(ins),
               "attempts":sum(1 for a in attempts if W[0]<=a[0]<=W[1]),
               "per_event_down":{i:v for i,v in per.items()}}
# since the loop was deployed
W_dep=(ep("2026-12-01T21:32:00Z"),NOW); u,span=uptime(W_dep); tot,sub,per=attribute(W_dep)
out["since_first_session"]={"W":[iso(W_dep[0]),iso(NOW)],"up_s":u,"span_s":span,"uptime_pct":100*u/span,"down_by_kind":dict(tot),"planned_sub":dict(sub)}
# recovery mode per session-ending event: manual markers in the launcher log between the event and the next attempt
att_t=sorted(a[0] for a in attempts)
MAN=re.compile(r"DELIBERATE|INSPECTED|recovered via one-off|recovered by the deliberate|RECOVERED after|manual stock return-home|manual return-home")
AUTO=re.compile(r"READY after return-home")
rec=collections.defaultdict(lambda: collections.Counter()); durs=collections.defaultdict(list)
for i,e in enumerate(events):
    if not (W7[0]<=e[0]<=W7[1]): continue
    j=bisect.bisect_right(att_t, e[0]); nxt=att_t[j] if j<len(att_t) else NOW
    if e[4].get("in_session"): rec[e[1]]["in-session trip_recover (auto)"]+=1; durs[e[1]].append(nxt-e[0]); continue
    txt=[s for t,s in lines if e[0]<=t<=nxt]
    nxt_ev=events[i+1][0] if i+1<len(events) else NOW
    txt_own=[s for t,s in lines if e[0]<=t<=min(nxt,nxt_ev+1)]
    if any(MAN.search(s) for s in txt_own): rec[e[1]]["manual (coordinator one-off / inspection)"]+=1
    elif any(AUTO.search(s) for s in txt_own): rec[e[1]]["launcher stock return-home (auto)"]+=1
    elif j>=len(att_t): rec[e[1]]["not recovered yet"]+=1
    else: rec[e[1]]["no recovery step logged (next session/attempt)"]+=1
# mini PC sessions (arm there since 2026-12-04T21:22Z): per window, sessions ended in it, how many made 0 attempts, wall time in them
# WHY (uptime loop 2026-12-07): the box ends ~10 sessions per 20 min with 0 attempts because its belt is off; each still pays a full start.
def minipc_sessions(W):
    ended=[r for r in runs if r.get("src")=="minipc" and r["result"]!="NO_SUMMARY" and W[0]<=r["end"]<=W[1]]
    zero=[r for r in ended if not any(c["att"] for c in r["cycles"])]
    wall=lambda rs: sum(max(0.0,r["end"]-(r["start"] or r["end"])) for r in rs)
    return {"sessions":len(ended),"zero_attempt":len(zero),"zero_share_pct":(100*len(zero)/len(ended)) if ended else None,
            "wall_s_all":wall(ended),"wall_s_zero_attempt":wall(zero),
            "attempts":sum(1 for a in attempts if W[0]<=a[0]<=W[1] and a[2] in {r["run"] for r in runs if r.get("src")=="minipc"}),
            "sessions_per_20min": (len(ended)/((W[1]-W[0])/1200)) if ended else None}
out["minipc"]={"24h":minipc_sessions(W24),"7d":minipc_sessions(W7),"runs_total":sum(1 for r in runs if r.get("src")=="minipc"),
               "last_end":iso(max([r["end"] for r in runs if r.get("src")=="minipc"] or [0])),"pull_status":"/archive/datasets/bam_rig/minipc/pull_status.json"}
out["recovery"]={k:dict(v) for k,v in rec.items()}
out["events_7d"]=[{"utc":iso(e[0]),"kind":e[1],"text":e[2][:220],"source":e[3],**{k:v for k,v in e[4].items() if k!="run_end"}} for e in events if W7[0]<=e[0]<=W7[1]]
out["planned_pauses"]=[{"from":iso(a),"to":iso(b),"class":c,"reason":s[:160]} for a,b,c,s in planned if b>W7[0]]
out["now"]=iso(NOW)
json.dump(out,open(SP+"/census_out.json","w"),indent=1)
for name in ("24h","7d","since_first_session"):
    o=out[name]; print(name, o["W"], "uptime %.2f%%"%o["uptime_pct"], "up %.0f s"%o["up_s"], "attempts", o.get("attempts"))
    for k,v in sorted(o["down_by_kind"].items(), key=lambda kv:-kv[1]): print("   %-40s %9.0f s  n=%s ins=%s"%(k,v,o.get("counts",{}).get(k),o.get("in_session_recovered",{}).get(k)))
    for k,v in sorted(o["planned_sub"].items(), key=lambda kv:-kv[1]): print("      planned: %-60s %8.0f s"%(k,v))
print(json.dumps(out["recovery"],indent=0))
