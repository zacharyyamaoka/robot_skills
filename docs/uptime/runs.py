import glob, json, os, re, time, sys, calendar
sys.path.insert(0, os.path.expanduser("~/.local/share/bam_rig_plans/pick_fast/coordinator"))
from attempt_rate import classify
NOW=time.time(); since=NOW-7*86400-86400  # a day of margin
def ep(s): return calendar.timegm(time.strptime(s[:19],"%Y-%m-%dT%H:%M:%S"))
seen={}
# WHY (uptime loop 2026-12-07): since 2026-12-04T21:22Z the arm runs on the mini PC; its runs are pulled (mtimes kept) into MINIPC_RUNS.
MINIPC_RUNS="/archive/datasets/bam_rig/minipc/runs"
def name_epoch(n):
    """Start time encoded in a run folder name: new form ..._YYYYMMDDTHHMMSSZ (mini PC), old form ..._HHMMSS (no date)."""
    m=re.search(r"_(\d{8})T(\d{6})Z$",n)
    return calendar.timegm(time.strptime(m.group(1)+m.group(2),"%Y%m%d%H%M%S")) if m else None
for root in ("/home/bam/bam_rig_runs","/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real",MINIPC_RUNS):
    for d in glob.glob(root+"/pick_loop_*_real_*/"):
        try: mt=os.path.getmtime(d)
        except OSError: continue
        if mt<since: continue
        n=os.path.basename(d.rstrip('/'))
        # names repeat daily; key by name+day of mtime
        # a dated name is unique by itself: key by name only so a run seen in two roots counts once (the later mtime wins)
        k=(n, None) if name_epoch(n) else (n, time.strftime("%Y%m%d",time.gmtime(mt)))
        if k not in seen or mt>seen[k][0]: seen[k]=(mt,d)
runs=[]
for (n,_),(mt,d) in seen.items():
    r={"run":n,"dir":d,"src":"minipc" if d.startswith(MINIPC_RUNS) else "workstation"}
    try: pl=json.load(open(d+"pick_loop.json")); r["start"]=ep(pl["utc"]); r["argv"]=" ".join(pl.get("argv",[]))[:0]
    except Exception as e: r["start"]=None
    try: s=json.load(open(d+"summary.json")); r["result"]=s.get("result"); r["end"]=os.path.getmtime(d+"summary.json"); r["stopped_in"]=(s.get("failures") or {}).get("stopped_in")
    except Exception: r["result"]="NO_SUMMARY"; r["end"]=mt
    try:
        ss=json.load(open(d+"session.json")); r["stopped_by"]=ss.get("stopped_by"); r["trip_recoveries"]=(ss.get("trip_recoveries") or {}).get("entries")
        r["sess_end"]=ep(ss["written_utc"])
    except Exception: r["stopped_by"]="NO_SESSION"; r["trip_recoveries"]=None
    cyc=[]
    try:
        for l in open(d+"attempts.jsonl"):
            try: rec=json.loads(l)
            except ValueError: continue
            if "cycle" not in rec or not rec.get("wall_end"): continue
            a,u=classify(rec)
            cyc.append({"c":rec["cycle"],"t0":rec.get("wall_start"),"t1":rec["wall_end"],"att":a,"unk":u,"out":rec.get("outcome"),"stage":rec.get("stage_failed"),"why":(rec.get("why") or "")[:200]})
    except OSError: pass
    r["cycles"]=cyc
    if r["start"] is None and cyc: r["start"]=cyc[0]["t0"]
    if r["start"] is None: r["start"]=name_epoch(n)
    runs.append(r)
runs.sort(key=lambda r:r["start"] or r["end"])
os.makedirs("/home/bam/.cache/robot_skills_uptime",exist_ok=True); json.dump(runs,open("/home/bam/.cache/robot_skills_uptime/runs.json","w"),indent=0,default=str)
for r in runs:
    na=sum(c["att"] for c in r["cycles"])
    print(r["src"][:4], time.strftime("%m-%d %H:%M:%S",time.gmtime(r["start"] or 0)), time.strftime("%H:%M:%S",time.gmtime(r["end"])), r["run"][-6:], len(r["cycles"]), na, str(r["stopped_by"])[:60], "|", (r["result"] or "")[:110])
