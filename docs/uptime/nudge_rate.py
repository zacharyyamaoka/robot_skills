"""fdcanusb nudges per hour from arm-hold's journal: the before/after number for the 2026-12-04 adapter firmware flash.

WHY (uptime loop 2026-12-04): Zach flashed both fdcanusbs to fix the adapter's silent stalls (class B in
watchdog_gap_rootcause_1204.md); the old rate was 80-550 nudges/h. Run it with a --since before and after the flash.

    python3 /home/bam/robot_skills/docs/uptime/nudge_rate.py --since '2026-12-03 12:00' --until '2026-12-04 11:45'
"""
from __future__ import annotations

import argparse
import collections
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", required=True)
    parser.add_argument("--until", default="now")
    args = parser.parse_args()
    out = subprocess.run(["journalctl", "--user", "-u", "arm-hold", "--since", args.since, "--until", args.until,
                          "-o", "short-iso", "--no-pager"], capture_output=True, text=True).stdout
    hours: collections.Counter[str] = collections.Counter()
    for line in out.splitlines():
        if "fdcanusb nudge" in line:
            hours[line[:13]] += 1  # YYYY-MM-DDTHH
    for hour, count in sorted(hours.items()):
        print(f"{hour}  {count:5d}")
    total = sum(hours.values())
    print(f"hours with nudges {len(hours)}, total {total}, mean {total / max(len(hours), 1):.0f}/h")


if __name__ == "__main__":
    main()
