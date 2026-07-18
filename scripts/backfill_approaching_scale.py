"""One-off: apply approaching_scale to pre-fix vehicle log records.

Only adjusts approaching vehicles logged before the live fix was deployed,
so post-fix records are not double-corrected.
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCALE = 0.82
# Live approaching_scale deployed ~09:36 UK on 2026-07-17
CUTOFF = datetime(2026, 7, 17, 9, 36, 0, tzinfo=ZoneInfo("Europe/London"))
MARK = "approaching_scale_backfill_v1"


def adjust_speed(v):
    if v is None:
        return None
    return round(float(v) * SCALE, 1)


def process_record(rec: dict) -> bool:
    if rec.get(MARK):
        return False
    if rec.get("direction") != "approaching":
        return False

    ts = datetime.fromisoformat(rec["time"])
    if ts >= CUTOFF:
        return False

    changed = False
    for key in ("speed_mph_best", "speed_mph_median", "speed_mph_min", "speed_mph_max"):
        if rec.get(key) is not None:
            new = adjust_speed(rec[key])
            if new != rec[key]:
                rec[key] = new
                changed = True

    samples = rec.get("samples")
    if samples:
        for i, s in enumerate(samples):
            if len(s) > 3 and s[3] is not None:
                new = adjust_speed(s[3])
                if new != s[3]:
                    samples[i] = list(s)
                    samples[i][3] = new
                    changed = True

    if changed:
        rec[MARK] = True
    return changed


def main():
    log_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/yolo/logs")
    date_raw = sys.argv[2] if len(sys.argv) > 2 else datetime.now().strftime("%Y%m%d")
    path = log_dir / f"vehicles-{date_raw}.jsonl"
    if not path.exists():
        print("no file:", path)
        return 1

    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    print("backup:", backup)

    rows = []
    n_changed = 0
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if process_record(rec):
                n_changed += 1
            rows.append(rec)

    with path.open("w") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")

    print(f"adjusted {n_changed} approaching records in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
