import json
from pathlib import Path
from collections import Counter
from datetime import datetime

day = datetime.now().strftime("%Y%m%d")
plates = Path(f"/opt/yolo/logs/plates-{day}.jsonl")
vehs = Path(f"/opt/yolo/logs/vehicles-{day}.jsonl")
marks = Path("/opt/yolo/operator_marks.json")
print("day", day)

# plate band from marks
m = json.loads(marks.read_text())
ys = [p["meters"] for p in m["points"]]
ymin, ymax = ys[0], ys[-1]
span = ymax - ymin
speed_band = (ymin + 0.10 * span, ymin + 0.90 * span)
plate_band = (ymin + 0.25 * span, ymin + 0.75 * span)
print(f"marks meters {ys}")
print(f"speed_band {speed_band[0]:.1f}-{speed_band[1]:.1f}")
print(f"plate_band {plate_band[0]:.1f}-{plate_band[1]:.1f}")
print(f"max_lateral from calib if any")

if plates.exists():
    rows = [json.loads(l) for l in plates.read_text().splitlines() if l.strip()]
    with_m = sum(1 for r in rows if r.get("mph") is not None)
    print(f"\nplates today: {len(rows)} with_mph={with_m} without={len(rows)-with_m}")
    print("last 15 plates:")
    for r in rows[-15:]:
        print(
            f"  {r.get('time')} #{r.get('track_id')} {r.get('cls')} "
            f"plate={r.get('plate')} mph={r.get('mph')} y_m={r.get('y_m')}"
        )
else:
    print("no plates")

if vehs.exists():
    rows = [json.loads(l) for l in vehs.read_text().splitlines() if l.strip()]
    print(f"\nvehicles today: {len(rows)}")
    reasons = Counter()
    yes = no = 0
    detail_no = []
    for r in rows:
        best = r.get("speed_mph_best")
        samples = r.get("samples") or []
        mph_samples = [s[3] for s in samples if len(s) > 3 and s[3] is not None]
        yvals = [s[2] for s in samples if len(s) > 2 and s[2] is not None]
        n = len(samples)
        n_mph = len(mph_samples)
        lat_out = 0
        in_speed = 0
        if yvals:
            in_speed = sum(1 for y in yvals if speed_band[0] <= y <= speed_band[1])
        if best is None:
            no += 1
            if n < 3:
                tag = "few_in_zone_samples(<3)"
            elif n_mph == 0:
                yspan = (max(yvals) - min(yvals)) if yvals else 0
                if in_speed < 6:
                    tag = f"not_enough_in_speed_band({in_speed}/{n})"
                elif yspan < 0.4:
                    tag = f"too_little_move({yspan:.2f}m)"
                else:
                    tag = f"samples_but_never_mph n={n} yspan={yspan:.1f} in_band={in_speed}"
            else:
                tag = "had_mph_but_no_best"
            reasons[tag] += 1
            if len(detail_no) < 12:
                detail_no.append(
                    f"#{r.get('track_id')} {r.get('cls')} n={n} n_mph={n_mph} "
                    f"y={min(yvals) if yvals else None}-{max(yvals) if yvals else None} "
                    f"in_band={in_speed} -> {tag}"
                )
        else:
            yes += 1
    print(f"all vehicles: with_best={yes} without={no}")
    print("no-speed reasons:")
    for k, v in reasons.most_common():
        print(f"  {v:3d}  {k}")
    print("\nexample no-speed:")
    for d in detail_no:
        print(" ", d)
    print("\nlast 12 vehicles:")
    for r in rows[-12:]:
        samples = r.get("samples") or []
        mphs = [s[3] for s in samples if len(s) > 3 and s[3] is not None]
        yvals = [s[2] for s in samples if len(s) > 2]
        print(
            f"  {r.get('time')} #{r.get('track_id')} {r.get('cls')} "
            f"best={r.get('speed_mph_best')} n={len(samples)} n_mph={len(mphs)} "
            f"y={min(yvals) if yvals else None}-{max(yvals) if yvals else None}"
        )
else:
    print("no vehicles")
