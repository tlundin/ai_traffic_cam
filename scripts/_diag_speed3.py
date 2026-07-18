import json
from pathlib import Path
from datetime import datetime

day = datetime.now().strftime("%Y%m%d")
plates = [json.loads(l) for l in Path(f"/opt/yolo/logs/plates-{day}.jsonl").read_text().splitlines() if l.strip()]
vehs = [json.loads(l) for l in Path(f"/opt/yolo/logs/vehicles-{day}.jsonl").read_text().splitlines() if l.strip()]
veh_last = {}
for v in vehs:
    veh_last[v["track_id"]] = v

print("Plate vs first mph sample timing (last 25 plates):")
early = late = same = no_mph = 0
for p in plates[-25:]:
    tid = p["track_id"]
    v = veh_last.get(tid)
    pt = datetime.fromisoformat(p["time"]).timestamp()
    if not v:
        print(f"  #{tid} no veh")
        continue
    samples = v.get("samples") or []
    mphs = [s for s in samples if len(s) > 3 and s[3] is not None]
    if not mphs:
        no_mph += 1
        print(f"  plate #{tid} at y={p.get('y_m')} mph={p.get('mph')} | vehicle never got mph sample best={v.get('speed_mph_best')}")
        continue
    first = mphs[0][0]
    delta = pt - first
    tag = "plate_BEFORE_speed" if delta < -0.2 else ("plate_AFTER_speed" if delta > 0.2 else "around_same")
    if tag.startswith("plate_BEFORE"):
        early += 1
    elif tag.startswith("plate_AFTER"):
        late += 1
    else:
        same += 1
    print(
        f"  #{tid} plate_y={p.get('y_m')} plate_mph={p.get('mph')} | "
        f"first_mph@{mphs[0][3]}mph y~sample dt_plate-firstmph={delta:+.2f}s -> {tag} | best={v.get('speed_mph_best')}"
    )

print(f"\nSummary last 25: plate_before_speed={early} after={late} same={same} veh_never_mph={no_mph}")

# Live recent from API file via curl already saved? fetch via urllib
import urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:8000/api/stats/today",
    headers={"Authorization": "Basic " + __import__("base64").b64encode(b"crew:kerne").decode()},
)
with urllib.request.urlopen(req) as r:
    d = json.load(r)
print("\nLive Last plates (memory):")
for p in d.get("plates", []):
    print(f"  #{p.get('track_id')} {p.get('plate')} mph={p.get('mph')} y={p.get('y_m')}")
print("pipeline from health elsewhere")
