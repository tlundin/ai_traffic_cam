import json
from pathlib import Path
from datetime import datetime

day = datetime.now().strftime("%Y%m%d")
plates = [json.loads(l) for l in Path(f"/opt/yolo/logs/plates-{day}.jsonl").read_text().splitlines() if l.strip()]
vehs = [json.loads(l) for l in Path(f"/opt/yolo/logs/vehicles-{day}.jsonl").read_text().splitlines() if l.strip()]

# Index latest vehicle by track_id near plate time is hard; match by track_id + closest t_first
print("Correlate last 20 plates with vehicle pass of same track_id (latest before/near plate):")
for p in plates[-20:]:
    tid = p.get("track_id")
    pt = p.get("time")
    cands = [v for v in vehs if v.get("track_id") == tid]
    # pick last candidate
    v = cands[-1] if cands else None
    if not v:
        print(f"  plate {pt} #{tid} mph={p.get('mph')} y={p.get('y_m')}  NO vehicle")
        continue
    samples = v.get("samples") or []
    mph_idx = [i for i,s in enumerate(samples) if len(s)>3 and s[3] is not None]
    first_mph_t = samples[mph_idx[0]][0] if mph_idx else None
    # plate iso -> epoch rough
    print(
        f"  plate {pt} #{tid} p_mph={p.get('mph')} p_y={p.get('y_m')} | "
        f"veh best={v.get('speed_mph_best')} n={len(samples)} n_mph={len(mph_idx)} "
        f"first_mph_t={first_mph_t} y={v.get('y_range_m')}"
    )

# Aggregate: among recent plates after marks speed deploy (~18:50), how often vehicle has best but plate null
cut = "2026-07-18T18:50"
recent_p = [p for p in plates if (p.get("time") or "") >= cut]
veh_by_tid = {}
for v in vehs:
    if (v.get("time") or "") >= cut:
        veh_by_tid[v["track_id"]] = v  # last wins

both = plate_null_veh_yes = plate_yes = plate_null_veh_null = 0
for p in recent_p:
    # unique last plate per track in this loop — use all
    v = veh_by_tid.get(p["track_id"])
    if p.get("mph") is not None:
        plate_yes += 1
    elif v and v.get("speed_mph_best") is not None:
        plate_null_veh_yes += 1
    else:
        plate_null_veh_null += 1

print(f"\nSince {cut}: plates={len(recent_p)}")
print(f"  plate has mph: {plate_yes}")
print(f"  plate null but vehicle best exists: {plate_null_veh_yes}")
print(f"  plate null and vehicle also no best: {plate_null_veh_null}")

# How soon after entering zone does mph appear (among vehicles with mph)?
delays = []
n_late = 0
for v in vehs:
    if (v.get("time") or "") < cut:
        continue
    samples = v.get("samples") or []
    if not samples:
        continue
    t0 = samples[0][0]
    mphs = [s for s in samples if len(s)>3 and s[3] is not None]
    if mphs:
        delays.append(mphs[0][0] - t0)
    else:
        n_late += 1
if delays:
    delays.sort()
    print(f"\nVehicles with mph since cut: {len(delays)}; without any mph sample: {n_late}")
    print(f"  delay first mph sample after first in-zone: "
          f"p50={delays[len(delays)//2]:.2f}s p90={delays[int(len(delays)*0.9)]:.2f}s "
          f"max={delays[-1]:.2f}s mean={sum(delays)/len(delays):.2f}s")
