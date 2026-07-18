import json
c = json.load(open("/opt/yolo/calibration.json"))
for s in c["stripes"]:
    print(s["line"], s["near"], s["far"])
for g in c["guide_lines"]:
    print(g["label"], g["p1"], g["p2"])
