# -*- coding: utf-8 -*-
"""把一份 submission 的 reason 搬到另一份 submission 的框上（框不動，只換 reason）。

用途：TTA 的框定位較好，但換了框之後 Qwen 寫出的 reason 也跟著變（prompt 含同編號兩個模態的偵測結果），
Public Leaderboard 上 F1_TEXT 從 0.867 掉到 0.766。這裡保留 --boxes 的框，凡是和 --reasons 裡
同影像、同類別的框 IoU ≥ --iou，就改用 --reasons 那個框的 reason；配不到的框保留自己原本的 reason。

    python tools/transplant_reason.py --boxes outputs/mix_h025/submission.json --reasons outputs/submission.json --out outputs/mix_h025_rs/submission.json
"""
import argparse
import collections
import json
import os

from shapely.geometry import Polygon

ANOMALY = ("hotspot", "crack")


def poly(o):
    pts = o["points"]
    if len(pts) == 2:  # 兩點 = 矩形對角
        (x0, y0), (x1, y1) = pts
        pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", required=True, help="要保留框的 submission")
    ap.add_argument("--reasons", required=True, help="要借用 reason 的 submission")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.boxes, encoding="utf-8") as f:
        boxes = json.load(f)
    with open(args.reasons, encoding="utf-8") as f:
        reasons = json.load(f)

    st = collections.Counter()
    for key, objs in boxes.items():
        src = {c: [(poly(o), o.get("reason")) for o in reasons.get(key, []) if o["label"] == c] for c in ANOMALY}
        for o in objs:
            if o["label"] not in ANOMALY:
                continue
            p = poly(o)
            best = max(src[o["label"]], key=lambda s: iou(p, s[0]), default=None)
            if best is None or iou(p, best[0]) < args.iou:
                st[(o["label"], "配不到，保留原 reason")] += 1
            elif best[1] == o.get("reason"):
                st[(o["label"], "配到，reason 本來就相同")] += 1
            else:
                o["reason"] = best[1]
                st[(o["label"], "配到，改用借來的 reason")] += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False)
    for (c, k), n in sorted(st.items()):
        print("{:8s} {:20s} {:5d}".format(c, k, n))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
