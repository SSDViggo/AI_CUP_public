# -*- coding: utf-8 -*-
"""比對兩份 submission：是否逐位元相同、各類別框數、label 不同的框數、同位置框的平均 IoU。

    python colab/compare_submissions.py <重跑的> <當時上傳的>
"""
import collections
import hashlib
import json
import sys

import shapely.geometry as sg


def iou(p, q):
    A, B = sg.Polygon(p).buffer(0), sg.Polygon(q).buffer(0)
    u = A.union(B).area
    return A.intersection(B).area / u if u > 0 else 0.0


def main(a_path, b_path):
    raw_a, raw_b = open(a_path, "rb").read(), open(b_path, "rb").read()
    print("A:", a_path, hashlib.md5(raw_a).hexdigest())
    print("B:", b_path, hashlib.md5(raw_b).hexdigest())
    a, b = json.loads(raw_a), json.loads(raw_b)
    if a == b:
        print("內容完全相同")
        return
    ca = collections.Counter(o["label"] for v in a.values() for o in v)
    cb = collections.Counter(o["label"] for v in b.values() for o in v)
    print("框數 A:", dict(ca))
    print("框數 B:", dict(cb))
    diff_label, ious, unmatched = collections.Counter(), [], 0
    for k in sorted(set(a) | set(b)):
        oa, ob = a.get(k, []), b.get(k, [])
        used = set()
        box = lambda o: (min(x for x, _ in o["points"]), min(y for _, y in o["points"]),
                         max(x for x, _ in o["points"]), max(y for _, y in o["points"]))
        bb = [box(p) for p in ob]
        for o in oa:
            best, bj = 0.0, None
            x0, y0, x1, y1 = box(o)
            for j, p in enumerate(ob):
                if j in used or bb[j][0] > x1 or bb[j][2] < x0 or bb[j][1] > y1 or bb[j][3] < y0:
                    continue
                v = iou(o["points"], p["points"])
                if v > best:
                    best, bj = v, j
            if bj is None or best < 0.5:
                unmatched += 1
                continue
            used.add(bj)
            ious.append(best)
            if o["label"] != ob[bj]["label"]:
                diff_label["%s→%s" % (ob[bj]["label"], o["label"])] += 1
    print("同位置框 %d 個，平均 IoU %.4f；配不到 %d 個" % (len(ious), sum(ious) / max(len(ious), 1), unmatched))
    print("label 不同（B→A）:", dict(diff_label) or "無")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
