# -*- coding: utf-8 -*-
"""把一份 submission 的框形換成另一份的（label、reason 完全不動）。

用途（2026-12-01）：A100 重建的 combD010_qv2 Public 0.8743 < 原本 combD010 0.8752，但 panel 0.9223 → 0.9322。
hotspot／crack 下降來自重建流程的其他差異（cnx_mix 分類器重訓 → 規則 D 補的片數不同等），不是修正器。
mv_fill、crack_filter 只改 label／reason、不動框形，所以把 combD010 的每個框換成 v2 修正器的四邊形，
就能得到「只差修正器」的版本。

配對：同一張影像裡，--labels 的每個框和 --geom 的框兩兩算 IoU，由高到低一對一配對，IoU ≥ --iou 才換。
配不到的框保持原樣。

    python tools/swap_geometry.py --labels submissions/2026-11-30/2_combD010/submission.json \
        --geom outputs/rs_quadall_v2/submission.json --out outputs/combD010_geomv2/submission.json
"""
import argparse
import collections
import json
import os

import numpy as np
from shapely.geometry import Polygon


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def iou_matrix(A, B):
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        ba = a.bounds
        for j, b in enumerate(B):
            bb = b.bounds
            if ba[2] < bb[0] or bb[2] < ba[0] or ba[3] < bb[1] or bb[3] < ba[1]:
                continue
            u = a.union(b).area
            if u > 0:
                M[i, j] = a.intersection(b).area / u
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="保留 label／reason 的 submission（例如 combD010）")
    ap.add_argument("--geom", required=True, help="提供框形的 submission（例如 v2 修正器的輸出，mv_fill 之前那份即可）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--classes", default="solar_panel,hotspot,crack",
                    help="只換這些類別的框形（依 --labels 裡的 label）；例如只換 solar_panel")
    args = ap.parse_args()

    lab = json.load(open(args.labels, encoding="utf-8"))
    geo = json.load(open(args.geom, encoding="utf-8"))
    tail = lambda k: "/".join(k.replace("\\", "/").split("/")[-3:])
    geo_by = {tail(k): v for k, v in geo.items()}
    missing = [k for k in lab if tail(k) not in geo_by]
    if missing:
        raise SystemExit("--geom 缺少 %d 張影像（例：%s）" % (len(missing), missing[0]))

    classes = set(args.classes.split(","))
    st = collections.Counter()
    ious = collections.defaultdict(list)
    for key, objs in lab.items():
        G = geo_by[tail(key)]
        if not objs or not G:
            st["沒有可配對的框"] += len(objs)
            continue
        M = iou_matrix([poly(o["points"]) for o in objs], [poly(g["points"]) for g in G])
        used_i, used_j = set(), set()
        for flat in np.argsort(-M, axis=None):
            i, j = np.unravel_index(flat, M.shape)
            if M[i, j] < args.iou:
                break
            if i in used_i or j in used_j or objs[i]["label"] not in classes:
                continue
            used_i.add(i)
            used_j.add(j)
            objs[i]["points"] = G[j]["points"]
            ious[objs[i]["label"]].append(M[i, j])
        for i, o in enumerate(objs):
            st["%s 換框形" % o["label"] if i in used_i else "%s 保留原框形（配不到）" % o["label"]] += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(lab, f, ensure_ascii=False)
    for k, n in sorted(st.items()):
        print("%6d  %s" % (n, k))
    for k, v in sorted(ious.items()):
        print("  %-12s 換框前後 IoU 平均 %.4f（最低 %.3f）" % (k, np.mean(v), np.min(v)))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()