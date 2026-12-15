# -*- coding: utf-8 -*-
"""在偽彩色（或灰階）IR 影像上把 hotspot 門檻放低：信心在 [--thr, 現有門檻) 的偵測框也當成 hotspot。

理由：「每張最多 2 個」的實驗把偽彩色案場信心最低的 199 個 hotspot 刪掉，TIoU_hotspot 從 0.2704 掉到 0.2228，
表示那些低信心框的命中率高於損益兩平（預期 TIoU > F1/2 ≈ 0.135），那個案場本來就一張有很多 hotspot。

做法：新框與 submission 中某個 solar_panel 的 IoU ≥ 0.5 → 把那個面板改成 hotspot（保留四邊形修正後的形狀）；
對不到面板就直接加上偵測框的矩形。reason 一律用 --reason（偽彩色案場已驗證是「隱裂／電性異常」那一類）。

    python tools/add_hotspot.py --sub outputs/rs_quad_colorA/submission.json --dets outputs/mix/detections.json \
        --thr 0.15 --frames color --out outputs/rs_quad_colorA_c015/submission.json
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_gray import is_color  # noqa: E402
from transplant_reason import iou, poly  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REASON_A = "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--dets", required=True, help="門檻較低的 detections.json（例如 outputs/mix/detections.json，hotspot ≥ 0.15）")
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--frames", choices=["all", "color", "gray"], default="color")
    ap.add_argument("--reason", default=REASON_A)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.dets, encoding="utf-8") as f:
        dets = json.load(f)
    st = collections.Counter()
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        cand = [d for d in dets.get(key, {}).get("objects", []) if d["label"] == "hotspot" and d["conf"] >= args.thr]
        if not cand:
            continue
        if args.frames != "all":
            im = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_COLOR)
            if is_color(im) != (args.frames == "color"):
                continue
        hs = [poly(o) for o in objs if o["label"] == "hotspot"]
        for d in sorted(cand, key=lambda d: -d["conf"]):
            p = poly(d)
            if any(iou(p, q) >= 0.5 for q in hs):
                continue  # 已經是 hotspot
            best_i, best_v = None, 0.0
            for i, o in enumerate(objs):
                if o["label"] == "solar_panel":
                    v = iou(p, poly(o))
                    if v > best_v:
                        best_i, best_v = i, v
            if best_v >= 0.5:
                objs[best_i] = {"label": "hotspot", "points": objs[best_i]["points"], "reason": args.reason}
                st["面板改成 hotspot"] += 1
            else:
                objs.append({"label": "hotspot", "points": d["points"], "reason": args.reason})
                st["新加矩形 hotspot（對不到面板）"] += 1
            hs.append(p)
    st["hotspot 之後"] = sum(o["label"] == "hotspot" for v in sub.values() for o in v)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in st.items():
        print("  %-28s %6d" % (k, n))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
