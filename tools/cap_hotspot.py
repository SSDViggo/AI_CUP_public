# -*- coding: utf-8 -*-
"""每張 IR 影像最多保留 --k 個 hotspot（依偵測信心），多出來的改成 solar_panel（拿掉 reason）。

理由：訓練集的標註習慣是每張最多標 2 個 hotspot（有 hotspot 的影像平均 1.04 個），
但偵測器在測試集的偽彩色案場平均每張框 2.27 個、最多 12 個；多出來的框大多只是增加 F1 的分母。
多的框不直接刪：yolo2dets 已經把與 hotspot 重疊的面板框刪掉，直接刪會讓那片（多半正常的）模組完全沒有框，
所以改成 solar_panel；若該處已經有 IoU ≥ 0.5 的面板框，才直接刪掉。

submission 沒有信心分數，信心從產生這份 submission 的 detections.json 依 IoU 對回來
（四邊形修正後與原矩形 IoU 中位數約 0.95，取 IoU 最高的偵測框）。

    python tools/cap_hotspot.py --sub outputs/mix_h025_rs_quad/submission.json --dets outputs/mix_h025/detections.json \
        --k 2 --out outputs/mix_h025_rs_quad_cap2/submission.json
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transplant_reason import iou, poly  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True, help="要處理的 submission")
    ap.add_argument("--dets", required=True, help="產生這份 submission 的 detections.json（取信心）")
    ap.add_argument("--k", type=int, default=2, help="每張 IR 影像最多保留幾個 hotspot")
    ap.add_argument("--match-iou", type=float, default=0.5, help="submission 框與偵測框 IoU 低於此值就當成對不到")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.dets, encoding="utf-8") as f:
        dets = json.load(f)

    st = collections.Counter()
    match_ious = []
    for key, objs in sub.items():
        hs = [o for o in objs if o["label"] == "hotspot"]
        if not hs:
            continue
        st["有 hotspot 的影像"] += 1
        st["hotspot 原本"] += len(hs)
        src = [(poly(d), d["conf"]) for d in dets.get(key, {}).get("objects", []) if d["label"] == "hotspot"]
        conf = {}
        for o in hs:
            p = poly(o)
            best = max(src, key=lambda s: iou(p, s[0]), default=None)
            v = iou(p, best[0]) if best else 0.0
            match_ious.append(v)
            if v < args.match_iou:
                st["對不到偵測框（當成信心 0）"] += 1
                conf[id(o)] = 0.0
            else:
                conf[id(o)] = best[1]
        if len(hs) <= args.k:
            continue
        st["超過上限的影像"] += 1
        drop = sorted(hs, key=lambda o: -conf[id(o)])[args.k:]
        panels = [poly(o) for o in objs if o["label"] == "solar_panel"]
        new = []
        drop_ids = {id(o) for o in drop}
        for o in objs:
            if id(o) not in drop_ids:
                new.append(o)
                continue
            p = poly(o)
            if any(iou(p, q) >= 0.5 for q in panels):
                st["多的 hotspot：該處已有面板框，直接刪除"] += 1
            else:
                new.append({"label": "solar_panel", "points": o["points"]})
                st["多的 hotspot：改成 solar_panel"] += 1
        sub[key] = new

    st["hotspot 之後"] = sum(1 for objs in sub.values() for o in objs if o["label"] == "hotspot")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in st.items():
        print("{:32s} {:6d}".format(k, n))
    if match_ious:
        s = sorted(match_ious)
        print("與偵測框的 IoU：中位數 {:.3f}、最小 {:.3f}".format(s[len(s) // 2], s[0]))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
