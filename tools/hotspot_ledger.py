# -*- coding: utf-8 -*-
"""用已經上傳過的 Public 分數，線下拆解 hotspot 的失分（不花上傳次數）。

依 local_eval/scoring.py：每個類別 P = Σs／預測數、R = Σr／GT 數。正確配對時 Σs ≈ Σr（記為 S），
所以 F1 ≈ 2S／(預測數 + GT 數)。刪掉「完全沒碰到 GT」的框時 Σs、Σr 都不變，只有預測數少 d：
    1/F刪後 − 1/F刪前 = −d／(2S)   →   S = d ／ (2 (1/F刪前 − 1/F刪後))
11-28 的兩次刪框（偽彩色刪 36、灰階刪 32，hotspot 0.37017 → 0.37831）就是這種上傳，可以直接解出 S，
再得到 GT 數 G = 2S/F − 預測數，以及之後每批新增框的平均 TIoU（ΔS／Δ框數）。

Public 只是測試集的一部分（比例 f 未知）。只要刪掉的框、新增的框和全部框落在 Public 的比例相同，
S、G、預測數都乘上同一個 f，所以精確度 S/預測數、召回率 S/G、每批框的命中率都和 f 無關。
本工具用「全部測試集的框數」直接計算，得到的是 f = 1 的等效數字；誤差主要來自哪些框剛好落在 Public（二項抽樣）。

假設（報告裡會再列一次）：刪掉的框全部沒碰到 GT；Σs ≈ Σr；新增／刪除的框落在 Public 的比例和全部框相同。

    python tools/hotspot_ledger.py --ledger tools/hotspot_ledger.csv --best combD010
ledger.csv 欄位：name,path,hotspot,base,kind
    hotspot：該次上傳的 TIoU_hotspot；base：拿來比較的那一列 name；kind：drop（只刪框，用來解 S）／add（只加框）／其他
"""
import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ir_gray import is_color  # noqa: E402


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def tail(k):
    return "/".join(k.replace("\\", "/").split("/")[-3:])


def load_hotspots(path):
    sub = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, objs in sub.items():
        if "/IR/" not in k.replace("\\", "/"):
            continue
        out[tail(k)] = [poly(o["points"]) for o in objs if o.get("label") == "hotspot"]
    return out


def site_of(keys, ir_root, cache_path):
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
    todo = [k for k in keys if k not in cache]
    for k in todo:
        im = cv2.imdecode(np.fromfile(os.path.join(ir_root, os.path.basename(k)), np.uint8), cv2.IMREAD_COLOR)
        cache[k] = "color" if is_color(im) else "gray"
    if todo:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    return cache


def diff(A, B, site, iou=0.5):
    """回傳 {site: [新增數, 刪除數]}：B 相對 A（同影像 IoU ≥ iou 一對一配對）。"""
    res = collections.defaultdict(lambda: [0, 0])
    for k in set(A) | set(B):
        a, b = A.get(k, []), B.get(k, [])
        used, n_match = set(), 0
        for pa in a:
            best, bj = 0.0, -1
            for j, pb in enumerate(b):
                if j in used or not pa.intersects(pb):
                    continue
                u = pa.union(pb).area
                v = pa.intersection(pb).area / u if u > 0 else 0.0
                if v > best:
                    best, bj = v, j
            if best >= iou:
                used.add(bj)
                n_match += 1
        s = site.get(k, "gray")
        res[s][0] += len(b) - n_match
        res[s][1] += len(a) - n_match
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--best", required=True, help="目前最佳那一列的 name")
    ap.add_argument("--ir-root", default=os.path.join(ROOT, "data", "test", "IR", "image"))
    ap.add_argument("--site-cache", default=os.path.join(ROOT, "outputs", "diag", "ir_site.json"))
    ap.add_argument("--tau", type=float, default=0.85,
                    help="一個正確 hotspot 框的平均 TIoU（把 S 換算成框數用；第二階段 val 上可用 hotspot_errors.py 量）")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.ledger, encoding="utf-8-sig")))
    by = {r["name"]: r for r in rows}
    H = {}
    for r in rows:
        if not os.path.exists(r["path"]):
            raise SystemExit("找不到 %s（%s）" % (r["path"], r["name"]))
        H[r["name"]] = load_hotspots(r["path"])
        r["F"] = float(r["hotspot"])
    keys = sorted({k for h in H.values() for k in h})
    site = site_of(keys, args.ir_root, args.site_cache)
    n_site = collections.Counter(site[k] for k in keys)
    print("測試集 IR：偽彩色 %d 張、灰階 %d 張" % (n_site["color"], n_site["gray"]))

    print("\n=== 每次上傳的 hotspot 框數 ===")
    print("%-14s %8s %7s %7s %7s   相對 base：新增（偽彩／灰階）／刪除（偽彩／灰階）" % ("name", "hotspot", "全部", "偽彩色", "灰階"))
    for r in rows:
        h = H[r["name"]]
        c = collections.Counter()
        for k, ps in h.items():
            c[site[k]] += len(ps)
        r["P"] = c["color"] + c["gray"]
        r["Pc"], r["Pg"] = c["color"], c["gray"]
        msg = ""
        if r.get("base"):
            d = diff(H[r["base"]], h, site)
            r["add"] = d["color"][0] + d["gray"][0]
            r["rm"] = d["color"][1] + d["gray"][1]
            msg = "+%d（%d／%d）／−%d（%d／%d）" % (r["add"], d["color"][0], d["gray"][0], r["rm"], d["color"][1], d["gray"][1])
        print("%-14s %8.5f %7d %7d %7d   %s" % (r["name"], r["F"], r["P"], c["color"], c["gray"], msg))

    print("\n=== 用刪框上傳解出 S（Σs，TIoU 加總；f = 1 的等效數字） ===")
    anchors = []
    for r in rows:
        if r.get("kind") != "drop" or not r.get("base"):
            continue
        b = by[r["base"]]
        if r["add"] != 0 or r["rm"] <= 0:
            print("  %s 不是純刪框（+%d／−%d），略過" % (r["name"], r["add"], r["rm"]))
            continue
        dinv = 1 / b["F"] - 1 / r["F"]
        if dinv <= 0:
            print("  %s 刪框後分數沒有上升，不能當錨點（刪掉的框有碰到 GT）" % r["name"])
            continue
        S = r["rm"] / (2 * dinv)
        G = 2 * S / b["F"] - b["P"]
        anchors.append((r["base"], S, G, r["rm"]))
        print("  %-14s 刪 %d 個：base %s 的 S = %.1f、G = %.1f → 精確度 %.3f、召回率 %.3f" % (
            r["name"], r["rm"], r["base"], S, G, S / b["P"], S / G))
    if not anchors:
        raise SystemExit("沒有可用的刪框錨點")
    base0 = anchors[0][0]
    if any(a[0] != base0 for a in anchors):
        raise SystemExit("刪框錨點的 base 不同，請分開跑")
    # 多個錨點：S 依刪除數加權平均（每個錨點的抽樣誤差和刪除數的平方根成反比）
    w = np.array([a[3] for a in anchors], float)
    S0 = float(np.average([a[1] for a in anchors], weights=w))
    G = float(np.average([a[2] for a in anchors], weights=w))
    spread = (max(a[2] for a in anchors) - min(a[2] for a in anchors)) / G if len(anchors) > 1 else float("nan")
    print("  合併：GT 數 G ≈ %.1f（各錨點差 %.0f%%；f = 1 的等效數字，實際 Public 是 f×G）" % (G, 100 * spread))
    n_drop = int(w.sum())
    rel = 1 / np.sqrt(max(n_drop * 0.5, 1))
    print("  抽樣誤差：刪掉的 %d 個框大約一半落在 Public，S 與 G 的相對誤差約 ±%.0f%%（f = 0.5 時）" % (n_drop, 100 * rel))

    print("\n=== 每次上傳的 S（固定 G）與每批框的平均 TIoU ===")
    print("%-14s %8s %7s %8s %8s %8s   %s" % ("name", "hotspot", "預測數", "S", "精確度", "召回率", "這批框（相對 base）"))
    for r in rows:
        r["S"] = r["F"] * (r["P"] + G) / 2
        msg = ""
        if r.get("base"):
            b = by[r["base"]]
            b.setdefault("S", b["F"] * (b["P"] + G) / 2)
            dS = r["S"] - b["S"]
            if r["add"] and not r["rm"]:
                msg = "新增 %d 個，平均 TIoU %.3f（損益兩平 %.3f）" % (r["add"], dS / r["add"], b["F"] / 2)
            elif r["rm"] and not r["add"]:
                msg = "刪除 %d 個，平均 TIoU %.3f（低於 %.3f 才划算）" % (r["rm"], -dS / r["rm"], b["F"] / 2)
            else:
                msg = "新增 %d、刪除 %d，S 變化 %+.1f" % (r["add"], r["rm"], dS)
        print("%-14s %8.5f %7d %8.1f %8.3f %8.3f   %s" % (r["name"], r["F"], r["P"], r["S"], r["S"] / r["P"], r["S"] / G, msg))

    b = by[args.best]
    S, P = b["S"], b["P"]
    hits = S / args.tau
    print("\n=== 目前最佳（%s，hotspot %.5f）===" % (args.best, b["F"]))
    print("  精確度 %.3f、召回率 %.3f（TIoU 加權）" % (S / P, S / G))
    print("  換算成框數（假設正確框平均 TIoU %.2f）：預測 %d 個裡約 %.0f 個正確、%.0f 個誤報；GT 約 %.0f 個，漏掉約 %.0f 個"
          % (args.tau, P, hits, P - hits, G, G - hits))
    print("  （以上是 f = 1 的等效數字；Public 實際的框數再乘上 Public 比例）")
    print("  上限估計：")
    print("    刪掉所有誤報（召回不變）          → hotspot %.3f" % (2 * S / (hits + G)))
    print("    補齊所有漏掉的 GT（誤報不變，TIoU %.2f）→ hotspot %.3f" % (args.tau, 2 * (S + (G - hits) * args.tau) / (P + (G - hits) + G)))
    print("  損益兩平：新增的框平均 TIoU > %.3f 才加分；刪掉的框平均 TIoU < %.3f 才加分" % (b["F"] / 2, b["F"] / 2))
    print("\n假設：刪框錨點刪掉的框全部沒碰到 GT；Σs ≈ Σr；各批框落在 Public 的比例和全部框相同。")


if __name__ == "__main__":
    main()