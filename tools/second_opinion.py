# -*- coding: utf-8 -*-
"""第二個獨立判斷：用另一個偵測器（例如只用 train.csv 重訓的 PRB-FPN）對每個 hotspot 框打分，
看它能不能分辨「實測命中率已知」的幾批框；能的話，就用它決定證據矛盾的框要不要刪（2026-12-03）。

為什麼：hotspot 的瓶頸是偽彩色框的對錯分不開，而分類器換 seed、集成都沒有幫助（錯在同樣的地方）。
另一個偵測器是不同資料、不同起點獨立訓練的，錯誤不會完全重疊；它在測試集上判 hotspot 很保守（287 vs 614 個），
所以「它也判成 hotspot」是一個額外的證據。

考題（實測平均 TIoU 已知，來自已上傳的分數，見 tools/hotspot_ledger.py）：
  已刪的框：hotspot_prune.csv 裡 dropped = True（prune95，實測約 0.09）、prune_seg 的規則（實測約 0.07）
  規則 D 各批：ledger 裡 kind = add 的列（實測 0.24～0.77）
如果「新偵測器也判 hotspot 的比例」和實測命中率一起高低，它就有分辨能力。

    # 先讓新偵測器輸出低信心的 hotspot（只重跑 dets）
    python pipeline.py dets --test-root data/test --work outputs/newdet_base --conf solar_panel=0.25,hotspot=0.05,crack=0.25
    python tools/second_opinion.py --dets outputs/newdet_base/detections.json
"""
import argparse
import collections
import csv
import json
import os

import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def poly(points):
    pts = points if len(points) != 2 else [[points[0][0], points[0][1]], [points[1][0], points[0][1]],
                                             [points[1][0], points[1][1]], [points[0][0], points[1][1]]]
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def piou(a, b):
    if not a.intersects(b):
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def tail(k):
    return "/".join(k.replace("\\", "/").split("/")[-3:])


def ir_hot(path):
    sub = json.load(open(path, encoding="utf-8"))
    return {tail(k): [poly(o["points"]) for o in v if o.get("label") == "hotspot"]
            for k, v in sub.items() if "/IR/" in k.replace("\\", "/")}


def new_boxes(a, b, thr=0.5):
    """b 裡有、a 裡沒有的 hotspot 框：[(key, 多邊形)]。"""
    out = []
    for k, ps in b.items():
        base = a.get(k, [])
        for p in ps:
            if not any(piou(p, q) >= thr for q in base):
                out.append((k, p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", required=True, help="另一個偵測器的 detections.json（hotspot 信心門檻要放低，例如 0.05）")
    ap.add_argument("--sub", default=os.path.join(ROOT, "submissions", "2026-11-30", "2_combD010", "submission.json"),
                    help="hotspot_prune.csv 的索引所對應的 submission（combD010）")
    ap.add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    ap.add_argument("--ledger", default=os.path.join(ROOT, "tools", "hotspot_ledger.csv"))
    ap.add_argument("--iou", type=float, default=0.4, help="另一個偵測器的框和 hotspot 框算同一片模組的 IoU（矩形 vs 四邊形，放寬一點）")
    ap.add_argument("--agree-conf", type=float, default=0.25, help="另一個偵測器信心 ≥ 此值才算「也判 hotspot」")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "diag", "second_opinion.csv"))
    a = ap.parse_args()

    dets = json.load(open(a.dets, encoding="utf-8"))
    D = collections.defaultdict(list)
    for k, v in dets.items():
        for d in v.get("objects", []):
            if d.get("label") == "hotspot":
                D[tail(k)].append((poly(d["points"]), float(d["conf"])))
    n_det = sum(len(v) for v in D.values())
    print("另一個偵測器的 hotspot 框 %d 個（信心 ≥ %.2f 的 %d 個）" % (n_det, a.agree_conf, sum(c >= a.agree_conf for v in D.values() for _, c in v)))

    def conf_of(k, p):
        c = [cf for q, cf in D.get(k, []) if piou(p, q) >= a.iou]
        return max(c) if c else 0.0

    def summarize(name, items, measured=""):
        if not items:
            print("  %-34s %5d 個" % (name, 0))
            return
        cs = np.array([conf_of(k, p) for k, p in items])
        print("  %-34s %5d 個｜也判 hotspot %5.1f%%｜平均信心 %.3f｜%s" % (
            name, len(cs), 100 * np.mean(cs >= a.agree_conf), cs.mean(), measured))

    # ---------------- 考題 1：規則 D 各批（實測 TIoU 由 ledger 算，這裡列出名稱，數字見 hotspot_ledger.py 的輸出）
    print("\n=== 考題：實測命中率已知的各批框 ===")
    rows = list(csv.DictReader(open(a.ledger, encoding="utf-8-sig")))
    H = {r["name"]: ir_hot(r["path"]) for r in rows if os.path.exists(r["path"])}
    known = {"D05": "實測約 0.66", "combD03": "實測約 0.77", "combD02": "實測約 0.53",
             "combD015": "實測約 0.36", "combD010": "實測約 0.40", "combD005": "實測約 0.24"}
    for r in rows:
        if r.get("kind") == "add" and r.get("base") in H and r["name"] in H:
            summarize("規則 D 批次 %s" % r["name"], new_boxes(H[r["base"]], H[r["name"]]), known.get(r["name"], ""))

    # ---------------- 考題 2：已刪的框；以及要決定的框
    sub = json.load(open(a.sub, encoding="utf-8"))
    rep = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))

    def box(r):
        k = "test/IR/image/%s.jpg" % r["sid"]
        return tail(k), poly(sub[k][int(r["idx"])]["points"])

    f = lambda x: float(x) if x not in ("", "nan", None) else np.nan
    groups = collections.OrderedDict()
    groups["已刪 prune95"] = ([r for r in rep if r["dropped"] == "True"], "實測約 0.09")
    keep = [r for r in rep if r["dropped"] != "True"]
    lh = lambda r: 0.0 if np.isnan(f(r["link_hot"])) else f(r["link_hot"])
    cf = lambda r: 0.0 if np.isnan(f(r["conf"])) else f(r["conf"])
    base_rule = lambda r: r["origin"] == "原本" and f(r["score"]) <= 0.05 and cf(r) < 0.5
    groups["已刪 prune_seg（原本、≤0.05、多影格 <0.67）"] = ([r for r in keep if base_rule(r) and lh(r) < 0.67], "實測約 0.07")
    groups["待決定：原本、≤0.05、多數影格也是（84）"] = ([r for r in keep if base_rule(r) and lh(r) >= 0.67], "← 要決定的")
    groups["參考：原本、分數 0.3～0.5、多數影格也是"] = ([r for r in keep if r["origin"] == "原本" and 0.3 < f(r["score"]) <= 0.5 and lh(r) >= 0.67], "校準估計約 0.8")
    groups["參考：原本、分數 > 0.5、多數影格也是"] = ([r for r in keep if r["origin"] == "原本" and f(r["score"]) > 0.5 and lh(r) >= 0.67], "校準估計約 0.94")
    print("\n=== 考題：已刪的框（實測）與要決定的框 ===")
    out_rows = []
    for name, (rs, note) in groups.items():
        items = [box(r) for r in rs]
        summarize(name, items, note)
        for r, (k, p) in zip(rs, items):
            out_rows.append(dict(group=name, sid=r["sid"], idx=r["idx"], score=r["score"], link_hot=r["link_hot"], other_conf=conf_of(k, p)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("\n怎麼看：「也判 hotspot」的比例要隨實測命中率一起升降（已刪的兩批最低、規則 D 高命中的批次較高），才有分辨能力。")
    print("有的話，「待決定」那一批的比例接近已刪的兩批 → 刪；接近高命中的參考組 → 保留。逐框明細：%s" % a.out)


if __name__ == "__main__":
    main()