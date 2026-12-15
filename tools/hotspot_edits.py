# -*- coding: utf-8 -*-
"""12-03 的三個 hotspot 改動（原本是在終端機直接跑的程式片段，收成正式工具以便重現；邏輯和當時完全相同）。
三個子指令都只改 label／reason、不動框形，輸入輸出都是 submission.json，物件順序和 combD010 相同；最後再用 swap_geometry.py 換 v2 框形。

  seg         分段刪框：hotspot_prune.csv 裡「原本、cnx 分數 ≤ 0.05、其他影格是 hotspot 的比例 < 0.67、偵測器信心 < 0.5」
              還沒刪的框 → solar_panel（Public +0.0032，實測平均 TIoU 約 0.07）
  newdet-add  新偵測器補框：目前是 panel、新偵測器（只用 train.csv 重訓）hotspot 信心 ≥ 0.25（IoU ≥ 0.4）、偽彩色、cnx 分數 ≥ 0.05、
              同張影像已有 hotspot（借 reason）→ hotspot（11 個，未上傳驗證）
  consistency 統一同一片模組的 label（module_consistency.py 的明細）：少數派 hotspot 且 cnx 分數 ≤ 0.05 → panel；
              少數派 panel 且（偽彩色 cnx ≥ 0.3 或灰階 ≥ 0.5）→ hotspot（Public +0.0013）
刪框都保護少數成因（reason 少於 50 個框不刪，problem.md P13）。

    python tools/hotspot_edits.py seg --sub outputs/prune_band15/submission.json --out outputs/prune_seg/submission.json
    python tools/hotspot_edits.py consistency --sub outputs/prune_seg/submission.json --out outputs/prune_seg_mc/submission.json
    python tools/hotspot_edits.py selfdrop --sub outputs/prune_seg_mc/submission.json \
        --scores outputs/diag/scores_self.json outputs/diag/scores_self_s1.json --out outputs/prune_seg_mc_self/submission.json
    python tools/hotspot_edits.py newdet-add --sub outputs/prune_seg/submission.json --out outputs/prune_seg_add/submission.json
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
RARE_REASON = 50
K = lambda s: "test/IR/image/%s.jpg" % s


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def hot_reasons(sub):
    return collections.Counter(o.get("reason") for v in sub.values() for o in v if o["label"] == "hotspot")


def to_panel(sub, s, i, nr):
    o = sub[K(s)][i]
    if o["label"] != "hotspot" or nr[o.get("reason")] < RARE_REASON:
        return False
    sub[K(s)][i] = {"label": "solar_panel", "points": o["points"]}
    return True


def cmd_seg(a):
    sub = json.load(open(a.sub, encoding="utf-8"))
    rows = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))
    nr = hot_reasons(sub)
    lh = lambda r: 0.0 if np.isnan(fnum(r["link_hot"])) else fnum(r["link_hot"])
    cf = lambda r: 0.0 if np.isnan(fnum(r["conf"])) else fnum(r["conf"])
    sel = [r for r in rows if r["dropped"] != "True" and r["origin"] == "原本" and fnum(r["score"]) <= 0.05
           and lh(r) < 0.67 and cf(r) < 0.5]
    n = sum(to_panel(sub, r["sid"], int(r["idx"]), nr) for r in sel)
    print("候選 %d 個、實際刪 %d 個、影像 %d 張" % (len(sel), n, len({r["sid"] for r in sel})))
    return sub


def poly(p):
    if len(p) == 2:
        p = [[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]]
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def iou(x, y):
    if not x.intersects(y):
        return 0.0
    return x.intersection(y).area / x.union(y).area


def cmd_newdet_add(a):
    from ir_gray import is_color, read
    sub = json.load(open(a.sub, encoding="utf-8"))
    sc = json.load(open(a.cls_scores, encoding="utf-8"))
    det = json.load(open(a.dets, encoding="utf-8"))
    n = 0
    for k, objs in sub.items():
        if "/IR/" not in k:
            continue
        dh = [(poly(d["points"]), d["conf"]) for d in det.get(k, {}).get("objects", [])
              if d["label"] == "hotspot" and d["conf"] >= a.conf]
        if not dh:
            continue
        if not is_color(read(os.path.join(a.data_root, "test", "IR", "image", os.path.basename(k)))):
            continue
        rs = [o.get("reason") for o in objs if o["label"] == "hotspot" and o.get("reason")]
        if not rs:
            continue
        reason = collections.Counter(rs).most_common(1)[0][0]
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel":
                continue
            c = max([cf for q, cf in dh if iou(poly(o["points"]), q) >= 0.4], default=0)
            s = sc.get(k, [None] * len(objs))[i] or 0
            if c >= a.conf and s >= a.min_score:
                objs[i] = {"label": "hotspot", "points": o["points"], "reason": reason}
                n += 1
    print("補成 hotspot：%d 個（偽彩色、新偵測器信心 ≥ %.2f、cnx 分數 ≥ %.2f、同張影像已有 hotspot）" % (n, a.conf, a.min_score))
    return sub


def cmd_consistency(a):
    sub = json.load(open(a.sub, encoding="utf-8"))
    rows = list(csv.DictReader(open(a.mc, encoding="utf-8-sig")))
    nr = hot_reasons(sub)
    sc = lambda r: fnum(r["score"])
    to_p = [r for r in rows if r["kind"].startswith("少數派 hotspot") and sc(r) <= 0.05]
    to_h = [r for r in rows if r["kind"].startswith("少數派 panel") and
            ((r["site"] == "偽彩色" and sc(r) >= 0.3) or (r["site"] == "灰階" and sc(r) >= 0.5))]
    site_reason = {}
    for site in {r["site"] for r in rows}:
        rs = [sub[K(r["sid"])][int(r["idx"])].get("reason") for r in rows
              if r["site"] == site and sub[K(r["sid"])][int(r["idx"])]["label"] == "hotspot"]
        rs = [x for x in rs if x]
        site_reason[site] = collections.Counter(rs).most_common(1)[0][0] if rs else None
    n1 = sum(to_panel(sub, r["sid"], int(r["idx"]), nr) for r in to_p)
    n2 = 0
    for r in to_h:
        objs = sub[K(r["sid"])]
        o = objs[int(r["idx"])]
        if o["label"] != "solar_panel":
            continue
        rs = [x.get("reason") for x in objs if x["label"] == "hotspot" and x.get("reason")]
        reason = collections.Counter(rs).most_common(1)[0][0] if rs else site_reason.get(r["site"])
        if reason:
            objs[int(r["idx"])] = {"label": "hotspot", "points": o["points"], "reason": reason}
            n2 += 1
    print("hotspot → panel：%d 個；panel → hotspot：%d 個" % (n1, n2))
    return sub


def cmd_selfdrop(a):
    """自我訓練分類器（selftrain_cls.py）在中等分數區判 0 的規則 D 框 → panel。多個 seed 時要全部都 < 門檻才刪。"""
    sub = json.load(open(a.sub, encoding="utf-8"))
    S = [json.load(open(p, encoding="utf-8")) for p in a.scores]
    rows = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))
    nr = hot_reasons(sub)
    mid = [r for r in rows if r["dropped"] != "True" and r["origin"] == "規則D" and a.lo < fnum(r["score"]) <= a.hi]
    val = lambda D, r: D.get(K(r["sid"]), [None] * (int(r["idx"]) + 1))[int(r["idx"])]
    low = [[val(D, r) is not None and val(D, r) < a.thr for r in mid] for D in S]
    for n, l in enumerate(low):
        print("seed 檔 %d：中等分數區 %d 個裡 %d 個 < %.2f" % (n, len(mid), sum(l), a.thr))
    if len(low) > 1:
        both = [all(x) for x in zip(*low)]
        anyl = [any(x) for x in zip(*low)]
        print("各 seed 都判低 %d 個、至少一個判低 %d 個 → 一致率 %.2f（< 0.8 表示判斷不穩，不要上傳）" %
              (sum(both), sum(anyl), sum(both) / max(sum(anyl), 1)))
    sel = [r for r, l in zip(mid, zip(*low)) if all(l)]
    still = [r for r in sel if sub[K(r["sid"])][int(r["idx"])]["label"] == "hotspot"]
    n = sum(to_panel(sub, r["sid"], int(r["idx"]), nr) for r in still)
    print("候選 %d 個、目前還是 hotspot %d 個、實際刪 %d 個" % (len(sel), len(still), n))
    return sub


def cmd_calib_drop(a):
    """用 hotspot_prune.py 的明細（--report，各框的校準 TIoU t）在目前的 submission 上再刪框：
    只看還是 hotspot 的框，依 t 由小到大，用 F = 2S／(P + G) 算預期最佳刪除數，再乘 --shrink。"""
    sub = json.load(open(a.sub, encoding="utf-8"))
    rows = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))
    nr = hot_reasons(sub)
    P = sum(o["label"] == "hotspot" for k, v in sub.items() if "/IR/" in k for o in v)
    F, G = a.cur_hotspot, a.G
    S = F * (P + G) / 2
    c = [r for r in rows if np.isfinite(fnum(r["t"])) and (a.origin == "all" or r["origin"] == a.origin)
         and sub[K(r["sid"])][int(r["idx"])]["label"] == "hotspot"]
    c.sort(key=lambda r: fnum(r["t"]))
    tt = np.array([fnum(r["t"]) for r in c]) * a.t_scale
    curve = [F] + [2 * (S - tt[:n].sum()) / (P - n + G) for n in range(1, len(c) + 1)]
    nb = int(np.argmax(curve))
    n = int(round(nb * a.shrink))
    print("目前 hotspot %d 個、F %.5f、損益兩平 %.3f；候選（%s、還是 hotspot）%d 個" % (P, F, F / 2, a.origin, len(c)))
    for m in sorted({0, n, nb} | {x for x in (25, 50, 100, 150, 200) if x < len(c)}):
        print("  刪 %4d 個（平均 t %.3f）→ hotspot %+.4f、總分 %+.4f%s" % (m, tt[:m].mean() if m else 0, curve[m] - F, 0.7 * (curve[m] - F) / 3,
              "  ← 預期最佳" if m == nb else ("  ← 這次輸出" if m == n else "")))
    k = sum(to_panel(sub, r["sid"], int(r["idx"]), nr) for r in c[:n])
    print("實際刪 %d 個" % k)
    return sub


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("seg", "newdet-add", "consistency", "selfdrop", "calib-drop"):
        p = sp.add_parser(name)
        p.add_argument("--sub", required=True)
        p.add_argument("--out", required=True)
    sp.choices["seg"].add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    p = sp.choices["newdet-add"]
    p.add_argument("--dets", default=os.path.join(ROOT, "outputs", "newdet_base", "detections.json"))
    p.add_argument("--cls-scores", default=os.path.join(ROOT, "outputs", "diag", "scores_combD010.json"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    p = sp.choices["selfdrop"]
    p.add_argument("--scores", nargs="+", required=True, help="selftrain_cls.py 的輸出（可給多個 seed）")
    p.add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    p.add_argument("--lo", type=float, default=0.1)
    p.add_argument("--hi", type=float, default=0.3)
    p.add_argument("--thr", type=float, default=0.05)
    p = sp.choices["calib-drop"]
    p.add_argument("--report", required=True, help="hotspot_prune.py 用新分數跑出的明細（--report 指到別的檔，不要蓋掉原本的）")
    p.add_argument("--cur-hotspot", type=float, required=True, help="--sub 上傳時的 TIoU_hotspot")
    p.add_argument("--G", type=float, default=909.0)
    p.add_argument("--origin", choices=["all", "原本", "規則D"], default="規則D")
    p.add_argument("--shrink", type=float, default=0.5)
    p.add_argument("--t-scale", type=float, default=1.0, help="t 乘上的係數（原本的框實測約是模型的 2 倍）")
    sp.choices["consistency"].add_argument("--mc", default=os.path.join(ROOT, "outputs", "diag", "module_consistency.csv"))
    a = ap.parse_args()
    sub = {"seg": cmd_seg, "newdet-add": cmd_newdet_add, "consistency": cmd_consistency, "selfdrop": cmd_selfdrop, "calib-drop": cmd_calib_drop}[a.cmd](a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("已寫入", a.out)


if __name__ == "__main__":
    main()