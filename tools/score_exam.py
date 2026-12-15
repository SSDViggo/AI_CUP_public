# -*- coding: utf-8 -*-
"""通用考題：任何「每個框一個分數」的檔案（module_cls_ext.py score 的輸出），用實測命中率已知的幾批框檢查它有沒有分辨能力，
並檢查它在「中等分數區」是不是提供了 cnx_mix 以外的新資訊（2026-12-03）。

考題（實測平均 TIoU 由已上傳的分數算出，見 tools/hotspot_ledger.py）：
  規則 D 各批（ledger kind = add）：實測 0.24～0.77；已刪 prune95、prune_seg：實測 0.07～0.09；
  高分參考組（原本、cnx 分數 > 0.5、多數影格也是）：估計約 0.94。
通過的條件：
  1. 規則 D 各批的平均分數（或 ≥ 門檻的比例）和實測命中率的等級相關高（6 批，≥ 0.8）
  2. 已刪的兩批分數低、高分參考組分數高
  3. 中等分數區（目前的規則 D、cnx 分數 0.1～0.3）裡，和 cnx_mix 分數的等級相關低（< 0.5）：否則只是重複 cnx 的判斷

    python tools/module_cls_ext.py score --weights weights/ext_pre_both_cnx.pt \
        --sub submissions/2026-11-30/2_combD010/submission.json --out outputs/diag/scores_zero_both.json
    python tools/score_exam.py --scores outputs/diag/scores_zero_both.json
"""
import argparse
import csv
import json
import os

import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN = {"D05": 0.66, "combD03": 0.77, "combD02": 0.53, "combD015": 0.36, "combD010": 0.40, "combD005": 0.24}


def tail(k):
    return "/".join(k.replace("\\", "/").split("/")[-3:])


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def piou(a, b):
    if not a.intersects(b):
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def rank(x):
    return np.argsort(np.argsort(np.asarray(x)))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(rank(a[ok]), rank(b[ok]))[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="要考的分數檔（對 combD010 算的）")
    ap.add_argument("--base-scores", default=os.path.join(ROOT, "outputs", "diag", "scores_combD010.json"), help="cnx_mix 的分數（比較用）")
    ap.add_argument("--sub", default=os.path.join(ROOT, "submissions", "2026-11-30", "2_combD010", "submission.json"))
    ap.add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    ap.add_argument("--ledger", default=os.path.join(ROOT, "tools", "hotspot_ledger.csv"))
    ap.add_argument("--thr", type=float, default=0.5, help="「判成 hotspot」的分數門檻（列出 ≥ 門檻的比例）")
    a = ap.parse_args()

    S = json.load(open(a.scores, encoding="utf-8"))
    B = json.load(open(a.base_scores, encoding="utf-8"))
    sub = json.load(open(a.sub, encoding="utf-8"))
    for k, v in S.items():
        if k not in sub or len(v) != len(sub[k]):
            raise SystemExit("--scores 和 combD010 的物件對不上（%s）：要對 %s 算分數" % (k, a.sub))
    POLY = {tail(k): [poly(o["points"]) for o in v] for k, v in sub.items() if "/IR/" in k}
    KEY = {tail(k): k for k in sub}

    def idx_of(t, p):
        ps = POLY.get(t, [])
        j = max(range(len(ps)), key=lambda j: piou(p, ps[j]), default=None)
        return j if j is not None and piou(p, ps[j]) >= 0.5 else None

    def val(D, t, j):
        v = D.get(KEY[t], [None])[j] if j is not None else None
        return np.nan if v is None else float(v)

    def stats(name, items, note=""):
        s = np.array([val(S, t, j) for t, j in items])
        s = s[np.isfinite(s)]
        if not len(s):
            print("  %-34s %5d 個" % (name, 0))
            return None
        print("  %-34s %5d 個｜平均 %.3f｜中位數 %.3f｜≥%.2f：%5.1f%%｜%s" % (name, len(s), s.mean(), np.median(s), a.thr, 100 * np.mean(s >= a.thr), note))
        return float(s.mean()), float(np.mean(s >= a.thr))

    def ir_hot(path):
        d = json.load(open(path, encoding="utf-8"))
        return {tail(k): [poly(o["points"]) for o in v if o.get("label") == "hotspot"] for k, v in d.items() if "/IR/" in k}

    rows = list(csv.DictReader(open(a.ledger, encoding="utf-8-sig")))
    H = {r["name"]: ir_hot(r["path"]) for r in rows if os.path.exists(r["path"])}
    print("=== 1. 規則 D 各批（實測命中率已知）===")
    trend = []
    for r in rows:
        if r.get("kind") != "add" or r.get("base") not in H or r["name"] not in H:
            continue
        items = []
        for t, ps in H[r["name"]].items():
            base = H[r["base"]].get(t, [])
            items += [(t, idx_of(t, p)) for p in ps if not any(piou(p, q) >= 0.5 for q in base)]
        res = stats("規則 D 批次 %s" % r["name"], items, "實測約 %.2f" % KNOWN.get(r["name"], np.nan))
        if res and r["name"] in KNOWN:
            trend.append((KNOWN[r["name"]],) + res)
    if len(trend) >= 3:
        tt = np.array(trend)
        print("  → 和實測命中率的等級相關：平均分數 %.2f、≥%.2f 的比例 %.2f（≥ 0.8 才算明顯）" % (spearman(tt[:, 0], tt[:, 1]), a.thr, spearman(tt[:, 0], tt[:, 2])))

    rep = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))
    fl = lambda x: float(x) if x not in ("", "nan", None) else np.nan
    lh = lambda r: 0.0 if np.isnan(fl(r["link_hot"])) else fl(r["link_hot"])
    cf = lambda r: 0.0 if np.isnan(fl(r["conf"])) else fl(r["conf"])
    it = lambda rs: [(tail("test/IR/image/%s.jpg" % r["sid"]), int(r["idx"])) for r in rs]
    keep = [r for r in rep if r["dropped"] != "True"]
    br = lambda r: r["origin"] == "原本" and fl(r["score"]) <= 0.05 and cf(r) < 0.5
    print("\n=== 2. 已刪的框、參考組 ===")
    stats("已刪 prune95", it([r for r in rep if r["dropped"] == "True"]), "實測約 0.09")
    stats("已刪 prune_seg", it([r for r in keep if br(r) and lh(r) < 0.67]), "實測約 0.07")
    stats("待決定的 84 個", it([r for r in keep if br(r) and lh(r) >= 0.67]), "新偵測器推算約一半對")
    stats("高分參考組", it([r for r in keep if r["origin"] == "原本" and fl(r["score"]) > 0.5 and lh(r) >= 0.67]), "估計約 0.94")
    allp = [(tail(k), j) for k, v in sub.items() if "/IR/" in k for j, o in enumerate(v) if o["label"] == "solar_panel"]
    stats("全部 solar_panel（大多正常）", allp)

    print("\n=== 3. 中等分數區有沒有新資訊（目前的規則 D、cnx 分數 0.1～0.3）===")
    mid = [r for r in keep if r["origin"] == "規則D" and 0.1 < fl(r["score"]) <= 0.3]
    items = it(mid)
    s_new = [val(S, t, j) for t, j in items]
    s_old = [val(B, t, j) for t, j in items]
    stats("中等分數區", items, "← 誤報主要在這裡")
    rho = spearman(s_new, s_old)
    print("  和 cnx_mix 分數的等級相關 %.2f（< 0.5 才算有新資訊；接近 1 = 只是重複 cnx 的判斷）" % rho)
    sn = np.array(s_new, float)
    sn = sn[np.isfinite(sn)]
    if len(sn):
        q = np.percentile(sn, [10, 25, 50, 75, 90])
        print("  分數分布 p10／25／50／75／90：%s（分得開才有用：要有一群明顯低、一群明顯高）" % "／".join("%.3f" % x for x in q))
    print("\n三項都通過才值得用它刪中等分數區的框；只過 1、2 表示它和 cnx 說一樣的事。")


if __name__ == "__main__":
    main()