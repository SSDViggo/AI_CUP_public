# -*- coding: utf-8 -*-
"""同一片實體模組在各影格的 hotspot 標籤一致嗎？只做分析、不改檔案（2026-12-03）。

為什麼：train 裡同一片模組在不同影格的標註 99.6% 一致（problem.md P15），GT 很可能也是整片模組一起標。
目前的提交檔經過規則 A／B／C／D、兩種刪框、prune95、prune_seg、補框之後，同一片模組可能在某些影格是 hotspot、
某些影格是 panel——至少有一邊是錯的。這裡統計有多少，以及改成和多數一致的預期增減。

不一致分兩種（只看有 ≥ --min-views 個其他影格配得上的框；用 mv_fill 的直接對位，不做遞移）：
  少數派 hotspot：這張是 hotspot、其他影格多數是 panel → 候選改成 panel
  少數派 panel  ：這張是 panel、其他影格多數是 hotspot → 候選改成 hotspot
預期增減用 hotspot_prune.py 同一套校準（分類器分數 → 估計 TIoU；分數 = 本影格＋配上影格平均，同規則 D）：
  改成 hotspot：估計 TIoU > 損益兩平才加分；改成 panel：估計 TIoU < 損益兩平才加分。
已知校準對「原本的框」偏樂觀約兩倍（prune95、prune_seg 實測），所以另外列出 ×2 修正後的結果。

    python tools/module_consistency.py --sub outputs/prune_seg_add/submission.json \
        --cls-scores outputs/diag/scores_combD010.json --cur-hotspot 0.58619
"""
import argparse
import collections
import json
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mv_fill as mv  # noqa: E402
from ir_gray import is_color  # noqa: E402


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-3, 1 - 1e-3)
    return np.log(x / (1 - x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True, help="目前最佳的 label 檔（物件順序要和 --cls-scores 一致，例如 prune_seg_add）")
    ap.add_argument("--cls-scores", required=True, help="module_cls_ext.py score 的輸出（combD010 的物件順序）")
    ap.add_argument("--cur-hotspot", type=float, required=True, help="目前最佳的 TIoU_hotspot（損益兩平 = 它的一半）")
    ap.add_argument("--calib", default="1.90,1.38", help="hotspot_prune.py 印出的校準 a,b")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--G", type=float, default=909.0, help="GT 數（全部測試集等效，hotspot_prune.py 的 G）")
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--ir-gray", default=os.path.join(ROOT, "outputs", "test_IR_gray"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "outputs", "mv_cache"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "diag", "module_consistency.csv"))
    a = ap.parse_args()

    sub = json.load(open(a.sub, encoding="utf-8"))
    cls = json.load(open(a.cls_scores, encoding="utf-8"))
    key = lambda s: "test/IR/image/%s.jpg" % s
    ids = sorted({os.path.splitext(os.path.basename(k))[0] for k in sub})
    for s in ids:
        if len(cls.get(key(s), [])) != len(sub.get(key(s), [])):
            raise SystemExit("--cls-scores 和 --sub 的物件數對不上（%s）：--sub 要是從 combD010 只改 label 的檔案" % s)
    color = {s: is_color(mv.read(os.path.join(a.data_root, "test", "IR", "image", s + ".jpg"), mv.cv2.IMREAD_COLOR)) for s in ids}
    margs = types.SimpleNamespace(cache=a.cache, ir_gray=a.ir_gray, data_root=a.data_root, eo_pairs="ir")
    H = mv.register("IR", ids, color, margs)
    mods = {s: [np.array(o["points"], np.float32) * mv.SCALE["IR"] for o in sub[key(s)]] for s in ids}
    nb = collections.defaultdict(set)
    for x, i, y, j in mv.associate(mods, H):
        nb[(x, i)].add((y, j))
        nb[(y, j)].add((x, i))

    A, B = [float(v) for v in a.calib.split(",")]
    F = a.cur_hotspot
    be = F / 2
    P = sum(o["label"] == "hotspot" for s in ids for o in sub[key(s)])
    denom = P + a.G
    is_hot = lambda m: sub[key(m[0])][m[1]]["label"] == "hotspot"

    rows = []
    n_linked = collections.Counter()
    for s in ids:
        for i, o in enumerate(sub[key(s)]):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            L = sorted(nb.get((s, i), ()))
            site = "偽彩色" if color[s] else "灰階"
            if len(L) < a.min_views:
                continue
            n_linked[(site, o["label"])] += 1
            frac = sum(is_hot(m) for m in L) / len(L)
            v = [cls[key(t)][j] for t, j in [(s, i)] + L if cls[key(t)][j] is not None]
            x = float(np.mean(v)) if v else np.nan
            t = float(1 / (1 + np.exp(-(A + B * logit([x])[0])))) if np.isfinite(x) else np.nan
            if o["label"] == "hotspot" and frac < 0.5:
                kind = "少數派 hotspot → panel"
                gain = (F - 2 * t) / denom          # 刪一個 TIoU = t 的框，hotspot F1 的變化
                gain2 = (F - 2 * min(2 * t, 1)) / denom
            elif o["label"] == "solar_panel" and frac > 0.5:
                kind = "少數派 panel → hotspot"
                gain = (2 * t - F) / denom          # 加一個 TIoU = t 的框
                gain2 = (2 * t / 2 - F) / denom     # 加框時校準可能偏樂觀，×0.5 當保守估計
            else:
                continue
            rows.append(dict(sid=s, idx=i, site=site, kind=kind, n_views=len(L), frac_hot=frac, score=x, t=t, gain=gain, gain_cons=gain2))

    print("有 ≥ %d 個其他影格配得上的框：" % a.min_views + "、".join("%s %s %d" % (s, l, n) for (s, l), n in sorted(n_linked.items())))
    print("目前 hotspot %.5f、預測 %d 個、損益兩平 TIoU %.3f；校準 t = sigmoid(%.2f + %.2f·logit(分數))\n" % (F, P, be, A, B))
    print("%-22s %-5s %-12s %5s %9s %11s %12s %14s" % ("類型", "案場", "分數區間", "框數", "估計 TIoU", "會加分的框", "預期 hotspot", "保守估計"))
    bins = [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01)]
    tot = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for kind in ("少數派 hotspot → panel", "少數派 panel → hotspot"):
        for site in ("偽彩色", "灰階"):
            for lo, hi in bins:
                rr = [r for r in rows if r["kind"] == kind and r["site"] == site and np.isfinite(r["score"]) and lo <= r["score"] < hi]
                if not rr:
                    continue
                good = [r for r in rr if r["gain"] > 0]
                g, g2 = sum(r["gain"] for r in good), sum(r["gain_cons"] for r in good)
                tot[(kind, site)][0] += len(good)
                tot[(kind, site)][1] += g
                tot[(kind, site)][2] += g2
                print("%-22s %-5s %4.2f～%4.2f   %5d %9.3f %11d %+12.4f %+14.4f" % (
                    kind, site, lo, min(hi, 1), len(rr), np.mean([r["t"] for r in rr]), len(good), g, g2))
    print("\n=== 只改「預期會加分」的框，合計 ===")
    for (kind, site), (n, g, g2) in sorted(tot.items()):
        print("  %-22s %-5s %4d 個｜hotspot %+.4f（總分 %+.4f）｜保守 %+.4f（總分 %+.4f）" % (kind, site, n, g, 0.7 * g / 3, g2, 0.7 * g2 / 3))
    print("\n注意：灰階沒有校準資料（校準來自偽彩色的規則 D 批次），灰階那幾列只能參考。")
    print("保守估計：刪框時把估計 TIoU ×2（prune95、prune_seg 實測偏樂觀約兩倍）；加框時 ×0.5。兩種估計都 > 0 的才值得試。")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import csv
    with open(a.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["sid"])
        w.writeheader()
        w.writerows(rows)
    print("逐框明細：%s" % a.out)


if __name__ == "__main__":
    main()