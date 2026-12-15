# -*- coding: utf-8 -*-
"""物理特徵：模組裡的小亮點（2026-12-03）。用已上傳過、實測命中率已知的幾批 hotspot 框當考題，看它能不能分辨對錯。

為什麼：hotspot 的誤報主要在「分類器分數中等」的框（命中約一半，規則 D 0.1～0.3 那幾批），分類器分不開，
新偵測器對規則 D 的框也分不開（同意率都 2～7%）。偽彩色影像上很多模組有白色小亮點，很可能就是那裡標成 hotspot 的東西；
這個特徵只看影像，和分類器、偵測器的錯誤獨立。偽彩色的亮度和溫度順序一致（BT.601 轉灰階沒有弄錯冷熱，2026-12-03 量過），
所以在 ir-norm 的灰階圖上量。

量測（每片模組）：minAreaRect 拉正成 SHORT×LONG、去掉邊框；
  peak     = 3×3 模糊後的最大值 − 模組中位數（最亮的一小塊比模組本身亮多少）
  peak_z   = (peak − 同張影像所有模組 peak 的中位數) ／ (1.4826 × MAD，至少 1)：去掉整張影像的溫度梯度
  dot_frac = 「> 中位數 + 0.5 × peak」的連通塊（含最亮點）佔模組面積的比例：小白點小、整片偏熱大
  sat      = 模組有 30% 以上的像素 ≥ 250（整片被截成白色，才是真的看不到亮點）
  peak_r   = peak ÷ (255 − 模組中位數)：亮點用掉多少「剩餘亮度空間」（2026-12-03 修正）。
             亮度上限是 255，越亮的模組能高出的空間越小，同樣亮到發白的小亮點，peak 會被壓低；
             peak_r 不管模組本身多亮，亮點一路亮到白色就接近 1。

考題（實測平均 TIoU 已知，見 tools/hotspot_ledger.py、tools/second_opinion.py）：
  規則 D 各批（ledger kind = add）、已刪的 prune95 與 prune_seg、待決定的 84 個、高分參考組。
重點是規則 D 各批之間要有趨勢：誤報主要在那裡。

    python tools/hotdot_feature.py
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

SHORT, LONG = 32, 48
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


def rectify(g, pts):
    rect = cv2.minAreaRect(np.asarray(pts, np.float32))
    box = cv2.boxPoints(rect)
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)  # 第 0→1 邊是短邊
    dst = np.float32([[0, 0], [SHORT - 1, 0], [SHORT - 1, LONG - 1], [0, LONG - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(g, M, (SHORT, LONG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def module_raw(g, pts):
    r = rectify(g, pts).astype(np.float32)
    m = 3
    r = r[m:-m, m:-m]
    med = float(np.median(r))
    b = cv2.GaussianBlur(r, (3, 3), 0)
    yx = np.unravel_index(int(np.argmax(b)), b.shape)
    peak = float(b[yx] - med)
    frac = 0.0
    if peak > 1:
        hot = (b > med + 0.5 * peak).astype(np.uint8)
        n, lab = cv2.connectedComponents(hot, connectivity=8)
        frac = float((lab == lab[yx]).sum() / lab.size)
    return dict(peak=peak, dot_frac=frac, sat=bool((r >= 250).mean() > 0.3), med=med,
                peak_r=float(peak / max(255.0 - med, 5.0)))


def image_features(g, polys):
    raw = [module_raw(g, p) for p in polys]
    pk = np.array([x["peak"] for x in raw]) if raw else np.zeros(0)
    if len(pk):
        c = float(np.median(pk))
        s = max(1.4826 * float(np.median(np.abs(pk - c))), 1.0)
        for x in raw:
            x["peak_z"] = (x["peak"] - c) / s
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", default=os.path.join(ROOT, "submissions", "2026-11-30", "2_combD010", "submission.json"),
                    help="量測用的框（hotspot_prune.csv 的索引也是對應這份）")
    ap.add_argument("--ir-gray", default=os.path.join(ROOT, "outputs", "test_IR_gray"))
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    ap.add_argument("--ledger", default=os.path.join(ROOT, "tools", "hotspot_ledger.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "diag", "hotdot_features.csv"))
    a = ap.parse_args()

    sub = json.load(open(a.sub, encoding="utf-8"))
    F, POLY = {}, {}
    n_color = 0
    for k, objs in sub.items():
        if "/IR/" not in k.replace("\\", "/") or not objs:
            continue
        fn = os.path.basename(k)
        col = is_color(cv2.imdecode(np.fromfile(os.path.join(a.data_root, "test", "IR", "image", fn), np.uint8), cv2.IMREAD_COLOR))
        n_color += col
        g = cv2.imdecode(np.fromfile(os.path.join(a.ir_gray, fn), np.uint8), cv2.IMREAD_GRAYSCALE)
        feats = image_features(g, [o["points"] for o in objs])
        t = tail(k)
        POLY[t] = [poly(o["points"]) for o in objs]
        for i, (o, f) in enumerate(zip(objs, feats)):
            F[(t, i)] = dict(f, label=o["label"], color=col)
    print("量測 %d 張 IR（偽彩色 %d 張）、%d 片模組" % (len({k for k, _ in F}), n_color, len(F)))

    def lookup(t, p):
        ps = POLY.get(t, [])
        best = max(range(len(ps)), key=lambda j: piou(p, ps[j]), default=None)
        return F.get((t, best)) if best is not None and piou(p, ps[best]) >= 0.5 else None

    def stats(name, fs, note=""):
        fs = [f for f in fs if f is not None]
        if not fs:
            print("  %-36s %5d 個" % (name, 0))
            return None
        z = np.array([f["peak_z"] for f in fs])
        pr = np.array([f["peak_r"] for f in fs])
        fr = np.array([f["dot_frac"] for f in fs])
        sat = np.mean([f["sat"] for f in fs])
        print("  %-36s %5d 個｜peak_r 中位數 %.2f｜≥0.25：%5.1f%%｜≥0.5：%5.1f%%｜≥0.8：%5.1f%%｜peak_z≥4：%5.1f%%｜亮點佔比 %.3f｜整片白 %4.1f%%｜%s" % (
            name, len(fs), np.median(pr), 100 * np.mean(pr >= 0.25), 100 * np.mean(pr >= 0.5), 100 * np.mean(pr >= 0.8),
            100 * np.mean(z >= 4), np.median(fr), 100 * sat, note))
        return float(np.mean(pr >= 0.25)), float(np.mean(pr >= 0.5)), float(np.mean(pr >= 0.8))

    # 規則 D 各批
    def ir_hot(path):
        s = json.load(open(path, encoding="utf-8"))
        return {tail(k): [poly(o["points"]) for o in v if o.get("label") == "hotspot"] for k, v in s.items() if "/IR/" in k.replace("\\", "/")}

    rows = list(csv.DictReader(open(a.ledger, encoding="utf-8-sig")))
    H = {r["name"]: ir_hot(r["path"]) for r in rows if os.path.exists(r["path"])}
    print("\n=== 考題：規則 D 各批（實測平均 TIoU 已知；只看偽彩色）===")
    trend = []
    for r in rows:
        if r.get("kind") != "add" or r.get("base") not in H or r["name"] not in H:
            continue
        fs = []
        for t, ps in H[r["name"]].items():
            base = H[r["base"]].get(t, [])
            for p in ps:
                if not any(piou(p, q) >= 0.5 for q in base):
                    f = lookup(t, p)
                    if f is not None and f["color"]:
                        fs.append(f)
        res = stats("規則 D 批次 %s" % r["name"], fs, "實測約 %.2f" % KNOWN[r["name"]] if r["name"] in KNOWN else "")
        if res and r["name"] in KNOWN:
            trend.append((KNOWN[r["name"]], res[0], res[1], res[2]))
    if len(trend) >= 3:
        tt = np.array(trend)
        rk = lambda x: np.argsort(np.argsort(x))
        r = [np.corrcoef(rk(tt[:, 0]), rk(tt[:, j]))[0, 1] for j in (1, 2, 3)]
        print("  → 和實測命中率的等級相關：peak_r ≥0.25 的比例 %.2f、≥0.5 %.2f、≥0.8 %.2f（6 批，0.8 以上才算明顯）" % tuple(r))

    # 已刪、待決定、參考組
    rep = list(csv.DictReader(open(a.report, encoding="utf-8-sig")))
    fl = lambda x: float(x) if x not in ("", "nan", None) else np.nan
    lh = lambda r: 0.0 if np.isnan(fl(r["link_hot"])) else fl(r["link_hot"])
    cf = lambda r: 0.0 if np.isnan(fl(r["conf"])) else fl(r["conf"])
    get = lambda r: F.get((tail("test/IR/image/%s.jpg" % r["sid"]), int(r["idx"])))
    keep = [r for r in rep if r["dropped"] != "True"]
    base_rule = lambda r: r["origin"] == "原本" and fl(r["score"]) <= 0.05 and cf(r) < 0.5
    print("\n=== 考題：已刪的框、待決定、參考組（偽彩色）===")
    stats("已刪 prune95", [get(r) for r in rep if r["dropped"] == "True"], "實測約 0.09")
    stats("已刪 prune_seg", [get(r) for r in keep if base_rule(r) and lh(r) < 0.67], "實測約 0.07")
    stats("待決定：原本、≤0.05、多數影格也是", [get(r) for r in keep if base_rule(r) and lh(r) >= 0.67], "第二意見推算約一半對")
    stats("參考：原本、分數 >0.5、多數影格也是", [get(r) for r in keep if r["origin"] == "原本" and fl(r["score"]) > 0.5 and lh(r) >= 0.67], "估計約 0.94")
    for lo, hi in ((0.1, 0.2), (0.2, 0.3)):
        stats("目前的規則 D、分數 %.1f～%.1f" % (lo, hi), [get(r) for r in keep if r["origin"] == "規則D" and lo < fl(r["score"]) <= hi],
              "← 誤報主要在這裡")
    allp = [f for f in F.values() if f["color"] and f["label"] == "solar_panel"]
    stats("參考：偽彩色全部 solar_panel", allp, "大多是正常模組")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "idx", "label", "color", "peak", "peak_z", "peak_r", "dot_frac", "sat"])
        for (t, i), f in sorted(F.items()):
            w.writerow([t, i, f["label"], int(f["color"]), "%.2f" % f["peak"], "%.3f" % f.get("peak_z", np.nan), "%.3f" % f["peak_r"], "%.4f" % f["dot_frac"], int(f["sat"])])
    print("\n怎麼看：規則 D 各批的 peak_r 比例要隨實測命中率一起升降（等級相關接近 1）；已刪的兩批要接近「全部 solar_panel」。")
    print("每片模組的特徵：%s" % a.out)


if __name__ == "__main__":
    main()