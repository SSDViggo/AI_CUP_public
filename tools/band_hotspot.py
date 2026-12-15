# -*- coding: utf-8 -*-
"""灰階 IR：把「有旁路二極體亮帶」的 solar_panel 補成 hotspot（2026-12-02，診斷見 tools/hotspot_errors.py）。

診斷：第二階段 val 上 hotspot 的 GT 只有 7 個沒對到，全部是 G03 的「標錯類別」（框在、label 是 solar_panel），
就是成因「旁路二極體或電池串」（score_val 只配對 4/11）。這種 hotspot 是貫穿整片模組、約占寬度 1/3 的亮帶，
不是單點亮斑，偵測器幾乎抓不到；但它是物理特徵，和案場外觀無關，可能推廣到新案場。

量測（和 cause_rules.py 的定義同一個想法，獨立實作）：把模組四邊形拉正成「長邊 × 短邊」的矩形，
沿短邊切成三等分（三個子串）；最亮的那一條比另外兩條亮多少（以同張影像各模組平均亮度的離散程度標準化 → contrast_z）、
沿長邊有多少比例的位置都比較亮（coverage）、第二亮的那條是否也一起亮（single：越小越像「只有一條」）。

    # 1. 在有 GT 的資料上看分布、選門檻（train 的 IR 原本就是灰階）
    python tools/band_hotspot.py cv --ids stage2_deliver/stage2_val_release/val.csv
    python tools/band_hotspot.py cv --ids local_eval/splits/val_ids.txt
    # 2. 套到第二階段 val 的預測，再用 hotspot_errors.py／score_val.py 比較
    python tools/band_hotspot.py apply --sub outputs/s2/quad_v2/submission.json --img-dir data/s2_val/IR/image \
        --site all --need-links 0 --out outputs/s2/quad_v2_band/submission.json
    # 3. 測試集（只動灰階，要求 ≥ 1 個其他影格也量到亮帶）
    python tools/band_hotspot.py apply --sub <目前最佳> --out outputs/<名稱>/submission.json
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys
import types

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ir_gray import is_color  # noqa: E402

LONG, SHORT = 96, 36


def read_gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return im.astype(np.float32)


def order_quad(q):
    q = np.asarray(q, np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def warp(g, points):
    """模組 → LONG×SHORT 的矩形（長邊水平）。點數不是 4 時用外接矩形。"""
    pts = np.asarray(points, np.float64)
    if len(pts) != 4:
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = order_quad(pts)
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[3] - q[0]):
        q = q[[1, 2, 3, 0]]  # 讓第一條邊是長邊
    dst = np.float32([[0, 0], [LONG, 0], [LONG, SHORT], [0, SHORT]])
    M = cv2.getPerspectiveTransform(np.float32(q), dst)
    return cv2.warpPerspective(g, M, (LONG, SHORT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def features(g, polys):
    """同一張影像的所有模組 → [dict]。"""
    patches = [warp(g, p) for p in polys]
    means = np.array([p.mean() for p in patches]) if patches else np.zeros(0)
    med = float(np.median(means)) if len(means) else 0.0
    spread = max(1.4826 * float(np.median(np.abs(means - med))) if len(means) else 0.0, 2.0)
    out = []
    m = SHORT // 10  # 去掉邊緣（框不準時會混到相鄰模組）
    for p, mean in zip(patches, means):
        core = p[m:SHORT - m, 4:LONG - 4]
        thirds = np.array_split(core, 3, axis=0)
        tm = np.array([t.mean() for t in thirds])
        order = np.argsort(tm)[::-1]
        k = order[0]
        others = [t for i, t in enumerate(thirds) if i != k]
        diff = tm[k] - np.mean([tm[i] for i in range(3) if i != k])
        col_band = thirds[k].mean(0)
        col_oth = np.mean([t.mean(0) for t in others], 0)
        cov = float(np.mean(col_band - col_oth > 0.5 * diff)) if diff > 0 else 0.0
        single = float((tm[order[1]] - tm[order[2]]) / diff) if diff > 1e-6 else 9.0
        out.append(dict(contrast_z=float(diff / spread), coverage=cov, single=single, module_z=float((mean - med) / spread)))
    return out


def is_band(f, a):
    return f["contrast_z"] >= a.cz and f["coverage"] >= a.cov and f["single"] <= a.single


def read_ids(path):
    if not path.lower().endswith(".csv"):
        return [(x.strip(), None) for x in open(path, encoding="utf-8") if x.strip()]
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cols = list(rows[0].keys())
    norm = lambda v: os.path.splitext(os.path.basename(str(v).replace("\\", "/")))[0]
    id_col = next((c for c in cols if "id" in c.lower() or "frame" in c.lower()), cols[0])
    grp_col = next((c for c in cols if c != id_col and all(str(r[c]).startswith("G") for r in rows[:20])), None)
    return [(norm(r[id_col]), r[grp_col] if grp_col else None) for r in rows]


def group_map(path):
    if not os.path.exists(path):
        return {}
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cols = list(rows[0].keys()) if rows else []
    gcol = next((c for c in cols if all(str(r[c]).startswith("G") for r in rows[:20])), None)
    icol = next((c for c in cols if c != gcol), None)
    norm = lambda v: os.path.splitext(os.path.basename(str(v)))[0]
    return {norm(r[icol]): r[gcol] for r in rows} if gcol and icol else {}


BAND_WORDS = ("二極體", "電池串")


def cmd_cv(a):
    ids = read_ids(a.ids)
    gmap = group_map(a.groups)
    feats = collections.defaultdict(list)  # (組別, 類型) → [特徵]
    for sid, grp in ids:
        grp = grp or gmap.get(sid, "?")
        lp = os.path.join(a.train_root, "IR", "label", sid + ".json")
        if not os.path.exists(lp):
            continue
        shapes = [s for s in json.load(open(lp, encoding="utf-8"))["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        if not shapes:
            continue
        g = read_gray(os.path.join(a.train_root, "IR", "image", sid + ".jpg"))
        for s, f in zip(shapes, features(g, [s["points"] for s in shapes])):
            if s["label"] == "solar_panel":
                kind = "panel"
            else:
                kind = "hotspot 亮帶型" if any(w in (s.get("description") or s.get("reason") or "") for w in BAND_WORDS) else "hotspot 其他"
            feats[(grp, kind)].append(f)
    if not feats:
        raise SystemExit("沒有讀到任何標註")
    print("=== 各組特徵中位數（contrast_z／coverage／single）與目前門檻（cz %.1f、cov %.2f、single %.2f）的通過率 ===" % (a.cz, a.cov, a.single))
    for (grp, kind), fs in sorted(feats.items()):
        v = lambda k: np.median([f[k] for f in fs])
        print("  %-6s %-14s %6d 個｜%.2f／%.2f／%.2f｜通過 %5.1f%%" % (
            grp, kind, len(fs), v("contrast_z"), v("coverage"), v("single"), 100 * np.mean([is_band(f, a) for f in fs])))
    print("\n=== 門檻掃描：亮帶型 hotspot 抓到幾個 vs panel 誤報幾個 ===")
    band = [f for (g, k), fs in feats.items() if k == "hotspot 亮帶型" for f in fs]
    panel = [f for (g, k), fs in feats.items() if k == "panel" for f in fs]
    other = [f for (g, k), fs in feats.items() if k == "hotspot 其他" for f in fs]
    print("  亮帶型 hotspot %d 個、其他 hotspot %d 個、panel %d 個（reason 含「%s」算亮帶型）" % (len(band), len(other), len(panel), "／".join(BAND_WORDS)))
    if not band:
        print("  注意：沒有任何 hotspot 被判成亮帶型。標註的成因可能不在 description／reason 欄位，"
              "或這批影像沒有 G03；可改用含 G03 的 --ids（例如本地驗證組）")
    for cz in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        for cov in (0.5, 0.7, 0.85):
            t = types.SimpleNamespace(cz=cz, cov=cov, single=a.single)
            nb = sum(is_band(f, t) for f in band)
            npn = sum(is_band(f, t) for f in panel)
            no = sum(is_band(f, t) for f in other)
            print("  cz %.1f cov %.2f：亮帶型 %3d/%d（%.0f%%）｜其他 hotspot %3d｜panel 誤報 %4d（每千片 %.1f）" % (
                cz, cov, nb, len(band), 100 * nb / max(len(band), 1), no, npn, 1000 * npn / max(len(panel), 1)))
    print("\n選門檻：亮帶型抓到大部分、panel 誤報每千片 < 1 左右。誤報多的組別要特別看（例如 G04 有很多偏熱但沒標的模組）。")


def train_band_reason(train_root):
    c = collections.Counter()
    for p in glob.glob(os.path.join(train_root, "IR", "label", "*.json")):
        for s in json.load(open(p, encoding="utf-8"))["shapes"]:
            r = s.get("description") or s.get("reason") or ""
            if s["label"] == "hotspot" and any(w in r for w in BAND_WORDS):
                c[r.strip()] += 1
    return c.most_common(1)[0][0] if c else "推測為旁路二極體或電池串異常，導致整串電池片溫度升高。"


def cmd_apply(a):
    sub = json.load(open(a.sub, encoding="utf-8"))
    keys = [k for k in sub if "/IR/" in k.replace("\\", "/")]
    sid_of = lambda k: os.path.splitext(os.path.basename(k))[0]
    site = {}
    for k in keys:
        if a.site == "all":
            site[k] = "gray"
        else:
            im = cv2.imdecode(np.fromfile(os.path.join(a.data_root, "test", "IR", "image", os.path.basename(k)), np.uint8), cv2.IMREAD_COLOR)
            site[k] = "color" if is_color(im) else "gray"
    todo = [k for k in keys if a.site == "all" or site[k] == a.site]
    F = {}
    for k in todo:
        objs = sub[k]
        if not objs:
            continue
        g = read_gray(os.path.join(a.img_dir, os.path.basename(k)))
        F[k] = features(g, [o["points"] for o in objs])
    band = {(k, i) for k, fs in F.items() for i, f in enumerate(fs) if is_band(f, a)}

    linked = collections.defaultdict(set)
    if a.need_links > 0:
        import mv_fill as mv
        ids = sorted({sid_of(k) for k in sub})
        color = {s: site.get("test/IR/image/%s.jpg" % s, "gray") == "color" for s in ids}
        margs = types.SimpleNamespace(cache=a.cache, ir_gray=a.img_dir, data_root=a.data_root, eo_pairs="ir")
        H = mv.register("IR", ids, color, margs)
        key = lambda s: "test/IR/image/%s.jpg" % s
        mods = {s: [np.array(o["points"], np.float32) * mv.SCALE["IR"] for o in sub.get(key(s), [])] for s in ids}
        for x, i, y, j in mv.associate(mods, H):
            linked[(key(x), i)].add((key(y), j))
            linked[(key(y), j)].add((key(x), i))

    reason = a.reason or train_band_reason(a.train_root)
    print("新 hotspot 的 reason：%s" % reason)
    flips, st = [], collections.Counter()
    for k, fs in F.items():
        cand = []
        for i, (o, f) in enumerate(zip(sub[k], fs)):
            if o["label"] != "solar_panel" or (k, i) not in band:
                continue
            sup = sum(((y, j) in band) or sub[y][j]["label"] == "hotspot" for y, j in linked.get((k, i), ()))
            if sup < a.need_links:
                st["亮帶但其他影格沒有佐證"] += 1
                continue
            cand.append((f["contrast_z"], i))
        n_hot = sum(o["label"] == "hotspot" for o in sub[k])
        room = max(a.max_per_image - n_hot, 0)
        cand.sort(reverse=True)
        if len(cand) > room:
            st["超過每張上限"] += len(cand) - room
        flips += [(k, i) for _, i in cand[:room]]
    for k, i in flips:
        sub[k][i] = {"label": "hotspot", "points": sub[k][i]["points"], "reason": reason}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("量測 %d 張影像；量到亮帶的 panel／hotspot 框 %d 個" % (len(F), len(band)))
    for k, n in st.items():
        print("  略過：%s %d 個" % (k, n))
    print("solar_panel → hotspot %d 個（%d 張影像）；已寫入 %s" % (len(flips), len({k for k, _ in flips}), a.out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cv", "apply"):
        p = sp.add_parser(name)
        p.add_argument("--cz", type=float, default=3.0, help="最亮子串比另外兩條亮多少（以同張影像模組亮度的離散程度為單位）")
        p.add_argument("--cov", type=float, default=0.7, help="沿長邊有多少比例的位置都比較亮")
        p.add_argument("--single", type=float, default=0.5, help="第二亮的子串高出最暗的比例上限（越小越像只有一條亮帶）")
        p.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    p = sp.choices["cv"]
    p.add_argument("--ids", required=True)
    p.add_argument("--groups", default=os.path.join(ROOT, "data", "train_groups.csv"))
    p = sp.choices["apply"]
    p.add_argument("--sub", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--img-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"), help="灰階 IR（測試集用 ir-norm 的輸出）")
    p.add_argument("--site", choices=["gray", "color", "all"], default="gray", help="只動哪種 IR；all＝不判斷（第二階段 val 用）")
    p.add_argument("--need-links", type=int, default=1, help="要有幾個其他影格也量到亮帶（或已是 hotspot）；0＝不看多影格")
    p.add_argument("--max-per-image", type=int, default=2, help="每張影像 hotspot 總數上限（含原本的）")
    p.add_argument("--reason", default=None, help="新 hotspot 的 reason；預設用 train 裡含「二極體／電池串」最常見的那句")
    p.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    p.add_argument("--cache", default=os.path.join(ROOT, "outputs", "mv_cache"))
    a = ap.parse_args()
    (cmd_cv if a.cmd == "cv" else cmd_apply)(a)


if __name__ == "__main__":
    main()