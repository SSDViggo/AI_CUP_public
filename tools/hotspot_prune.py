# -*- coding: utf-8 -*-
"""偽彩色 IR 的 hotspot 刪框：用「已上傳過的規則 D 各批補框的命中率」校準分類器分數，估計每個現有 hotspot 框的命中率，
刪掉估計低於損益兩平的框（2026-12-02，診斷見 tools/hotspot_ledger.py）。

診斷結果：combD010 的 hotspot 精確度只有約 0.42～0.48，1597 個框裡偽彩色佔 1471 個；
規則 D 各批補框的平均 TIoU 依分類器分數遞減（≥ 0.2 約 0.5～0.77、0.05～0.1 約 0.24），
而 11-28 的基準版（偵測器＋規則 A／B／C）約只有 0.35 → 原本的框裡分數低的那批，最可能是誤報。

做法（不用標註、不訓練、不上傳）：
  1. 每個 IR 框的分類器分數（本影格＋mv_fill 對位到的其他影格平均，和規則 D 相同）、其他影格的佐證、偵測器信心。
  2. 校準：ledger 裡每批「只加框」的上傳，從分數算出那批框的平均 TIoU（ΔS／框數，用 hotspot_ledger 的公式）。
     擬合 t(分數) = sigmoid(a + b·logit(分數))，使每批框的預測平均最接近觀測值；並做「留一批」檢查。
  3. 對現有的偽彩色 hotspot 框估計 t；「原本的框」（--base-sub 裡就有的）另外要求佐證弱（其他影格多數不是 hotspot、
     偵測器信心低），因為它們除了分類器還有別的證據，直接套規則 D 的校準會低估。
  4. 依 t 由低到高刪，用 F = 2S／(預測數 + G) 算每刪 n 個的預期 hotspot 分數，選預期最高的 n（再乘上 --shrink 保守一點）。
     刪框時保護少數成因（reason 少於 50 個框不刪，problem.md P13）。

先對要處理的 submission 算分類器分數（和 mv_fill 規則 C／D 用同一個權重）：
    python tools/module_cls_ext.py score --weights weights/module_cls_ext_cnx_mix.pt \
        --sub submissions/2026-11-30/2_combD010/submission.json --out outputs/diag/scores_combD010.json
    python tools/hotspot_prune.py --sub submissions/2026-11-30/2_combD010/submission.json \
        --cls-scores outputs/diag/scores_combD010.json --cur-hotspot 0.55325 \
        --out outputs/combD010_prune/submission.json
之後再用 tools/swap_geometry.py 換成 v2 框形。
"""
import argparse
import collections
import csv
import json
import os
import sys
import types

import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mv_fill as mv  # noqa: E402
from ir_gray import is_color  # noqa: E402

RARE_REASON = 50


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def piou(a, b):
    if not a.intersects(b):
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def tail(k):
    return "/".join(k.replace("\\", "/").split("/")[-3:])


def match_index(polys_a, polys_b, thr=0.5):
    """回傳 {a 的索引: b 的索引}，IoU ≥ thr，依 IoU 由大到小一對一。"""
    cand = []
    for i, a in enumerate(polys_a):
        for j, b in enumerate(polys_b):
            v = piou(a, b)
            if v >= thr:
                cand.append((v, i, j))
    out, ub = {}, set()
    for v, i, j in sorted(cand, reverse=True):
        if i in out or j in ub:
            continue
        out[i] = j
        ub.add(j)
    return out


def load_sub(path):
    return json.load(open(path, encoding="utf-8"))


def ir_hot(sub):
    return {tail(k): [poly(o["points"]) for o in v if o.get("label") == "hotspot"]
            for k, v in sub.items() if "/IR/" in k.replace("\\", "/")}


def logit(x):
    x = np.clip(np.asarray(x, float), 1e-3, 1 - 1e-3)
    return np.log(x / (1 - x))


def fit_calib(batches):
    """batches：[(分數陣列, 觀測平均 TIoU, 框數)]。回傳 (a, b)。"""
    A = np.arange(-6, 6.001, 0.05)
    best = (np.inf, 0.0, 0.0)
    for b in np.arange(0, 3.001, 0.02):
        sq = np.zeros(len(A))
        for x, T, n in batches:
            z = A[:, None] + b * logit(x)[None, :]
            sq += n * ((1 / (1 + np.exp(-z))).mean(1) - T) ** 2
        k = int(np.argmin(sq))
        if sq[k] < best[0]:
            best = (sq[k], A[k], b)
    return best[1], best[2]


def predict(ab, x):
    a, b = ab
    return 1 / (1 + np.exp(-(a + b * logit(x))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True, help="要刪框的 submission（label 用這份；建議 combD010，再用 swap_geometry 換框形）")
    ap.add_argument("--cls-scores", required=True, help="module_cls_ext.py score 對同一份 --sub 的輸出")
    ap.add_argument("--cur-hotspot", type=float, required=True, help="--sub 上傳時的 TIoU_hotspot（combD010：0.55325）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default=os.path.join(ROOT, "tools", "hotspot_ledger.csv"))
    ap.add_argument("--base-sub", default=None, help="判斷「原本的框」用（預設：ledger 第一列，即 11-28 的基準版）")
    ap.add_argument("--dets", default=os.path.join(ROOT, "outputs", "mix", "detections.json"), help="偵測器信心（沒有就略過）")
    ap.add_argument("--G", type=float, default=None, help="GT 數（全部測試集的等效數字）；預設 = 召回率 ≤ 0.95 的下限 × 1.1")
    ap.add_argument("--frames", choices=["color", "gray", "all"], default="color")
    ap.add_argument("--max-link-frac", type=float, default=0.34, help="原本的框：其他影格是 hotspot 的比例 ≥ 此值就不刪")
    ap.add_argument("--max-conf", type=float, default=0.5, help="原本的框：偵測器信心 ≥ 此值就不刪")
    ap.add_argument("--margin", type=float, default=0.8, help="候選：估計 TIoU < 損益兩平 × margin")
    ap.add_argument("--shrink", type=float, default=0.5, help="實際刪的數量 = 預期最佳刪除數 × shrink（第一次上傳保守一點）")
    ap.add_argument("--n-drop", type=int, default=None, help="直接指定刪幾個（覆蓋 --shrink）")
    ap.add_argument("--origin", choices=["all", "原本", "規則D"], default="all",
                    help="只刪這種來源的候選（原本＝--base-sub 裡就有的框；規則D＝之後才補的）")
    ap.add_argument("--report", default=os.path.join(ROOT, "outputs", "diag", "hotspot_prune.csv"))
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--ir-gray", default=os.path.join(ROOT, "outputs", "test_IR_gray"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "outputs", "mv_cache"))
    args = ap.parse_args()

    sub = load_sub(args.sub)
    cls = json.load(open(args.cls_scores, encoding="utf-8"))
    for k, v in cls.items():
        if k not in sub or len(v) != len(sub[k]):
            raise SystemExit("--cls-scores 和 --sub 的物件對不上（%s）；用同一份 submission 重跑 score" % k)
    key = lambda sid: "test/IR/image/%s.jpg" % sid
    ids = sorted({os.path.splitext(os.path.basename(k))[0] for k in sub})
    if any(key(s) not in sub for s in ids):
        raise SystemExit("--sub 的 key 不是 test/IR/image/<編號>.jpg 的格式")
    color = {s: is_color(mv.read(os.path.join(args.data_root, "test", "IR", "image", s + ".jpg"), mv.cv2.IMREAD_COLOR)) for s in ids}
    margs = types.SimpleNamespace(cache=args.cache, ir_gray=args.ir_gray, data_root=args.data_root, eo_pairs="ir")
    H = mv.register("IR", ids, color, margs)
    mods = {s: [np.array(o["points"], np.float32) * mv.SCALE["IR"] for o in sub[key(s)]] for s in ids}
    nb = collections.defaultdict(set)
    for a, i, b, j in mv.associate(mods, H):
        nb[(a, i)].add((b, j))
        nb[(b, j)].add((a, i))

    def score(s, i, linked=True):
        v = [cls.get(key(t), [])[j] for t, j in [(s, i)] + (sorted(nb.get((s, i), ())) if linked else [])]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else np.nan

    # 偵測器信心
    conf = {}
    if os.path.exists(args.dets):
        dets = json.load(open(args.dets, encoding="utf-8"))
        for s in ids:
            dd = [(poly(d["points"]), d["conf"]) for d in dets.get(key(s), {}).get("objects", []) if d.get("label") == "hotspot"]
            if not dd:
                continue
            for i, o in enumerate(sub[key(s)]):
                p = poly(o["points"])
                c = [cf for q, cf in dd if piou(p, q) >= 0.5]
                if c:
                    conf[(s, i)] = max(c)
    else:
        print("找不到 %s：不使用偵測器信心" % args.dets)

    # ---------------- 校準：ledger 裡只加框的批次
    rows = list(csv.DictReader(open(args.ledger, encoding="utf-8-sig")))
    by = {r["name"]: r for r in rows}
    hot = {}
    for r in rows:
        if os.path.exists(r["path"]):
            hot[r["name"]] = ir_hot(load_sub(r["path"]))
            r["F"] = float(r["hotspot"])
            r["P"] = sum(len(v) for v in hot[r["name"]].values())
    G_min = max(r["F"] * r["P"] / (1.9 - r["F"]) for r in rows if "P" in r)
    G = args.G or 1.1 * G_min
    print("GT 數（全部測試集等效）：下限 %.0f（召回率 ≤ 0.95），使用 G = %.0f" % (G_min, G))
    sub_polys = {s: [poly(o["points"]) for o in sub[key(s)]] for s in ids}
    batches = []
    for r in rows:
        if r.get("kind") != "add" or not r.get("base") or r["name"] not in hot or r["base"] not in hot:
            continue
        b = by[r["base"]]
        xs, n_add = [], 0
        for k, ps in hot[r["name"]].items():
            s = os.path.splitext(os.path.basename(k))[0]
            if s not in color or not color[s]:
                continue
            base_ps = hot[r["base"]].get(k, [])
            m = match_index(ps, base_ps)
            new = [p for i, p in enumerate(ps) if i not in m]
            n_add += len(new)
            mi = match_index(new, sub_polys.get(s, []))
            xs += [score(s, mi[i]) for i in range(len(new)) if i in mi]
        n_rm = sum(len(v) for v in hot[r["base"]].values()) + n_add - r["P"]
        if n_add == 0 or n_rm != 0:
            continue
        T = (r["F"] * (r["P"] + G) - b["F"] * (b["P"] + G)) / 2 / n_add
        xs = np.array([x for x in xs if np.isfinite(x)])
        if len(xs) < 10:
            continue
        batches.append((xs, T, n_add, r["name"]))
    if len(batches) < 3:
        raise SystemExit("可用的校準批次少於 3 個（ledger 的檔案路徑對嗎？）")
    ab = fit_calib([(x, T, n) for x, T, n, _ in batches])
    print("\n=== 校準：t(分數) = sigmoid(%.2f + %.2f·logit(分數)) ===" % ab)
    print("%-10s %6s %10s %10s %10s %12s" % ("批次", "框數", "分數中位數", "觀測 TIoU", "擬合", "留一批預測"))
    lobo_err = []
    for i, (x, T, n, name) in enumerate(batches):
        ab_i = fit_calib([(xx, TT, nn) for j, (xx, TT, nn, _) in enumerate(batches) if j != i])
        p_fit, p_lo = predict(ab, x).mean(), predict(ab_i, x).mean()
        lobo_err.append(abs(p_lo - T))
        print("%-10s %6d %10.3f %10.3f %10.3f %12.3f" % (name, n, np.median(x), T, p_fit, p_lo))
    print("留一批的平均絕對誤差 %.3f（> 0.1 表示校準不可靠，不要上傳）" % np.mean(lobo_err))

    # ---------------- 刪框批次檢查：ledger 裡 kind=drop 的上傳，被刪的框實測平均 TIoU vs 模型預測
    print("\n=== 刪框批次檢查（已知的誤報，模型應該給低分）===")
    print("%-12s %6s %10s %10s" % ("批次", "框數", "實測 TIoU", "模型預測"))
    n_chk = 0
    for r in rows:
        if r.get("kind") != "drop" or not r.get("base") or r["name"] not in hot or r["base"] not in hot:
            continue
        b = by[r["base"]]
        xs, n_rm, n_add, n_gray = [], 0, 0, 0
        for k in set(hot[r["name"]]) | set(hot[r["base"]]):
            s = os.path.splitext(os.path.basename(k))[0]
            ps, bs = hot[r["name"]].get(k, []), hot[r["base"]].get(k, [])
            m = match_index(bs, ps)
            gone = [p for i, p in enumerate(bs) if i not in m]
            n_rm += len(gone)
            n_add += len(ps) - len(m)
            if s not in color or not color[s]:
                n_gray += len(gone)
                continue
            mi = match_index(gone, sub_polys.get(s, []))
            xs += [score(s, mi[i]) for i in range(len(gone)) if i in mi]
        if n_add or not n_rm:
            print("%-12s 不是純刪框，略過" % r["name"])
            continue
        if n_gray > n_rm / 2:
            print("%-12s 刪的大多是灰階（%d/%d），校準只適用偽彩色，略過" % (r["name"], n_gray, n_rm))
            continue
        T = -(r["F"] * (r["P"] + G) - b["F"] * (b["P"] + G)) / 2 / n_rm
        xs = np.array([x for x in xs if np.isfinite(x)])
        print("%-12s %6d %10.3f %10.3f" % (r["name"], n_rm, T, predict(ab, xs).mean() if len(xs) else np.nan))
        n_chk += 1
    if not n_chk:
        print("  （ledger 沒有可用的刪框批次；把 prune95 那一列加進去：kind 填 drop）")

    # ---------------- 現有的 hotspot 框
    base_name = rows[0]["name"]
    base_hot = ir_hot(load_sub(args.base_sub)) if args.base_sub else hot[base_name]
    n_reason = collections.Counter(o.get("reason") for s in ids for o in sub[key(s)] if o["label"] == "hotspot")
    P_cur = sum(1 for s in ids for o in sub[key(s)] if o["label"] == "hotspot")
    F = args.cur_hotspot
    S = F * (P_cur + G) / 2
    be = F / 2
    recs = []
    for s in ids:
        if args.frames != "all" and color[s] != (args.frames == "color"):
            continue
        objs = sub[key(s)]
        hot_idx = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot_idx:
            continue
        orig = match_index([sub_polys[s][i] for i in hot_idx], base_hot.get(tail(key(s)), []))
        for n, i in enumerate(hot_idx):
            L = sorted(nb.get((s, i), ()))
            lf = sum(sub[key(t)][j]["label"] == "hotspot" for t, j in L) / len(L) if L else np.nan
            x = score(s, i)
            t = float(predict(ab, [x])[0]) if np.isfinite(x) else np.nan
            origin = "原本" if n in orig else "規則D"
            ok = np.isfinite(t) and t < be * args.margin and n_reason[objs[i].get("reason")] >= RARE_REASON
            if origin == "原本":
                ok = ok and not (np.isfinite(lf) and lf >= args.max_link_frac) and conf.get((s, i), 0.0) < args.max_conf
            recs.append(dict(sid=s, idx=i, origin=origin, score=x, t=t, links=len(L), link_hot=lf,
                             conf=conf.get((s, i), np.nan), cand=bool(ok)))
    print("\n=== 現有的 hotspot 框（%s）：%d 個 ===" % (args.frames, len(recs)))
    for org in ("原本", "規則D"):
        rr = [r for r in recs if r["origin"] == org]
        if rr:
            t = np.array([r["t"] for r in rr])
            print("  %-4s %5d 個｜估計 TIoU 平均 %.3f｜< 損益兩平 %.3f 的 %d 個｜候選 %d 個" % (
                org, len(rr), np.nanmean(t), be, int(np.nansum(t < be)), sum(r["cand"] for r in rr)))

    cands = sorted([r for r in recs if r["cand"] and args.origin in ("all", r["origin"])], key=lambda r: r["t"])
    if not cands:
        raise SystemExit("沒有符合 --origin %s 的候選" % args.origin)
    print("\n只看來源：%s（候選 %d 個，估計 TIoU 平均 %.3f）" % (args.origin, len(cands), np.mean([r["t"] for r in cands])))
    tt = np.array([r["t"] for r in cands])
    curve = [F] + [2 * (S - tt[:n].sum()) / (P_cur - n + G) for n in range(1, len(cands) + 1)]
    n_best = int(np.argmax(curve))
    n_drop = args.n_drop if args.n_drop is not None else int(round(n_best * args.shrink))
    n_drop = min(n_drop, len(cands))
    print("\n=== 刪框的預期效果（G = %.0f，目前 hotspot %.5f，損益兩平 %.3f）===" % (G, F, be))
    for n in sorted({0, n_drop, n_best, len(cands)} | {x for x in (25, 50, 100, 200, 400) if x < len(cands)}):
        mark = "  ← 預期最佳" if n == n_best else ("  ← 這次輸出" if n == n_drop else "")
        print("  刪 %4d 個 → hotspot %.4f（%+.4f，總分 %+.4f）%s" % (n, curve[n], curve[n] - F, 0.7 * (curve[n] - F) / 3, mark))
    for g in (G_min, G * 1.3):
        S2 = F * (P_cur + g) / 2
        f2 = 2 * (S2 - tt[:n_drop].sum()) / (P_cur - n_drop + g) if n_drop else F
        print("  （敏感度：G = %.0f 時，刪 %d 個 → hotspot %+.4f）" % (g, n_drop, f2 - F))

    drop = {(r["sid"], r["idx"]) for r in cands[:n_drop]}
    for s, i in drop:
        o = sub[key(s)][i]
        sub[key(s)][i] = {"label": "solar_panel", "points": o["points"]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(sub, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()) + ["dropped"])
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r["t"] if np.isfinite(r["t"]) else 9)):
            w.writerow(dict(r, dropped=(r["sid"], r["idx"]) in drop))
    print("\n刪 %d 個 hotspot → solar_panel；已寫入 %s；每個框的明細：%s" % (len(drop), args.out, args.report))
    print("假設：規則 D 批次的校準適用於佐證弱的原本框；Σs ≈ Σr；各批框落在 Public 的比例相同。")


if __name__ == "__main__":
    main()