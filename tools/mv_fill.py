# -*- coding: utf-8 -*-
"""多影格補標籤：同一片實體模組在不同測試影格裡應該是同一個類別，偵測器漏掉的影格從其他影格補回來。

為什麼：
  - 測試影格大量重疊（同一段連續拍攝）：IR 偽彩色 200/200 張、灰階 467/496 張至少能和另一張對位，中位數 11～12 張。
  - train 的標註在不同影格之間幾乎完全一致：同一片模組 hotspot↔hotspot 16,311 對、不一致 67 對（99.6%）；
    crack 也一樣（G04 11,434 對 vs 98）。所以「同一片模組」的標籤可以互相參考。
  - 偵測器在不同影格之間互相矛盾：偽彩色案場被判 hotspot 的模組，在其他看得到它的影格裡中位數只有 46% 也是 hotspot。
  - Public Leaderboard：rs_quad_colorA 0.7059 → 本工具 0.7774（crack 0.551 → 0.825、hotspot 0.270 → 0.303，F1_TEXT 維持 1.0）。

做法（不用任何標註、不訓練；只用測試影像的像素和 submission 本身的框）：
  1. 對位：每張影像抽 SIFT（只看非黑色像素），兩兩比對（比值檢定 0.75）＋ USAC_MAGSAC 單應矩陣，內點 ≥ 25 才算對上。
     IR 用 ir-norm 轉好的灰階；只比同一種 IR（偽彩色對偽彩色、灰階對灰階）。
     EO 和 IR 是同時拍的，預設只試「IR 已經對上」的那些配對（--eo-pairs ir），快很多；--eo-pairs all 試全部。
  2. 配對模組：把 A 的每個框用單應矩陣投到 B，取中心最近的框，距離 ≤ 0.35 × 框邊長、IoU ≥ 0.5 才算同一片；
     一對影格至少要有 3 片模組配上，避免單一錯誤配對。只用直接對上的影格（不做遞移，遞移會把不同模組串在一起）。
  3. 補標籤：solar_panel 框若有 ≥ --min-views 個其他影格配得上，而且其中 ≥ --min-frac 是瑕疵，就改成瑕疵
     （IR → hotspot、EO → crack）。框的形狀不動；reason 用那些影格裡最常見的 reason（同一片模組、同一個成因）。
     只加不刪：新增的配對不會讓某個成因類別失去配對，F1_TEXT 不會歸零（problem.md P13）。
  4. 規則 B（只用在 IR，--ir-conf，預設 0.15）：這張影像上偵測器有信心 ≥ 0.15 的 hotspot 框，而且至少 1 個其他影格判成 hotspot，也補。
     兩個弱證據單獨都不夠（只放低門檻 c020：hotspot 0.3029 → 0.2956），合在一起有效（LB hotspot 0.3029 → 0.3132，多補 125 片）。
     EO 不做規則 B，也不要放寬 EO 的 --eo-min-frac（放到 0.2：crack 0.8254 → 0.8107）。

對位結果存在 --cache（只和影像有關，和 submission 無關），第二次以後幾秒鐘。第一次 CPU 約 15 分鐘（IR 約 10 分鐘、EO 約 3 分鐘）。

    python tools/mv_fill.py --sub outputs/rs_quad_colorA/submission.json --out outputs/rs_quad_colorA_mvfill/submission.json
    # 只做 IR、條件放寬：
    python tools/mv_fill.py --sub ... --out ... --modal IR --ir-min-frac 0.34
"""
import argparse
import collections
import itertools
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import shapely.geometry as sg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_gray import is_color  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANOM = {"IR": "hotspot", "EO": "crack"}
EO_SIZE = (960, 540)  # EO 縮小一半再抽 SIFT（框座標 × 0.5）
SCALE = {"IR": 1.0, "EO": 0.5}
N_FEAT, RATIO, MIN_INL, RANSAC_PX = 3000, 0.75, 25, 3.0
DIST_FRAC, MIN_IOU, MIN_HITS = 0.35, 0.5, 3
RARE_REASON = 50  # 刪框時不動少於這麼多個框的 reason（保護少數成因類別）


def read(path, flag=cv2.IMREAD_GRAYSCALE):
    im = cv2.imdecode(np.fromfile(path, np.uint8), flag)
    if im is None:
        raise IOError(path)
    return im


def stretch(g):
    """每張影像各自把非黑色像素的 p1～p99.5 拉到 0～255（黑色填充保持 0）。"""
    nb = g[g > 20]
    if nb.size < 100:
        return g.copy()
    lo, hi = np.percentile(nb, 1), np.percentile(nb, 99.5)
    s = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    s[g <= 20] = 0
    return s


def image_path(mod, sid, args):
    if mod == "IR":
        return os.path.join(args.ir_gray, sid + ".jpg")
    return os.path.join(args.data_root, "test", "EO", "image", sid + ".jpg")


def register(mod, ids, color, args, ir_pairs=None):
    """回傳 {(a, b): 3×3 單應矩陣（a 的座標 → b）}，a < b。結果存在 cache。"""
    tag = "all" if mod == "IR" else args.eo_pairs
    cache = os.path.join(args.cache, "register_%s_%s.pkl" % (mod, tag))
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            d = pickle.load(f)
        if d["ids"] == ids:
            return d["H"]
        print("[%s] cache 的影像清單不同，重新對位" % mod, flush=True)
    t0 = time.time()
    sift = cv2.SIFT_create(nfeatures=N_FEAT)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    feats = {}
    for sid in ids:
        g = read(image_path(mod, sid, args))
        if mod == "EO":
            g = cv2.resize(g, EO_SIZE, interpolation=cv2.INTER_AREA)
        kp, des = sift.detectAndCompute(stretch(g), (g > 20).astype(np.uint8) * 255)
        feats[sid] = (np.float32([k.pt for k in kp]), des)
    pairs = [(a, b) for a, b in itertools.combinations(ids, 2) if color[a] == color[b]]
    if ir_pairs is not None:
        pairs = [p for p in pairs if p in ir_pairs]
    print("[%s] SIFT 完成 %.0f 秒，比對 %d 對影格" % (mod, time.time() - t0, len(pairs)), flush=True)
    H_of = {}
    for n, (a, b) in enumerate(pairs):
        if n and n % 20000 == 0:
            print("[%s]   %d/%d，%.0f 秒" % (mod, n, len(pairs), time.time() - t0), flush=True)
        pa, da = feats[a]
        pb, db = feats[b]
        if da is None or db is None or len(da) < 10 or len(db) < 10:
            continue
        m = bf.knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < RATIO * x[1].distance]
        if len(good) < MIN_INL:
            continue
        H, inl = cv2.findHomography(pa[[x.queryIdx for x in good]], pb[[x.trainIdx for x in good]], cv2.USAC_MAGSAC, RANSAC_PX)
        if H is None or inl.sum() < MIN_INL:
            continue
        H_of[(a, b)] = H
    os.makedirs(args.cache, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump({"ids": ids, "H": H_of}, f)
    print("[%s] 對上 %d 對影格，%.0f 秒" % (mod, len(H_of), time.time() - t0), flush=True)
    return H_of


def associate(mods, H_of):
    """mods[sid] = [多邊形（已縮放到對位用的座標）]。回傳 [(sid_a, i, sid_b, j)]：同一片模組。"""
    links = []
    for (a, b), H in H_of.items():
        if not mods[a] or not mods[b]:
            continue
        cb = np.array([q.mean(0) for q in mods[b]])
        sb = np.array([np.sqrt(max(sg.Polygon(q).area, 1.0)) for q in mods[b]])
        hits = []
        for i, q in enumerate(mods[a]):
            w = cv2.perspectiveTransform(q[None], H)[0]
            dist = np.linalg.norm(cb - w.mean(0), axis=1)
            j = int(np.argmin(dist))
            if dist[j] > DIST_FRAC * sb[j]:
                continue
            A, B = sg.Polygon(w).buffer(0), sg.Polygon(mods[b][j]).buffer(0)
            u = A.union(B).area
            if u <= 0 or A.intersection(B).area / u < MIN_IOU:
                continue
            hits.append((a, i, b, j))
        if len(hits) >= MIN_HITS:
            links += hits
    return links


def poly_iou(p, q):
    A, B = sg.Polygon(p).buffer(0), sg.Polygon(q).buffer(0)
    u = A.union(B).area
    return A.intersection(B).area / u if u > 0 else 0.0


def cls_score(cls, key, sid, i, linked):
    """模組分類器機率（tools/module_cls_ext.py score 的輸出）；linked 非空時取本影格＋配上影格的平均。沒有分數回傳 -1。"""
    v = [cls.get(key(s), [])[j] for s, j in [(sid, i)] + list(linked) if j < len(cls.get(key(s), []))]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else -1.0


def fill(sub, mod, ids, color, H_of, min_views, min_frac, frames, st, dets=None, conf_thr=0.0,
         cls=None, cls_thr=0.0, cls_mv=False, cls_solo=0.0, cls_drop=0.0, cls_drop_nolink=0.0,
         cls_frames="all", drop_frames=None, nolink_frames=None):
    """規則 A：≥ min_views 個其他影格配得上、其中 ≥ min_frac 是瑕疵。
    規則 B（conf_thr > 0 且給了 dets）：這張影像上偵測器有 ≥ conf_thr 的瑕疵框（IoU ≥ 0.5），而且 ≥ 1 個其他影格是瑕疵。
    規則 C（cls_thr > 0 且給了 cls）：模組分類器機率 ≥ cls_thr，而且 ≥ 1 個其他影格是瑕疵；
      cls_mv 時改用「這片模組在本影格與所有配上的影格」的機率平均。
    規則 D（cls_solo > 0）：只靠分類器，本影格＋配上影格的平均機率 ≥ cls_solo 就補，不需要其他影格是瑕疵；
      reason 用同張影像最常見的瑕疵 reason，沒有就用同類影像（偽彩色／灰階）最常見的。
    刪除（cls_drop > 0）：瑕疵框有 ≥ 2 個其他影格配得上、其中沒有任何一個是瑕疵（補完之後再確認），而且分類器機率 < cls_drop → 改回 solar_panel。
    刪除（cls_drop_nolink > 0）：瑕疵框沒有任何其他影格配得上（沒有多影格佐證），而且分類器機率 < cls_drop_nolink → 改回 solar_panel。
    刪除時保護少數成因：reason 在整份 submission 裡少於 RARE_REASON 個框就不刪，避免某個成因類別失去所有配對（F1_TEXT 歸零，problem.md P13）。
    cls_frames：規則 C、D 只用在哪種 IR；drop_frames：cls_drop 刪除用在哪種 IR（預設同 cls_frames）；
    nolink_frames：cls_drop_nolink 刪除用在哪種 IR（預設同 drop_frames）。
    全部規則都只看補標籤之前的標籤。"""
    anom = ANOM[mod]
    key = lambda sid: "test/%s/image/%s.jpg" % (mod, sid)
    mods = {sid: [np.array(o["points"], np.float32) * SCALE[mod] for o in sub[key(sid)]] for sid in ids}
    nb = collections.defaultdict(set)
    for a, i, b, j in associate(mods, H_of):
        nb[(a, i)].add((b, j))
        nb[(b, j)].add((a, i))
    is_anom = lambda m: sub[key(m[0])][m[1]]["label"] == anom
    flips, drops = [], []  # 先全部判斷完再改，結果不受處理順序影響
    drop_frames = drop_frames or cls_frames
    nolink_frames = nolink_frames or drop_frames
    in_scope = lambda sid, fr: fr == "all" or color[sid] == (fr == "color")
    n_reason = collections.Counter(o.get("reason") for sid in ids for o in sub[key(sid)] if o["label"] == anom)
    site_reason = {}
    for c in (True, False):
        rs = [o.get("reason") for sid in ids if color[sid] == c for o in sub[key(sid)] if o["label"] == anom and o.get("reason")]
        site_reason[c] = collections.Counter(rs).most_common(1)[0][0] if rs else None
    for sid in ids:
        if frames != "all" and color[sid] != (frames == "color"):
            continue
        low = [d["points"] for d in (dets or {}).get(key(sid), {}).get("objects", [])
               if conf_thr > 0 and d["label"] == anom and d["conf"] >= conf_thr]
        for i, o in enumerate(sub[key(sid)]):
            L = sorted(nb.get((sid, i), ()))
            hit = [m for m in L if is_anom(m)]
            if o["label"] == anom:
                if not cls or n_reason[o.get("reason")] < RARE_REASON:
                    continue
                p = cls_score(cls, key, sid, i, [])
                if cls_drop > 0 and in_scope(sid, drop_frames) and len(L) >= 2 and not hit and 0 <= p < cls_drop:
                    drops.append((sid, i, L, "其他影格都不是"))
                elif cls_drop_nolink > 0 and in_scope(sid, nolink_frames) and not L and 0 <= p < cls_drop_nolink:
                    drops.append((sid, i, L, "沒有其他影格佐證"))
                continue
            if o["label"] != "solar_panel":
                continue
            if not hit:  # 規則 D 只有分類器一個證據，一律取本影格＋配上影格的平均，比單張穩
                if cls and cls_solo > 0 and in_scope(sid, cls_frames) and cls_score(cls, key, sid, i, L) >= cls_solo:
                    rs = [x.get("reason") for x in sub[key(sid)] if x["label"] == anom and x.get("reason")]
                    reason = collections.Counter(rs).most_common(1)[0][0] if rs else site_reason[color[sid]]
                    if reason:
                        flips.append((sid, i, reason, "D"))
                continue
            if len(L) >= min_views and len(hit) / len(L) >= min_frac:
                rule = "A"
            elif low and max(poly_iou(o["points"], q) for q in low) >= 0.5:
                rule = "B"
            elif cls and cls_thr > 0 and in_scope(sid, cls_frames) and cls_score(cls, key, sid, i, L if cls_mv else []) >= cls_thr:
                rule = "C"
            elif cls and cls_solo > 0 and in_scope(sid, cls_frames) and cls_score(cls, key, sid, i, L) >= cls_solo:
                rule = "D"
            else:
                continue
            reason = collections.Counter(sub[key(m[0])][m[1]].get("reason") for m in hit).most_common(1)[0][0]
            flips.append((sid, i, reason, rule))
    for sid, i, reason, rule in flips:
        o = sub[key(sid)][i]
        o["label"] = anom
        o["reason"] = reason
        st["%s solar_panel → %s（規則 %s，%s）" % (mod, anom, rule, "偽彩色" if color[sid] else "灰階")] += 1
    for sid, i, L, why in drops:  # 補完之後再確認一次：配上的影格如果被補成瑕疵，就不刪
        if any(is_anom(m) for m in L):
            continue
        o = sub[key(sid)][i]
        sub[key(sid)][i] = {"label": "solar_panel", "points": o["points"]}
        st["%s %s → solar_panel（刪除：%s、分類器也低，%s）" % (mod, anom, why, "偽彩色" if color[sid] else "灰階")] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modal", default="IR,EO", help="IR、EO 或 IR,EO")
    ap.add_argument("--ir-min-views", type=int, default=2)
    ap.add_argument("--ir-min-frac", type=float, default=0.5)
    ap.add_argument("--eo-min-views", type=int, default=2)
    ap.add_argument("--eo-min-frac", type=float, default=0.5)
    ap.add_argument("--ir-conf", type=float, default=0.15,
                    help="規則 B：這張有 ≥ 此信心的 hotspot 偵測框、且 ≥1 個其他影格是 hotspot 也補（0 = 關閉）")
    ap.add_argument("--dets", default=os.path.join(ROOT, "outputs", "mix", "detections.json"),
                    help="規則 B 用的偵測結果（pipeline.py dets 的輸出，hotspot 保留到 0.15）")
    ap.add_argument("--cls-scores", default=None,
                    help="規則 C：tools/module_cls_ext.py score 的輸出（每個 IR 模組框的分類器機率）；必須是對同一份 --sub 算的")
    ap.add_argument("--cls-thr", type=float, default=0.0, help="規則 C 的機率門檻（0 = 關閉）")
    ap.add_argument("--cls-mv", action="store_true", help="規則 C 用本影格＋配上影格的機率平均，而不是只看本影格")
    ap.add_argument("--cls-frames", choices=["all", "color", "gray"], default="all",
                    help="規則 C／D／刪除只用在偽彩色／灰階 IR（規則 A、B 不受影響）")
    ap.add_argument("--cls-solo", type=float, default=0.0, help="規則 D：只靠分類器機率 ≥ 此值就補（0 = 關閉）")
    ap.add_argument("--cls-drop", type=float, default=0.0,
                    help="刪除：hotspot 有 ≥2 個其他影格配上且都不是 hotspot、分類器機率 < 此值 → solar_panel（0 = 關閉）")
    ap.add_argument("--cls-drop-nolink", type=float, default=0.0,
                    help="刪除：hotspot 沒有任何其他影格配得上、分類器機率 < 此值 → solar_panel（0 = 關閉）")
    ap.add_argument("--drop-frames", choices=["all", "color", "gray"], default=None, help="--cls-drop 刪除只用在哪種 IR（預設同 --cls-frames）")
    ap.add_argument("--nolink-frames", choices=["all", "color", "gray"], default=None,
                    help="--cls-drop-nolink 刪除只用在哪種 IR（預設同 --drop-frames）")
    ap.add_argument("--frames", choices=["all", "color", "gray"], default="all", help="只補偽彩色／灰階 IR 案場的影像（EO 依同編號的 IR 判斷）")
    ap.add_argument("--eo-pairs", choices=["ir", "all"], default="ir", help="EO 只試 IR 已對上的影格配對（預設），或全部")
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--ir-gray", default=os.path.join(ROOT, "outputs", "test_IR_gray"), help="ir-norm 的輸出（灰階 IR）")
    ap.add_argument("--cache", default=os.path.join(ROOT, "outputs", "mv_cache"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    ids = sorted({os.path.splitext(os.path.basename(k))[0] for k in sub})
    color = {sid: is_color(read(os.path.join(args.data_root, "test", "IR", "image", sid + ".jpg"), cv2.IMREAD_COLOR)) for sid in ids}
    print("影像 %d 張（偽彩色 IR %d 張）" % (len(ids), sum(color.values())), flush=True)

    modal = [m.strip().upper() for m in args.modal.split(",") if m.strip()]
    st = collections.Counter()
    H_ir = None
    if "IR" in modal or ("EO" in modal and args.eo_pairs == "ir"):
        H_ir = register("IR", ids, color, args)
    if "IR" in modal:
        dets = None
        if args.ir_conf > 0:
            with open(args.dets, encoding="utf-8") as f:
                dets = json.load(f)
        cls = None
        if args.cls_scores and (args.cls_thr > 0 or args.cls_solo > 0 or args.cls_drop > 0 or args.cls_drop_nolink > 0):
            with open(args.cls_scores, encoding="utf-8") as f:
                cls = json.load(f)
            for k, v in cls.items():
                if k not in sub or len(v) != len(sub[k]):
                    raise SystemExit("--cls-scores 和 --sub 的物件對不上（%s）；用同一份 submission 重跑 score" % k)
        fill(sub, "IR", ids, color, H_ir, args.ir_min_views, args.ir_min_frac, args.frames, st, dets, args.ir_conf,
             cls, args.cls_thr, args.cls_mv, args.cls_solo, args.cls_drop, args.cls_drop_nolink, args.cls_frames, args.drop_frames, args.nolink_frames)
    if "EO" in modal:
        H_eo = register("EO", ids, color, args, ir_pairs=set(H_ir) if args.eo_pairs == "ir" else None)
        fill(sub, "EO", ids, color, H_eo, args.eo_min_views, args.eo_min_frac, args.frames, st)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in sorted(st.items()):
        print("%5d  %s" % (n, k))
    tot = collections.Counter(o["label"] for v in sub.values() for o in v)
    print("之後：", dict(tot))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
