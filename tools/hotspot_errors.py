# -*- coding: utf-8 -*-
"""hotspot 錯誤分類（有 GT 的資料：第二階段 val、本地驗證組），並估計「修好每一類」各能加多少分。

GT 分四類（只看 IR 影像）：
  對到       有 hotspot 預測 IoU ≥ 0.5
  定位差     有 hotspot 預測碰到它，但 IoU < 0.5
  標錯類別   有 solar_panel 預測 IoU ≥ 0.5（框在、label 錯）→ mv_fill／分類器改得回來
  沒有框     連 panel 框都沒有 → 只有偵測器能救
hotspot 預測分四類：
  正確       對到某個 GT（IoU ≥ 0.5）
  整張沒有   這張影像根本沒有 hotspot GT（判斷「有沒有」錯）
  選錯模組   這張有 hotspot GT，但框在別片模組上（判斷「哪一片」錯）
  定位差     碰到 GT 但 IoU < 0.5
接著用 local_eval/scoring.py 的官方算法重算 hotspot F1_TIoU，模擬「這一類全部修好」的分數上限。

    python tools/hotspot_errors.py --pred outputs/s2/quad_v2/submission.json --ids stage2_deliver/stage2_val_release/val.csv
    python tools/hotspot_errors.py --pred outputs/val_split/submission.json --ids local_eval/splits/val_ids.txt
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "local_eval"))
from scoring import ClassImage, f1, to_poly  # noqa: E402


def read_ids(path):
    """回傳 [(編號, 組別或 None)]。csv 自動找編號欄與組別欄（值以 G 開頭的那欄）。"""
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
    if not rows:
        return {}
    cols = list(rows[0].keys())
    gcol = next((c for c in cols if all(str(r[c]).startswith("G") for r in rows[:20])), None)
    icol = next((c for c in cols if c != gcol), None)
    if not gcol or not icol:
        return {}
    norm = lambda v: os.path.splitext(os.path.basename(str(v)))[0]
    return {norm(r[icol]): r[gcol] for r in rows}


def iou(a, b):
    if a is None or b is None or not a.intersects(b):
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ids", required=True, help="val.csv（第二階段）或 val_ids.txt（本地驗證組）")
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--groups", default=os.path.join(ROOT, "data", "train_groups.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "diag", "hotspot_errors.json"))
    args = ap.parse_args()

    sub = json.load(open(args.pred, encoding="utf-8"))
    pred_by = {}
    for k, objs in sub.items():
        t = k.replace("\\", "/").split("/")
        if len(t) >= 3 and t[-3] == "IR":
            pred_by[os.path.splitext(t[-1])[0]] = objs
    ids = read_ids(args.ids)
    gmap = group_map(args.groups)

    gt_cls, fp_cls = collections.Counter(), collections.Counter()
    by_grp = collections.defaultdict(collections.Counter)
    img_conf = collections.Counter()
    tiou_ok = []
    scen = collections.defaultdict(lambda: np.zeros(4))  # 情境 → (Σr, GT 數, Σs, 預測數)
    n_missing = 0
    for sid, grp in ids:
        grp = grp or gmap.get(sid, "?")
        lp = os.path.join(args.train_root, "IR", "label", sid + ".json")
        if not os.path.exists(lp):
            continue
        shapes = json.load(open(lp, encoding="utf-8"))["shapes"]
        G = [to_poly(s["points"]) for s in shapes if s["label"] == "hotspot"]
        G = [g for g in G if g is not None]
        objs = pred_by.get(sid)
        if objs is None:
            n_missing += 1
            objs = []
        PH = [to_poly(o["points"]) for o in objs if o["label"] == "hotspot"]
        PP = [to_poly(o["points"]) for o in objs if o["label"] == "solar_panel"]
        img_conf[("有" if G else "沒有", "有" if PH else "沒有")] += 1

        M = np.array([[iou(g, p) for p in PH] for g in G]) if G and PH else np.zeros((len(G), len(PH)))
        relabel = []
        for gi, g in enumerate(G):
            best = M[gi].max() if PH else 0.0
            if best >= 0.5:
                c = "對到"
            elif best > 0:
                c = "定位差"
            else:
                pp = [(iou(g, p), j) for j, p in enumerate(PP)]
                pp = [x for x in pp if x[0] >= 0.5]
                if pp:
                    c = "標錯類別"
                    relabel.append(PP[max(pp)[1]])
                else:
                    c = "沒有框"
            gt_cls[c] += 1
            by_grp[grp]["GT " + c] += 1
        fp_kind = []
        for pj in range(len(PH)):
            col = M[:, pj] if G else np.zeros(0)
            if len(col) and col.max() >= 0.5:
                k = "正確"
            elif not G:
                k = "整張沒有"
            elif len(col) and col.max() > 0:
                k = "定位差"
            else:
                k = "選錯模組"
            fp_kind.append(k)
            fp_cls[k] += 1
            by_grp[grp]["預測 " + k] += 1

        ci = ClassImage(G, PH)
        r, n, s, m = ci.evaluate()
        tiou_ok += [ci.s_full[j] for j, k in enumerate(fp_kind) if k == "正確"]
        keep_noimg = np.array([k != "整張沒有" for k in fp_kind], bool)
        keep_nowrong = np.array([k != "選錯模組" for k in fp_kind], bool)
        keep_both = keep_noimg & keep_nowrong
        scen["目前"] += (r, n, s, m)
        scen["刪掉「整張沒有」的誤報"] += ci.evaluate(keep_noimg)
        scen["刪掉「選錯模組」的誤報"] += ci.evaluate(keep_nowrong)
        ci2 = ClassImage(G, PH + relabel)
        scen["補回「標錯類別」的 GT"] += ci2.evaluate()
        ci3 = ClassImage(G, [p for p, k in zip(PH, keep_both) if k] + relabel)
        scen["三項全部修好"] += ci3.evaluate()

    if n_missing:
        print("注意：%d 張 IR 影像在預測檔裡找不到" % n_missing)
    tot_gt = sum(gt_cls.values())
    tot_p = sum(fp_cls.values())
    print("=== hotspot GT（%d 個）===" % tot_gt)
    for k in ("對到", "定位差", "標錯類別", "沒有框"):
        print("  %-8s %5d（%.1f%%）" % (k, gt_cls[k], 100 * gt_cls[k] / max(tot_gt, 1)))
    print("=== hotspot 預測（%d 個）===" % tot_p)
    for k in ("正確", "整張沒有", "選錯模組", "定位差"):
        print("  %-8s %5d（%.1f%%）" % (k, fp_cls[k], 100 * fp_cls[k] / max(tot_p, 1)))
    if tiou_ok:
        print("  正確框的平均 TIoU（s）%.3f → hotspot_ledger.py 的 --tau" % np.mean(tiou_ok))
    print("=== 影像層級（GT 有沒有 hotspot × 預測有沒有）===")
    for g in ("有", "沒有"):
        print("  GT %s：預測有 %d 張、預測沒有 %d 張" % (g, img_conf[(g, "有")], img_conf[(g, "沒有")]))
    print("=== 修好每一類的 hotspot F1_TIoU 上限（官方算法）===")
    base = f1(*scen["目前"])[2]
    for k, t in scen.items():
        p, rr, f = f1(*t)
        print("  %-22s P %.3f  R %.3f  F1 %.4f（%+.4f）" % (k, p, rr, f, f - base))
    print("=== 依組別 ===")
    cols = ["GT 對到", "GT 定位差", "GT 標錯類別", "GT 沒有框", "預測 整張沒有", "預測 選錯模組", "預測 定位差"]
    print("  %-8s " % "組別" + " ".join("%10s" % c for c in cols))
    for g in sorted(by_grp):
        print("  %-8s " % g + " ".join("%10d" % by_grp[g][c] for c in cols))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(dict(gt=gt_cls, pred=fp_cls, groups={g: dict(c) for g, c in by_grp.items()},
                   scenarios={k: list(map(float, v)) for k, v in scen.items()},
                   tau=float(np.mean(tiou_ok)) if tiou_ok else None),
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已寫入", args.out)


if __name__ == "__main__":
    main()