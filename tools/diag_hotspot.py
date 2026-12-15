"""
hotspot（及其他類別）誤差拆解診斷

GT：直接讀官方 labelme 標註  data/train/{EO,IR}/label/*.json
Pred 三種來源擇一：
  --pred-yolo  偵測器輸出的 YOLO txt 資料夾（cls cx cy w h conf，需 --save-txt --save-conf）
  --pred       submission 格式 json（{"train/IR/image/train_0419.jpg": [{"label","points",("score")}]}）
               或扁平 list [{"image_id","category","bbox":[x1,y1,x2,y2],"score"}]

範例：
  python diag_hotspot.py --gt-dir data/train --modality IR \
      --pred-yolo prb/runs/detect/diag_ir/labels --names solar_panel,hotspot,crack --cls hotspot
  （可加 --val-ids val_ids.txt 只評驗證集影像，一行一個編號如 train_0419）

注意：soft_F1 以「配對 IoU 加總 / ((#GT+#Pred)/2)」近似 TIoU，僅供相對比較。
"""
import argparse, json, os, glob
from collections import defaultdict
import numpy as np

IMG_WH = {"EO": (1920, 1080), "IR": (640, 512)}


def pts2box(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def key_of(path_or_stem, modality=None):
    """統一 image_id = '<EO|IR>/<stem>'"""
    s = path_or_stem.replace("\\", "/")
    stem = os.path.splitext(os.path.basename(s))[0]
    mod = modality
    for m in ("EO", "IR"):
        if f"/{m}/" in f"/{s}":
            mod = m
    return f"{mod}/{stem}"


def load_gt(gt_dir, modality, cls, ids=None):
    d = defaultdict(list)
    for mod in ([modality] if modality else ["EO", "IR"]):
        for f in glob.glob(os.path.join(gt_dir, mod, "label", "*.json")):
            stem = os.path.splitext(os.path.basename(f))[0]
            if ids and stem not in ids:
                continue
            k = f"{mod}/{stem}"
            d[k]  # 無物件影像也要計入
            for s in json.load(open(f, encoding="utf-8")).get("shapes", []):
                if s["label"] == cls:
                    d[k].append({"bbox": pts2box(s["points"])})
    return d


def load_pred_json(path, cls, modality, ids=None):
    d = defaultdict(list)
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):  # submission 格式
        for img, objs in data.items():
            k = key_of(img)
            for o in objs:
                if o["label"] == cls:
                    d[k].append({"bbox": pts2box(o["points"]), "score": o.get("score", 1.0)})
    else:  # 扁平 list
        for r in data:
            if r["category"] == cls:
                d[key_of(r["image_id"], modality)].append(r)
    return {k: v for k, v in d.items()
            if (not modality or k.startswith(modality + "/")) and (not ids or k.split("/")[1] in ids)}


def load_pred_yolo(lbl_dir, cls, names, modality, ids=None):
    cid = names.index(cls); W, H = IMG_WH[modality]
    d = defaultdict(list)
    for f in glob.glob(os.path.join(lbl_dir, "*.txt")):
        stem = os.path.splitext(os.path.basename(f))[0]
        if ids and stem not in ids:
            continue
        for line in open(f):
            v = line.split()
            if len(v) < 5 or int(v[0]) != cid:
                continue
            cx, cy, w, h = map(float, v[1:5]); sc = float(v[5]) if len(v) > 5 else 1.0
            d[f"{modality}/{stem}"].append({"bbox": [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H], "score": sc})
    return d


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(gts, preds, thr=0.5):
    """沒有信心分數 → 依 IoU 由大到小貪婪配對"""
    pairs = sorted(((iou(g["bbox"], p["bbox"]), gi, pi)
                    for gi, g in enumerate(gts) for pi, p in enumerate(preds)), reverse=True)
    ug, up, m = set(), set(), []
    for v, gi, pi in pairs:
        if v < thr:
            break
        if gi in ug or pi in up:
            continue
        ug.add(gi); up.add(pi); m.append((gi, pi, v))
    return m


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def evaluate(G, P, conf=0.0, verbose=True):
    ng = npd = 0; ious = []; near_miss = []; fn_sizes = []; tp_sizes = []
    fp_nested = fp_free = 0; calib = []
    for img in set(G) | set(P):
        gts = G.get(img, []); preds = [p for p in P.get(img, []) if p.get("score", 1) >= conf]
        ng += len(gts); npd += len(preds)
        m = match(gts, preds)
        ious += [v for *_, v in m]
        mg = {gi for gi, _, _ in m}; mp = {pi for _, pi, _ in m}
        for gi, pi, v in m:
            g, p = gts[gi]["bbox"], preds[pi]["bbox"]
            tp_sizes.append(area(g))
            calib.append(((g[2]-g[0])/max(1e-6, p[2]-p[0]), (g[3]-g[1])/max(1e-6, p[3]-p[1]),
                          ((g[0]+g[2])-(p[0]+p[2]))/2/max(1e-6, p[2]-p[0]),
                          ((g[1]+g[3])-(p[1]+p[3]))/2/max(1e-6, p[3]-p[1])))
        for gi, g in enumerate(gts):
            if gi in mg:
                continue
            fn_sizes.append(area(g["bbox"]))
            best = max([iou(g["bbox"], p["bbox"]) for p in preds] or [0])
            if 0.3 <= best < 0.5:
                near_miss.append((img, round(best, 3)))
        for pi, p in enumerate(preds):
            if pi in mp:
                continue
            # 未配對預測：和任一 GT 有重疊（巢狀/重複/尺度不合）vs 完全亂框
            if any(iou(p["bbox"], g["bbox"]) > 0.05 for g in gts):
                fp_nested += 1
            else:
                fp_free += 1
    tp = len(ious)
    P_, R_ = tp / max(npd, 1), tp / max(ng, 1)
    f1 = 2*P_*R_ / max(P_+R_, 1e-9)
    soft = sum(ious) / max((ng + npd) / 2, 1e-9)
    if verbose:
        print(f"GT={ng} Pred={npd} TP={tp} FN={ng-tp} FP={npd-tp}")
        print(f"Precision={P_:.3f} Recall={R_:.3f} F1@0.5={f1:.3f} meanIoU(TP)={np.mean(ious) if ious else 0:.3f}")
        print(f"soft_F1(≈TIoU)={soft:.4f}")
        print(f"  損失拆解：F1 缺口={1-f1:.3f}（偵測/數量問題） | IoU 缺口≈{f1-soft:.3f}（框不夠準）")
        print(f"FP 類型：與 GT 有重疊(巢狀/尺度不合)={fp_nested}  完全亂框={fp_free}")
        print(f"Near-miss GT（最佳 IoU 0.3~0.5，調整框就能救回）={len(near_miss)}")
        if tp_sizes or fn_sizes:
            allsz = np.array(tp_sizes + fn_sizes)
            qs = np.quantile(allsz, [0.33, 0.66])
            for name, lo, hi in [("small", 0, qs[0]), ("mid", qs[0], qs[1]), ("large", qs[1], 1e18)]:
                t = sum(lo <= s < hi for s in tp_sizes); f = sum(lo <= s < hi for s in fn_sizes)
                print(f"  {name:5s} GT area[{lo:.0f},{hi:.0f}) recall={t/max(t+f,1):.3f} (TP={t}, FN={f})")
        if calib:
            c = np.median(np.array(calib), axis=0)
            print(f"框校正中位數：w×{c[0]:.3f} h×{c[1]:.3f} dx={c[2]:+.3f}w dy={c[3]:+.3f}h  （偏離 1/0 越多 → 後處理校正越有效）")
        print("near-miss 範例:", near_miss[:10])
    return soft


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", default="data/train")
    ap.add_argument("--modality", default=None, help="EO 或 IR；hotspot 請用 IR，crack 用 EO")
    ap.add_argument("--pred", help="submission 格式或扁平 list 的 json")
    ap.add_argument("--pred-yolo", help="YOLO txt 資料夾（需 --save-conf）")
    ap.add_argument("--names", default="solar_panel,hotspot,crack", help="類別順序，須與偵測器 data yaml 的 names 一致")
    ap.add_argument("--val-ids", help="只評這些影像編號（txt，一行一個，如 train_0419）")
    ap.add_argument("--cls", default="hotspot")
    a = ap.parse_args()
    if a.cls == "hotspot" and not a.modality:
        a.modality = "IR"
    ids = set(l.strip() for l in open(a.val_ids) if l.strip()) if a.val_ids else None
    G = load_gt(a.gt_dir, a.modality, a.cls, ids)
    if a.pred_yolo:
        if not a.modality:
            ap.error("--pred-yolo 需要指定 --modality")
        P = load_pred_yolo(a.pred_yolo, a.cls, a.names.split(","), a.modality, ids)
    elif a.pred:
        P = load_pred_json(a.pred, a.cls, a.modality, ids)
    else:
        ap.error("請給 --pred 或 --pred-yolo")
    # 只評有 GT 標註檔的影像，避免偵測器跑了額外影像造成假 FP
    P = {k: v for k, v in P.items() if k in G}
    print(f"評估影像數={len(G)}，有預測的影像數={len(P)}")
    if not P:
        print("⚠ 預測和 GT 的影像編號對不上，請檢查檔名/路徑"); raise SystemExit
    print(f"===== {a.cls} @ 目前輸出 =====")
    evaluate(G, P)
    if any("score" in p for v in P.values() for p in v):
        print(f"\n===== {a.cls} 門檻掃描（pred 需以低門檻如 0.05 產出）=====")
        for c in np.arange(0.05, 0.80, 0.05):
            print(f"conf={c:.2f}  soft_F1={evaluate(G, P, c, verbose=False):.4f}")