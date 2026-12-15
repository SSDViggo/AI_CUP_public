# -*- coding: utf-8 -*-
"""在驗證集上掃各類別的信心門檻，找 F1_TIoU 最高的設定。

    python local_eval/sweep_conf.py                                              # 用 pipeline 的 detect 輸出
    python local_eval/sweep_conf.py --labels visualize_exprient/tta_wbf_val/detect  # 例如 TTA+WBF 的輸出

讀的是 detect 的原始輸出（conf ≥ 0.05 的所有框），每個門檻都照 reason/yolo2dets.py 的做法重做：
  依門檻過濾 → EO 只留 solar_panel/crack、IR 只留 solar_panel/hotspot → 刪掉與異常框 IoU ≥ 0.5 的面板框。
幾何只算一次（scoring.ClassImage），換門檻只是換遮罩，所以很快。

hotspot 只在 IR、crack 只在 EO，兩者的 F1 互不影響，各自掃；面板會被異常框刪掉，所以最後在異常門檻固定後再掃面板。
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "reason"))
from evaluate import load_gt, read_ids  # noqa: E402
from scoring import ANOMALY, CLASSES, ClassImage, f1, to_poly  # noqa: E402
from yolo2dets import ALLOWED, _iou, names_from_weights  # noqa: E402


def load_raw(labels_root, img_root, ids, names):
    """{(mod, id): [{"label", "conf", "box", "geom"}...]}，順序與 txt 相同（同 yolo2dets）。"""
    out = {}
    for mod in ("EO", "IR"):
        for sid in ids:
            with Image.open(os.path.join(img_root, mod, "image", sid + ".jpg")) as im:
                W, H = im.size
            objs = []
            txt = os.path.join(labels_root, "test_" + mod, "labels", sid + ".txt")
            if os.path.exists(txt):
                with open(txt) as f:
                    for line in f:
                        v = line.split()
                        if len(v) < 6:
                            continue
                        label = names[int(float(v[0]))]
                        if label not in ALLOWED[mod]:
                            continue
                        xc, yc, w, h = (float(x) for x in v[1:5])
                        x0, x1 = max(0.0, (xc - w / 2) * W), min(W, (xc + w / 2) * W)
                        y0, y1 = max(0.0, (yc - h / 2) * H), min(H, (yc + h / 2) * H)
                        if x1 - x0 < 1 or y1 - y0 < 1:
                            continue
                        b = (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))  # 同 yolo2dets 的 points
                        objs.append({"label": label, "conf": float(v[5]), "box": b,
                                     "geom": to_poly([[b[0], b[1]], [b[2], b[3]]])})
            out[(mod, sid)] = objs
    return out


class Prepared:
    def __init__(self, gt, raw):
        self.items = {}  # (mod, id, 類別) → (ClassImage, conf 陣列, 面板被刪的條件)
        for key, objs in raw.items():
            mod = key[0]
            anom = [o for o in objs if o["label"] in ANOMALY]
            for c in CLASSES:
                p = [o for o in objs if o["label"] == c]
                g = [o for o in gt[key] if o["label"] == c]
                if not p and not g:
                    continue
                conf = np.array([o["conf"] for o in p])
                # 面板被刪的條件：與某個異常框 IoU ≥ 0.5，且那個異常框的 conf ≥ 異常門檻 → 記下這些異常框中最高的 conf
                kill = np.full(len(p), -1.0)
                if c == "solar_panel" and anom:
                    for j, o in enumerate(p):
                        cs = [a["conf"] for a in anom if _iou(o["box"], a["box"]) >= 0.5]
                        kill[j] = max(cs) if cs else -1.0
                anom_cls = "crack" if mod == "EO" else "hotspot"
                self.items[key + (c,)] = (ClassImage([o["geom"] for o in g], [o["geom"] for o in p]),
                                          conf, kill, anom_cls)

    def class_total(self, c, thr):
        """thr：{類別: 門檻}。回傳該類別跨所有影像的 (Σr, GT 數, Σs, 預測數) 與配對數。"""
        tot, n_match = [0.0, 0, 0.0, 0], 0
        for (mod, sid, cc), (ci, conf, kill, anom_cls) in self.items.items():
            if cc != c:
                continue
            keep = conf >= thr[c]
            if c == "solar_panel":
                keep &= ~(kill >= thr[anom_cls])
            for i, v in enumerate(ci.evaluate(keep)):
                tot[i] += v
            if c in ANOMALY:
                n_match += len(ci.match(keep))
        return tot, n_match


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(ROOT, "outputs", "val_split", "detect"),
                    help="含 test_EO/labels、test_IR/labels 的資料夾")
    ap.add_argument("--img-root", default=os.path.join(ROOT, "data", "val_split"))
    ap.add_argument("--ids", default=os.path.join(HERE, "splits", "val_ids.txt"))
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--names", default=None, help="類別順序，預設從權重讀；附的權重是 crack,hotspot,solar_panel")
    ap.add_argument("--grid", default="0.05:0.9:0.025", help="起:終:間隔")
    args = ap.parse_args()

    if args.names:
        names = [x.strip() for x in args.names.split(",")]
    else:
        with open(os.path.join(ROOT, "outputs", "val_split", "detect", "_detect.json"), encoding="utf-8") as f:
            names = names_from_weights(os.path.join(ROOT, "prb"), json.load(f)["det_weights"])
    a, b, s = (float(x) for x in args.grid.split(":"))
    grid = [round(x, 4) for x in np.arange(a, b + 1e-9, s)]

    ids = read_ids(args.ids)
    gt = load_gt(args.train_root, ids)
    prep = Prepared(gt, load_raw(args.labels, args.img_root, ids, names))
    print("偵測輸出：", args.labels)

    default = {c: 0.25 for c in CLASSES}
    best = dict(default)
    rows = {}
    for c in ("hotspot", "crack", "solar_panel"):  # 面板最後掃（要用已選好的異常門檻）
        rows[c] = []
        for t in grid:
            thr = dict(best, **{c: t})
            tot, nm = prep.class_total(c, thr)
            rows[c].append((t, *f1(*tot), tot[3], nm))
        best[c] = max(rows[c], key=lambda r: (r[3], -abs(r[0] - 0.25)))[0]

    for c in ("hotspot", "crack", "solar_panel"):
        print("\n[{}]  GT {} 個".format(c, prep.class_total(c, default)[0][1]))
        print("  {:>6s} {:>7s} {:>7s} {:>7s} {:>7s} {:>6s}".format("門檻", "P", "R", "F1", "預測數", "配對"))
        for t, P, R, F, n, nm in rows[c]:
            mark = " ← 最佳" if t == best[c] else (" ← 預設" if t == 0.25 else "")
            if mark or abs((t * 1000) % 50) < 1e-6:  # 只印每 0.05 一格，加上最佳與預設
                print("  {:6.3f} {:7.4f} {:7.4f} {:7.4f} {:7d} {:>6s}{}".format(
                    t, P, R, F, n, str(nm) if c in ANOMALY else "-", mark))

    def total(thr):
        fs = [f1(*prep.class_total(c, thr)[0])[2] for c in CLASSES]
        return sum(fs) / 3, fs

    d, dfs = total(default)
    o, ofs = total(best)
    print("\n預設門檻 0.25：F1_TIoU {:.4f}（面板 {:.4f}、hotspot {:.4f}、crack {:.4f}）".format(d, *dfs))
    print("最佳門檻      ：F1_TIoU {:.4f}（面板 {:.4f}、hotspot {:.4f}、crack {:.4f}）".format(o, *ofs))
    print('--conf "solar_panel={},hotspot={},crack={}"'.format(best["solar_panel"], best["hotspot"], best["crack"]))


if __name__ == "__main__":
    main()
