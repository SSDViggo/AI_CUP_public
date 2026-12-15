# -*- coding: utf-8 -*-
"""TTA（翻轉 / 多尺度）+ WBF：取代 pipeline 的 detect 步驟。

每張圖跑多個版本（原圖、水平翻、垂直翻、上下左右都翻；可再加多個輸入尺寸），
每個版本各自做 NMS、把框翻回原圖座標，再用 WBF 把各版本的框融合成一組。
輸出格式與 prb/detect.py --save-txt --save-conf 相同（cls xc yc w h conf，0~1），
所以後面的 reason/yolo2dets.py（dets）、submit 不用改。

    # 先測一張：輸出 txt，並畫「原本 NMS」與「TTA+WBF」的對照圖
    python visualize_exprient/tta_wbf.py --id test_096
    # 跑整個測試集（輸出到 visualize_exprient/tta_wbf/detect/test_{EO,IR}/labels）
    python visualize_exprient/tta_wbf.py --all --no-compare

WBF 演算法同 ensemble_boxes 的 weighted_boxes_fusion（conf_type='avg'），這裡自己實作以免多裝套件。
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRB = os.path.join(ROOT, "prb")
sys.path.insert(0, PRB)
sys.path.insert(0, os.path.join(ROOT, "reason"))

from models.experimental import attempt_load  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402

VIEWS = {"orig": (False, False), "h": (True, False), "v": (False, True), "hv": (True, True)}


# ---------------------------------------------------------------- 推論
class Detector:
    def __init__(self, weights, device="0"):
        self.device = torch.device("cuda:{}".format(device) if device != "cpu" and torch.cuda.is_available() else "cpu")
        self.half = self.device.type != "cpu"
        self.model = attempt_load(weights, map_location=self.device)
        if self.half:
            self.model.half()
        self.model.eval()
        self.stride = int(self.model.stride.max())
        names = self.model.module.names if hasattr(self.model, "module") else self.model.names
        self.names = list(names)

    @torch.no_grad()
    def predict(self, img0, img_size, conf_thres=0.05, iou_thres=0.45):
        """與 detect.py 相同的前處理、NMS；回傳 原圖像素座標 [N, 6] = x0 y0 x1 y1 conf cls。"""
        img = letterbox(img0, img_size, stride=self.stride)[0]
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))  # BGR→RGB, HWC→CHW
        t = torch.from_numpy(img).to(self.device)
        t = (t.half() if self.half else t.float()) / 255.0
        pred = self.model(t[None])[0]
        det = non_max_suppression(pred, conf_thres, iou_thres)[0]
        if len(det):
            det[:, :4] = scale_coords(t.shape[1:], det[:, :4], img0.shape).round()  # t 是 CHW
        return det.cpu().numpy()


def run_views(detector, img0, views, sizes, conf_thres, iou_thres):
    """每個 (翻轉, 尺寸) 跑一次，框翻回原圖座標並正規化到 0~1。"""
    H, W = img0.shape[:2]
    out = []
    for v in views:
        fx, fy = VIEWS[v]
        im = img0[:, ::-1] if fx else img0
        im = im[::-1] if fy else im
        im = np.ascontiguousarray(im)
        for s in sizes:
            det = detector.predict(im, s, conf_thres, iou_thres)
            b = det[:, :4].copy()
            if fx:
                b[:, [0, 2]] = W - b[:, [2, 0]]
            if fy:
                b[:, [1, 3]] = H - b[:, [3, 1]]
            b /= np.array([W, H, W, H], dtype=np.float32)
            out.append((np.clip(b, 0, 1), det[:, 4].copy(), det[:, 5].astype(int)))
    return out


# ---------------------------------------------------------------- WBF
def _iou(box, boxes):
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-12)


def wbf(view_results, iou_thr=0.55, skip_box_thr=0.05):
    """Weighted Boxes Fusion。view_results: [(boxes[N,4] 0~1, scores[N], labels[N]), ...]，每個版本權重相同。

    1. 所有版本的框依信心由高到低排；
    2. 每個框找「同類別、與目前融合框 IoU > iou_thr」的群，有就加入，沒有就自成一群；
    3. 融合框座標 = 群內框以信心加權平均；信心 = 群內平均信心 × min(群大小, 版本數) / 版本數
       （只有少數版本看到的框信心會被壓低）。
    回傳 boxes[M,4]、scores[M]、labels[M]、每個融合框由幾個框組成 n[M]。
    """
    n_views = len(view_results)
    allb = [(b, s, l) for b, s, l in view_results if len(b)]
    if not allb:
        z = np.zeros((0,))
        return np.zeros((0, 4)), z, z.astype(int), z.astype(int)
    boxes = np.concatenate([b for b, _, _ in allb])
    scores = np.concatenate([s for _, s, _ in allb])
    labels = np.concatenate([l for _, _, l in allb])
    keep = scores >= skip_box_thr
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

    out_b, out_s, out_l, out_n = [], [], [], []
    for c in np.unique(labels):
        m = labels == c
        b, s = boxes[m], scores[m]
        order = np.argsort(-s, kind="stable")
        clusters = []        # 每群的 [框索引...]
        fused = np.zeros((0, 4))
        for i in order:
            if len(fused):
                ious = _iou(b[i], fused)
                j = int(np.argmax(ious))
                if ious[j] > iou_thr:
                    clusters[j].append(i)
                    w = s[clusters[j]]
                    fused[j] = (b[clusters[j]] * w[:, None]).sum(0) / w.sum()
                    continue
            clusters.append([i])
            fused = np.vstack([fused, b[i][None]])
        for j, idx in enumerate(clusters):
            out_b.append(fused[j])
            out_s.append(s[idx].mean() * min(len(idx), n_views) / n_views)
            out_l.append(c)
            out_n.append(len(idx))
    return np.array(out_b), np.array(out_s), np.array(out_l), np.array(out_n)


def write_txt(path, boxes, scores, labels):
    """與 detect.py --save-txt --save-conf 相同格式：cls xc yc w h conf（0~1）。"""
    with open(path, "w") as f:
        for (x0, y0, x1, y1), sc, c in zip(boxes, scores, labels):
            line = (int(c), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, sc)
            f.write(("%g " * len(line)).rstrip() % line + "\n")


def read_txt(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [[float(x) for x in line.split()] for line in f if len(line.split()) >= 6]
    a = np.array(rows).reshape(-1, 6)
    xc, yc, w, h = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1), a[:, 5], a[:, 0].astype(int)


# ---------------------------------------------------------------- 對照圖
ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}
COLORS = {"solar_panel": (0, 200, 0), "hotspot": (255, 230, 0), "crack": (255, 0, 255)}  # BGR


def draw(img0, boxes, scores, labels, names, mod, conf, title):
    im = img0.copy()
    H, W = im.shape[:2]
    lw = max(1, round(W / 640))
    for (x0, y0, x1, y1), sc, c in zip(boxes, scores, labels):
        name = names[c]
        if name not in ALLOWED[mod] or sc < conf.get(name, 0.25):
            continue
        p0, p1 = (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H))
        if name == "solar_panel":
            cv2.rectangle(im, p0, p1, COLORS[name], lw)
        else:
            cv2.rectangle(im, p0, p1, COLORS[name], lw * 3)
            cv2.putText(im, "{:.2f}".format(sc), (p0[0], max(12 * lw, p0[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, COLORS[name], lw)
    cv2.rectangle(im, (0, 0), (W, 26 * lw), (255, 255, 255), -1)
    cv2.putText(im, title, (6, 19 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * lw, (0, 0, 0), lw)
    return im


def count(scores, labels, names, mod, conf):
    n = {c: 0 for c in ("solar_panel", "hotspot", "crack")}
    for sc, c in zip(scores, labels):
        name = names[c]
        if name in ALLOWED[mod] and sc >= conf.get(name, 0.25):
            n[name] += 1
    return n


def anomaly_shift(base, new, names, mod, conf):
    """對每個 baseline 異常框，找 WBF 中同類別 IoU 最大的框，回報兩者 IoU（看座標被修正多少）。"""
    bb, bs, bl = base
    nb, ns, nl = new
    lines = []
    for b, s, l in zip(bb, bs, bl):
        name = names[l]
        if name not in ALLOWED[mod] or name == "solar_panel" or s < conf.get(name, 0.25):
            continue
        m = (nl == l) & (ns >= conf.get(name, 0.25))
        if not m.any():
            lines.append("  {} conf {:.2f}：WBF 後低於門檻、被濾掉".format(name, s))
            continue
        ious = _iou(b, nb[m])
        j = int(np.argmax(ious))
        lines.append("  {} conf {:.2f} → WBF conf {:.2f}，兩框 IoU {:.3f}".format(name, s, ns[m][j], ious[j]))
    return lines


# ---------------------------------------------------------------- main
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--id", nargs="+", help="影像編號，例如 test_096（EO、IR 都跑）")
    g.add_argument("--all", action="store_true", help="跑整個測試集")
    ap.add_argument("--test-root", default=os.path.join(ROOT, "data", "test"))
    ap.add_argument("--ir-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"),
                    help="IR 用 ir-norm 轉好的灰階圖（與 pipeline 相同）")
    ap.add_argument("--weights", default=os.path.join(PRB, "runs", "train", "pv", "weights", "best.pt"))
    ap.add_argument("--views", default="orig,h,v,hv", help="逗號分隔：orig,h,v,hv")
    ap.add_argument("--sizes", default="1280", help="輸入尺寸，逗號分隔，例如 1280,1536")
    ap.add_argument("--conf-thres", type=float, default=0.05, help="每個版本 NMS 前的門檻（同 detect）")
    ap.add_argument("--iou-thres", type=float, default=0.45, help="每個版本的 NMS IoU（同 detect）")
    ap.add_argument("--wbf-iou", type=float, default=0.55)
    ap.add_argument("--wbf-skip", type=float, default=0.05)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "visualize_exprient", "tta_wbf"))
    ap.add_argument("--baseline", default=os.path.join(ROOT, "outputs", "detect"),
                    help="原本 detect 的輸出，用來畫對照圖")
    ap.add_argument("--no-compare", action="store_true", help="不畫對照圖（跑整個測試集時建議加）")
    args = ap.parse_args()

    views = [v.strip() for v in args.views.split(",")]
    bad = [v for v in views if v not in VIEWS]
    if bad:
        sys.exit("--views 只能是 {}，看不懂 {}".format(list(VIEWS), bad))
    sizes = [int(s) for s in args.sizes.split(",")]
    conf = {"solar_panel": 0.25, "hotspot": 0.25, "crack": 0.25}  # 對照圖與統計用的門檻（同 dets 預設）

    if args.all:
        ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.test_root, "EO", "image")))
    else:
        ids = args.id

    det = Detector(args.weights, args.device)
    print("類別：", det.names, " 版本：", views, " 尺寸：", sizes, " 共 {} 個版本".format(len(views) * len(sizes)))
    for mod in ("EO", "IR"):
        os.makedirs(os.path.join(args.out, "detect", "test_" + mod, "labels"), exist_ok=True)
    cmp_dir = os.path.join(args.out, "compare")

    t0 = time.time()
    for k, sid in enumerate(ids):
        tiles = []
        for mod in ("EO", "IR"):
            src = (os.path.join(args.test_root, "EO", "image", sid + ".jpg") if mod == "EO"
                   else os.path.join(args.ir_dir, sid + ".jpg"))
            if not os.path.exists(src):
                print("找不到", src)
                continue
            img0 = cv2.imread(src)
            res = run_views(det, img0, views, sizes, args.conf_thres, args.iou_thres)
            fb, fs, fl, fn = wbf(res, args.wbf_iou, args.wbf_skip)
            write_txt(os.path.join(args.out, "detect", "test_" + mod, "labels", sid + ".txt"), fb, fs, fl)
            if args.no_compare:
                continue

            base = read_txt(os.path.join(args.baseline, "test_" + mod, "labels", sid + ".txt"))
            nb, nw = count(base[1], base[2], det.names, mod, conf), count(fs, fl, det.names, mod, conf)
            print("[{} {}] 門檻 0.25 下的框數  原本 NMS：{}  TTA+WBF：{}".format(sid, mod, nb, nw))
            print("  各版本原始框數（conf≥{}）：{}".format(args.conf_thres, [len(r[0]) for r in res]))
            for line in anomaly_shift(base, (fb, fs, fl), det.names, mod, conf):
                print(line)
            show = cv2.imread(os.path.join(args.test_root, mod, "image", sid + ".jpg"))  # 畫在原圖（IR 看得到偽彩色）
            a = draw(show, *base, det.names, mod, conf, "{} {} baseline NMS".format(sid, mod))
            b = draw(show, fb, fs, fl, det.names, mod, conf,
                     "{} {} TTA({}x) + WBF".format(sid, mod, len(views) * len(sizes)))
            tiles.append(np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b]))
        if tiles:
            w = max(t.shape[1] for t in tiles)
            tiles = [cv2.resize(t, (w, round(t.shape[0] * w / t.shape[1]))) for t in tiles]
            os.makedirs(cmp_dir, exist_ok=True)
            out = os.path.join(cmp_dir, sid + ".jpg")
            cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print("對照圖：", out)
        if args.all and (k + 1) % 50 == 0:
            print("{}/{}  {:.0f} 秒".format(k + 1, len(ids), time.time() - t0))
    print("完成 {} 個編號，{:.1f} 秒；txt 在 {}".format(len(ids), time.time() - t0, os.path.join(args.out, "detect")))


if __name__ == "__main__":
    main()
