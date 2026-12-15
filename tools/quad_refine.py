# -*- coding: utf-8 -*-
"""把偵測器輸出的軸對齊矩形修成四邊形（problem.md P10）。

標註是傾斜的四邊形，偵測器只輸出矩形；就算位置完全對，面板 IoU 也只有約 0.95，
而且相鄰面板的矩形會互相重疊，被 s(p) 的 o 項扣分。驗證集上「框內換成完美四邊形」的上限：
solar_panel 0.8884 → 0.9571、crack 0.8967 → 0.9289（hotspot 幾乎不變）。

做法：CNN 看「矩形外擴 PAD 的裁切圖」，回歸四個角相對矩形的位置。
訓練資料是 GT 四邊形，矩形由 GT 外接框加隨機抖動模擬偵測誤差。

v1（2026-11-19）：ResNet18、裁切 96、外擴 15%、smooth L1、無增強。
v2（2026-12-01）：可選 backbone（resnet50／convnext_tiny）、裁切大小與外擴、翻轉＋亮度增強、
    多邊形 soft IoU loss（評分看的是 IoU，不是角點距離）；新增 eval（留出的編號上比較修正前後與 GT 的 IoU）。
    舊權重照常可用：apply 從權重檔讀 backbone／pad／size，沒有記錄的就是 v1 的設定。

    # 1. 只用 train 組訓練，在驗證組（G01/G03/G07）比較 v1 與 v2
    python tools/quad_refine.py train --out weights/quad_refine_v1_tr.pt
    python tools/quad_refine.py train --backbone convnext_tiny --size 128 --pad 0.2 --aug --iou-w 1 --epochs 12 \
        --out weights/quad_refine_v2_tr.pt
    python tools/quad_refine.py eval --weights weights/quad_refine_v1_tr.pt weights/quad_refine_v2_tr.pt
    # 2. 贏的設定重訓：全部編號（第一階段）、只用第二階段 train.csv（第二階段）
    python tools/quad_refine.py train <同樣的參數> --ids all --out weights/quad_refine_all_v2.pt
    python tools/quad_refine.py train <同樣的參數> --ids stage2_deliver/stage2_val_release/train.csv --out weights/quad_refine_s2train_v2.pt
    # 3. 套用（和 v1 相同）
    python tools/quad_refine.py apply --weights weights/quad_refine_all_v2.pt --sub ... --out ...
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAD = 0.15     # v1：裁切時矩形每邊外擴的比例
SIZE = 96      # v1：裁切圖縮放大小
BASE = np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32)  # 矩形四角（左上、右上、右下、左下），以矩形寬高正規化


def order_quad(q):
    """四點排成 左上、右上、右下、左下（依中心的角度排序，再從 x+y 最小的點開始）。"""
    q = np.asarray(q, np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]  # 影像座標 y 向下 → 順時針
    k = int(np.argmin(q.sum(1)))
    return np.roll(q, -k, axis=0)


def crop(img, rect, pad=PAD, size=SIZE):
    """img：HxWx3 uint8；rect：(x0, y0, x1, y1)。回傳 size×size 的裁切。"""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    cx0, cy0, cx1, cy1 = x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h
    pil = Image.fromarray(img)
    c = pil.transform((size, size), Image.EXTENT, (cx0, cy0, cx1, cy1), resample=Image.BILINEAR)
    return np.asarray(c)


def to_rect_coords(q, rect):
    x0, y0, x1, y1 = rect
    return np.c_[(q[:, 0] - x0) / (x1 - x0), (q[:, 1] - y0) / (y1 - y0)].reshape(-1).astype(np.float32)


def from_rect_coords(v, rect):
    x0, y0, x1, y1 = rect
    v = np.asarray(v).reshape(4, 2)
    return np.c_[x0 + v[:, 0] * (x1 - x0), y0 + v[:, 1] * (y1 - y0)]


def build_model(backbone="resnet18", pretrained=True):
    """最後一層輸出 8 個數（四角相對矩形的偏移），初始化為 0 = 原矩形。"""
    if backbone.startswith("resnet"):
        w = {"resnet18": "ResNet18_Weights", "resnet34": "ResNet34_Weights", "resnet50": "ResNet50_Weights"}[backbone]
        try:
            m = getattr(torchvision.models, backbone)(weights=getattr(torchvision.models, w).IMAGENET1K_V1 if pretrained else None)
        except Exception as e:  # 沒網路又沒快取時從頭訓練
            print("ImageNet 權重載入失敗，從頭訓練：", e)
            m = getattr(torchvision.models, backbone)(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 8)
        last = m.fc
    elif backbone == "convnext_tiny":
        try:
            m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        except Exception as e:
            print("ImageNet 權重載入失敗，從頭訓練：", e)
            m = torchvision.models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 8)
        last = m.classifier[2]
    else:
        raise SystemExit("不支援的 backbone：" + backbone)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return m


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = dict(backbone=ck.get("backbone", "resnet18"), pad=ck.get("pad", PAD), size=ck.get("size", SIZE))
    m = build_model(cfg["backbone"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), cfg, ck


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(x, dev):
    t = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN.to(dev)) / STD.to(dev)


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# ---------------------------------------------------------------- 編號清單
def read_ids(spec, train_root):
    """--ids：all（train_root 底下所有有標註的編號）、.txt（一行一個）、.csv（第二階段 train.csv；自動找編號欄位）。"""
    if spec == "all":
        ids = set()
        for mod in ("EO", "IR"):
            ids |= {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(train_root, mod, "label", "*.json"))}
        ids = sorted(ids)
    elif spec.lower().endswith(".csv"):
        known = set()
        for mod in ("EO", "IR"):
            known |= {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(train_root, mod, "label", "*.json"))}
        with open(spec, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise SystemExit("%s 是空的" % spec)
        norm = lambda v: os.path.splitext(os.path.basename(str(v).replace("\\", "/")))[0]
        best = max(rows[0].keys(), key=lambda c: sum(norm(r[c]) in known for r in rows))
        ids = sorted({norm(r[best]) for r in rows} & known)
        print("從 %s 的欄位「%s」讀到 %d 個編號（csv 共 %d 列）" % (spec, best, len(ids), len(rows)))
        if not ids:
            raise SystemExit("csv 裡沒有任何欄位對得上 %s 的標註檔名" % train_root)
    else:
        with open(spec, encoding="utf-8") as f:
            ids = [x.strip() for x in f if x.strip()]
    print("編號 %d 個（例：%s）" % (len(ids), "、".join(ids[:3])))
    return ids


# ---------------------------------------------------------------- 訓練資料
def make_samples(train_root, ids, classes, jitter, n_per, rng, pad=PAD, size=SIZE, with_meta=False):
    X, Y, M = [], [], []
    for sid in ids:
        for mod in ("EO", "IR"):
            lp = os.path.join(train_root, mod, "label", sid + ".json")
            if not os.path.exists(lp):
                continue
            with open(lp, encoding="utf-8") as f:
                shapes = [s for s in json.load(f)["shapes"] if s["label"] in classes and len(s["points"]) == 4]
            if not shapes:
                continue
            img = load_rgb(os.path.join(train_root, mod, "image", sid + ".jpg"))
            H, W = img.shape[:2]
            for s in shapes:
                q = order_quad(s["points"])
                gx0, gy0 = q.min(0)
                gx1, gy1 = q.max(0)
                w, h = gx1 - gx0, gy1 - gy0
                if w < 4 or h < 4:
                    continue
                for _ in range(n_per):
                    d = rng.normal(0, jitter, 4) * np.array([w, h, w, h])
                    r = (max(0.0, gx0 + d[0]), max(0.0, gy0 + d[1]), min(W, gx1 + d[2]), min(H, gy1 + d[3]))
                    if r[2] - r[0] < 4 or r[3] - r[1] < 4:
                        continue
                    X.append(crop(img, r, pad, size))
                    Y.append(to_rect_coords(q, r) - BASE)
                    if with_meta:
                        M.append((mod, s["label"], r, q, W, H))
    if with_meta:
        return np.stack(X), np.stack(Y), M
    return np.stack(X), np.stack(Y)


# ---------------------------------------------------------------- 增強與 loss
HFLIP = [1, 0, 3, 2]  # 左右翻轉後：新左上＝舊右上 …（維持順時針）
VFLIP = [3, 2, 1, 0]  # 上下翻轉後：新左上＝舊左下 …


def augment(x, v, aug):
    """x：(B,3,S,S) 已標準化；v：(B,8) 四角的矩形座標（已加回 BASE）。整個 batch 同一個翻轉，亮度／對比逐張。"""
    if not aug:
        return x, v
    q = v.view(-1, 4, 2)
    if random.random() < 0.5:
        x = x.flip(3)
        q = torch.stack([1 - q[..., 0], q[..., 1]], -1)[:, HFLIP]
    if random.random() < 0.5:
        x = x.flip(2)
        q = torch.stack([q[..., 0], 1 - q[..., 1]], -1)[:, VFLIP]
    n = len(x)
    x = x * (1 + 0.4 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)) + 0.4 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
    return x, q.reshape(-1, 8)


def make_grid(pad, k=32, dev="cpu"):
    t = torch.linspace(-pad, 1 + pad, k, device=dev)
    gy, gx = torch.meshgrid(t, t, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)  # (K,2)


def soft_inside(q, grid, tau):
    """q：(B,4,2) 順時針四邊形；grid：(K,2)。回傳 (B,K)：每個格點在四邊形內的軟機率（四條邊有號距離的最小值過 sigmoid）。"""
    e = q.roll(-1, 1) - q                                      # (B,4,2)
    rel = grid[None, None] - q[:, :, None]                     # (B,4,K,2)
    cross = e[..., None, 0] * rel[..., 1] - e[..., None, 1] * rel[..., 0]
    d = cross / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.sigmoid(d.min(1).values / tau)


def soft_iou(pred, gt, grid, tau=0.01):
    a = soft_inside(pred.view(-1, 4, 2), grid, tau)
    b = soft_inside(gt.view(-1, 4, 2), grid, tau)
    inter = (a * b).sum(1)
    return inter / (a.sum(1) + b.sum(1) - inter).clamp(min=1e-6)


def cmd_train(args):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    classes = args.classes.split(",")
    ids = read_ids(args.ids, args.train_root)
    t0 = time.time()
    X, Y = make_samples(args.train_root, ids, classes, args.jitter, args.n_per, rng, args.pad, args.size)
    print("訓練樣本 {} 個（{:.0f} 秒）；目標偏移的平均絕對值 {:.4f}".format(len(X), time.time() - t0, np.abs(Y).mean()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(args.backbone).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(X) + args.bs - 1) // args.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Y + BASE)  # 增強在絕對的矩形座標上做，loss 前再減掉 BASE
    base = torch.from_numpy(BASE).to(dev)
    grid = make_grid(args.pad, dev=dev)
    for ep in range(args.epochs):
        m.train()
        perm = np.random.permutation(len(X))
        tot, tot_iou = 0.0, 0.0
        for i in range(0, len(X), args.bs):
            b = perm[i:i + args.bs]
            x, v = augment(to_tensor(X[b], dev), Yt[b].to(dev), args.aug)
            out = m(x)
            loss = nn.functional.smooth_l1_loss(out, v - base, beta=0.02)
            if args.iou_w > 0:
                iou = soft_iou(out + base, v, grid)
                loss = loss + args.iou_w * (1 - iou).mean()
                tot_iou += iou.sum().item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += loss.item() * len(b)
        msg = "epoch {}/{}  loss {:.5f}".format(ep + 1, args.epochs, tot / len(X))
        if args.iou_w > 0:
            msg += "  soft IoU {:.4f}".format(tot_iou / len(X))
        print(msg + "  （{:.0f} 秒）".format(time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "classes": classes, "pad": args.pad, "size": args.size, "backbone": args.backbone,
                "train": {k: v for k, v in vars(args).items() if k not in ("cmd",)}, "n_ids": len(ids)}, args.out)
    print("已存", args.out)


# ---------------------------------------------------------------- 修正一個矩形（apply 與 eval 共用）
def refine(m, cfg, img, rects, dev, min_iou):
    """回傳 [四邊形或 None（安全檢查沒過，保留矩形）]。"""
    H, W = img.shape[:2]
    X = np.stack([crop(img, r, cfg["pad"], cfg["size"]) for r in rects])
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(m(to_tensor(X[i:i + 512], dev)).float().cpu().numpy())
    out = np.concatenate(out) + BASE
    res = []
    for r, v in zip(rects, out):
        q = from_rect_coords(v, r)
        q[:, 0] = q[:, 0].clip(0, W)
        q[:, 1] = q[:, 1].clip(0, H)
        p = Polygon(q)
        # 安全檢查：要是有效的凸四邊形，且和原矩形 IoU 夠高（避免離譜的回歸結果）
        rp = Polygon([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])])
        ok = p.is_valid and p.area > 0 and abs(p.convex_hull.area - p.area) < 1e-6 * max(p.area, 1) + 1e-3
        if ok:
            i_ = p.intersection(rp).area
            ok = i_ / (p.area + rp.area - i_) >= min_iou
        res.append(q if ok else None)
    return res


# ---------------------------------------------------------------- 套用
def cmd_apply(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg, ck = load_model(args.weights, dev)
    print("權重 %s：%s" % (args.weights, cfg))
    classes = set(args.classes.split(",")) if args.classes else set(ck["classes"])
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    n_ok, n_keep, t0 = 0, 0, time.time()
    for key, objs in sub.items():
        todo = [o for o in objs if o["label"] in classes]
        if not todo:
            continue
        parts = key.replace("\\", "/").split("/")
        mod, fn = parts[-3], parts[-1]
        path = os.path.join(args.ir_dir, fn) if (mod == "IR" and args.ir_dir) else os.path.join(args.img_root, mod, "image", fn)
        img = load_rgb(path)
        rects = []
        for o in todo:
            xs = [p[0] for p in o["points"]]
            ys = [p[1] for p in o["points"]]
            rects.append((min(xs), min(ys), max(xs), max(ys)))
        for o, q in zip(todo, refine(m, cfg, img, rects, dev, args.min_iou)):
            if q is not None:
                o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
                n_ok += 1
            else:
                n_keep += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("改成四邊形 {} 個、保留矩形 {} 個（{:.0f} 秒）；已寫入 {}".format(n_ok, n_keep, time.time() - t0, args.out))


# ---------------------------------------------------------------- 評估：留出的編號上，修正前後和 GT 的 IoU
def poly_iou(a, b):
    A, B = Polygon(a).buffer(0), Polygon(b).buffer(0)
    u = A.union(B).area
    return A.intersection(B).area / u if u > 0 else 0.0


def cmd_eval(args):
    """每個 GT 四邊形產生一個抖動矩形（固定種子，所有權重用同一組矩形），比較：矩形 vs GT、修正後 vs GT。
    矩形是模擬的偵測誤差，數字只適合比較權重之間的相對好壞；最後仍要接本地評分或 LB。"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    classes = args.classes.split(",")
    ids = read_ids(args.ids, args.train_root)
    rng = np.random.default_rng(args.seed)
    rects_by = {}  # (sid, mod) → [(label, rect, gt)]
    n = 0
    for sid in ids:
        for mod in ("EO", "IR"):
            lp = os.path.join(args.train_root, mod, "label", sid + ".json")
            if not os.path.exists(lp):
                continue
            with open(lp, encoding="utf-8") as f:
                lab_json = json.load(f)
            shapes = [s for s in lab_json["shapes"] if s["label"] in classes and len(s["points"]) == 4]
            if not shapes:
                continue
            W, H = lab_json.get("imageWidth"), lab_json.get("imageHeight")
            if not W or not H:
                with Image.open(os.path.join(args.train_root, mod, "image", sid + ".jpg")) as im:
                    W, H = im.size
            for s in shapes:
                q = order_quad(s["points"])
                gx0, gy0 = q.min(0)
                gx1, gy1 = q.max(0)
                w, h = gx1 - gx0, gy1 - gy0
                if w < 4 or h < 4:
                    continue
                d = rng.normal(0, args.jitter, 4) * np.array([w, h, w, h])
                r = (max(0.0, gx0 + d[0]), max(0.0, gy0 + d[1]), min(W, gx1 + d[2]), min(H, gy1 + d[3]))
                if r[2] - r[0] < 4 or r[3] - r[1] < 4:
                    continue
                rects_by.setdefault((sid, mod), []).append((s["label"], r, q))
                n += 1
    print("評估 %d 個 GT（抖動 %.3f，種子 %d）" % (n, args.jitter, args.seed))
    results = {}
    for wpath in ["矩形（未修正）"] + args.weights:
        acc = {}
        if wpath != "矩形（未修正）":
            m, cfg, _ = load_model(wpath, dev)
        t0 = time.time()
        for (sid, mod), items in rects_by.items():
            if wpath != "矩形（未修正）":
                img = load_rgb(os.path.join(args.train_root, mod, "image", sid + ".jpg"))
                qs = refine(m, cfg, img, [r for _, r, _ in items], dev, args.min_iou)
            else:
                qs = [None] * len(items)
            for (lab, r, gt), q in zip(items, qs):
                box = [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
                acc.setdefault((mod, lab), []).append(poly_iou(box if q is None else q, gt))
        results[wpath] = acc
        print("  %s 完成（%.0f 秒）" % (wpath, time.time() - t0), flush=True)
    keys = sorted({k for a in results.values() for k in a})
    head = "%-34s " % "權重" + " ".join("%14s" % ("%s %s" % k) for k in keys) + " %8s %10s" % ("全部", "三類平均")
    print("\n平均 IoU（括號：IoU ≥ 0.9 的比例）")
    print(head)
    summary = {}
    for wpath, acc in results.items():
        allv = np.concatenate([acc[k] for k in keys])
        per_cls = {}
        for (mod, lab) in keys:
            per_cls.setdefault(lab, []).extend(acc[(mod, lab)])
        cls_mean = float(np.mean([np.mean(v) for v in per_cls.values()]))
        cells = " ".join("%6.4f(%5.3f)" % (np.mean(acc[k]), np.mean(np.array(acc[k]) >= 0.9)) for k in keys)
        print("%-34s %s %8.4f %10.4f" % (os.path.basename(wpath), cells, allv.mean(), cls_mean))
        summary[wpath] = {"%s %s" % k: float(np.mean(acc[k])) for k in keys}
        summary[wpath].update(all=float(allv.mean()), class_mean=cls_mean)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print("已寫入", args.out)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    t.add_argument("--ids", default=os.path.join(ROOT, "local_eval", "splits", "train_ids.txt"),
                   help="all（全部有標註的編號）、.txt（一行一個）或 .csv（第二階段 train.csv）")
    t.add_argument("--classes", default="solar_panel,crack,hotspot")
    t.add_argument("--jitter", type=float, default=0.03, help="矩形每邊抖動的標準差（相對寬高）")
    t.add_argument("--n-per", type=int, default=1, help="每個 GT 產生幾個抖動樣本")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet34", "resnet50", "convnext_tiny"])
    t.add_argument("--size", type=int, default=SIZE, help="裁切圖大小（v1 96）")
    t.add_argument("--pad", type=float, default=PAD, help="矩形每邊外擴比例（v1 0.15）")
    t.add_argument("--aug", action="store_true", help="翻轉＋亮度／對比增強（v1 沒有）")
    t.add_argument("--iou-w", type=float, default=0.0, help="多邊形 soft IoU loss 的權重（v1 = 0）")
    t.add_argument("--out", default=os.path.join(ROOT, "weights", "quad_refine.pt"))
    a = sp.add_parser("apply")
    a.add_argument("--sub", required=True, help="submission.json")
    a.add_argument("--out", required=True)
    a.add_argument("--img-root", default=os.path.join(ROOT, "data", "test"))
    a.add_argument("--ir-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"),
                   help="IR 用 ir-norm 轉好的灰階圖（測試集原圖是偽彩色）；給空字串則讀 img-root")
    a.add_argument("--weights", default=os.path.join(ROOT, "weights", "quad_refine.pt"))
    a.add_argument("--classes", default="solar_panel,crack,hotspot", help="要修的類別")
    a.add_argument("--min-iou", type=float, default=0.3, help="修完和原矩形 IoU 低於此值就保留矩形（驗證集上 0.8 會擋掉有用的修正，0.3 與不擋相同）")
    e = sp.add_parser("eval", help="留出的編號上比較各權重修正前後和 GT 的 IoU")
    e.add_argument("--weights", nargs="+", required=True)
    e.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    e.add_argument("--ids", default=os.path.join(ROOT, "local_eval", "splits", "val_ids.txt"),
                   help="評估用的編號（預設驗證組 G01/G03/G07；權重不能看過這些編號）")
    e.add_argument("--classes", default="solar_panel,crack,hotspot")
    e.add_argument("--jitter", type=float, default=0.03)
    e.add_argument("--seed", type=int, default=123)
    e.add_argument("--min-iou", type=float, default=0.3)
    e.add_argument("--out", default=os.path.join(ROOT, "outputs", "quad_refine_eval.json"))
    args = ap.parse_args()
    {"train": cmd_train, "apply": cmd_apply, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()