# -*- coding: utf-8 -*-
"""IR 第二階段模組分類器：偵測器只負責找模組位置，「這片模組是不是 hotspot」改由這裡判斷。

為什麼：偵測器在測試集的 hotspot 只有 0.27（驗證集 0.60），而且「每張最多 2 個」的實驗（tools/cap_hotspot.py，
LB 0.6553 → 0.6526）顯示偵測器的信心分不出真假 hotspot。之前的可行性實驗中，只用 train 組訓練的裁切分類器
在 G01 的 hotspot F1 是 0.82（偵測器 0.25），但各組分數尺度不同；所以這裡加上「同一張影像內的相對值」特徵。

兩層：
  1. ResNet18 看模組裁切（每張影像各自做亮度拉伸，對不同案場的增益／調色盤較穩）→ logit
  2. 邏輯迴歸：[CNN logit、logit − 同張影像中位數、熱特徵 ×4] → 機率
     熱特徵（只看灰階亮度，不需要訓練）：模組 p99／p90 減去同張影像各模組中位數的中位數、模組 p99 減自己的中位數，
     都除以同張影像各模組中位數的 p90−p10；以及 p99 在同張影像的排名。

驗證：留一組（hotspot 只出現在 G01～G04；G05～G12 沒有 hotspot，合成一組只看誤報）。
規則（門檻、每張最多幾個）以 G01～G04 各組 F1 的平均來選，不把各組混在一起算。

    python tools/module_cls.py cv                    # 留一組驗證，約 15 分鐘；結果在 outputs/module_cls/
    python tools/module_cls.py train                 # 用全部組訓練最終模型 → weights/module_cls.pt
    python tools/module_cls.py apply --sub outputs/mix_h025_rs_quad/submission.json --mode replace \
        --out outputs/mix_h025_rs_quad_mcls/submission.json
"""
import argparse
import collections
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

from ir_gray import is_color as ir_is_color

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "data", "train", "IR")
WORK = os.path.join(ROOT, "outputs", "module_cls")
WEIGHTS = os.path.join(ROOT, "weights", "module_cls.pt")
PAD, SIZE = 0.15, 128
NEG_PER_FRAME = 12
EPOCHS = 8
FOLDS = ["G01", "G02", "G03", "G04", "REST"]  # REST = G05～G12（沒有 hotspot）
POS_GROUPS = ["G01", "G02", "G03", "G04"]
FEATS = ["cnn_logit", "cnn_rel", "t_glob", "t_loc", "t_p90", "t_rank"]
THR_GRID = np.unique(np.round(np.geomspace(1e-4, 0.99, 80), 6))
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 影像與特徵
def read_gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)  # train 的 IR 本來就 R=G=B；test 用 ir_gray 轉好的灰階


def stretch(g):
    """每張影像各自把非黑色像素的 p1～p99.5 拉到 0～255（黑色填充保持 0）。"""
    nb = g[g > 20]
    if nb.size < 100:
        return g.copy()
    lo, hi = np.percentile(nb, 1), np.percentile(nb, 99.5)
    s = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    s[g <= 20] = 0
    return s


def frame_features(g, polys):
    """回傳 (crops[N,SIZE,SIZE] uint8, thermal[N,4] float32)。polys：每個是 (K,2) 的點。"""
    H, W = g.shape
    st = stretch(g)
    crops, stats = [], []
    for p in polys:
        p = np.asarray(p, np.float64)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        ex0, ey0, ew, eh = x0 - PAD * w, y0 - PAD * h, w * (1 + 2 * PAD), h * (1 + 2 * PAD)
        M = np.float32([[SIZE / ew, 0, -ex0 * SIZE / ew], [0, SIZE / eh, -ey0 * SIZE / eh]])
        crops.append(cv2.warpAffine(st, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0))
        # 熱統計：多邊形內（侵蝕 1 px 去掉模組邊框）
        bx0, by0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
        bx1, by1 = min(int(np.ceil(x1)) + 1, W), min(int(np.ceil(y1)) + 1, H)
        sub = g[by0:by1, bx0:bx1]
        v = np.zeros(0)
        if sub.size:
            m = np.zeros(sub.shape, np.uint8)
            cv2.fillPoly(m, [np.round(p - [bx0, by0]).astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
            v = sub[m > 0]
            if v.size < 10:
                v = sub.ravel()
        if v.size == 0:
            stats.append((0.0, 0.0, 0.0))
        else:
            v = v.astype(np.float32)
            stats.append((np.percentile(v, 99), np.percentile(v, 90), np.median(v)))
    stats = np.array(stats, np.float64).reshape(-1, 3)
    if len(stats):
        fmed = np.median(stats[:, 2])
        spread = max(np.percentile(stats[:, 2], 90) - np.percentile(stats[:, 2], 10), 5.0)
        n = len(stats)
        rank = (np.argsort(np.argsort(stats[:, 0])) / (n - 1)) if n > 1 else np.full(1, 0.5)
        th = np.stack([(stats[:, 0] - fmed) / spread, (stats[:, 0] - stats[:, 2]) / spread,
                       (stats[:, 1] - fmed) / spread, rank], 1)
        th[:, :3] = np.clip(th[:, :3], -10, 30)
    else:
        th = np.zeros((0, 4))
    return (np.stack(crops) if crops else np.zeros((0, SIZE, SIZE), np.uint8)), th.astype(np.float32)


def build_train_cache():
    """train 的全部 IR GT 模組：crops、熱特徵、標籤、group、frame。存成 npz 重複使用。"""
    path = os.path.join(WORK, "train_cache.npz")
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "train_groups.csv"), encoding="utf-8"))}
    C, T, Y, G, F = [], [], [], [], []
    t0 = time.time()
    for sid in sorted(groups):
        d = json.load(open(os.path.join(TR, "label", sid + ".json"), encoding="utf-8"))
        sh = [s for s in d["shapes"] if s["label"] in ("hotspot", "solar_panel")]
        if not sh:
            continue
        c, th = frame_features(read_gray(os.path.join(TR, "image", sid + ".jpg")), [s["points"] for s in sh])
        C.append(c)
        T.append(th)
        Y += [int(s["label"] == "hotspot") for s in sh]
        G += [groups[sid]] * len(sh)
        F += [sid] * len(sh)
    out = dict(crops=np.concatenate(C), thermal=np.concatenate(T), y=np.array(Y, np.int8),
               group=np.array(G), frame=np.array(F))
    os.makedirs(WORK, exist_ok=True)
    np.savez(path, **out)
    print("train 模組 %d 個（hotspot %d），%.0f 秒" % (len(Y), sum(Y), time.time() - t0), flush=True)
    return out


# ---------------------------------------------------------------- CNN
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_t(x):
    x = torch.from_numpy(x).to(dev).float().div_(255.0)[:, None].expand(-1, 3, -1, -1)
    return (x - MEAN) / STD


def make_model(pretrained=True):
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m.to(dev)


def train_cnn(crops, y, frames, seed=0):
    """每張影像全部的 hotspot + 隨機 NEG_PER_FRAME 個正常模組（每個 epoch 重抽）。"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    by_frame = collections.defaultdict(list)
    for i, f in enumerate(frames):
        by_frame[f].append(i)
    pos = np.flatnonzero(y == 1)
    negs = [np.array([i for i in idx if y[i] == 0]) for idx in by_frame.values()]
    n_ep = len(pos) + sum(min(len(n), NEG_PER_FRAME) for n in negs)
    bs = 64
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * ((n_ep + bs - 1) // bs), pct_start=0.1)
    n_neg = n_ep - len(pos)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(len(pos), 1)], device=dev))
    m.train()
    for ep in range(EPOCHS):
        neg = np.concatenate([n if len(n) <= NEG_PER_FRAME else rng.choice(n, NEG_PER_FRAME, replace=False) for n in negs if len(n)])
        idx = rng.permutation(np.concatenate([pos, neg]))
        tot = 0.0
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            xb = to_t(crops[j])
            if torch.rand(1) < 0.5:
                xb = xb.flip(3)
            if torch.rand(1) < 0.5:
                xb = xb.flip(2)
            xb = torch.rot90(xb, int(torch.randint(0, 4, (1,))), (2, 3))
            n = len(j)
            xb = xb * (1 + 0.5 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)) + 0.5 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
            yb = torch.from_numpy(y[j].astype(np.float32)).to(dev)[:, None]
            loss = lossf(m(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * n
        print("    ep%d loss %.4f" % (ep, tot / len(idx)), flush=True)
    return m


@torch.no_grad()
def predict_cnn(m, crops):
    m.eval()
    out = []
    for i in range(0, len(crops), 256):
        xb = to_t(crops[i:i + 256])
        out.append((sum(m(torch.rot90(xb, k, (2, 3))) for k in range(4)) / 4)[:, 0].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# ---------------------------------------------------------------- 第二層與規則
def stack_features(logit, thermal, frames):
    rel = np.zeros_like(logit)
    for f in np.unique(frames):
        mk = frames == f
        rel[mk] = logit[mk] - np.median(logit[mk])
    return np.column_stack([logit, rel, thermal]).astype(np.float64)


def fit_lr(X, y, w, l2=1.0, iters=50):
    """加權、L2 的邏輯迴歸（Newton 法）。回傳 (mu, sd, coef)；coef[0] 是截距。"""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    R = l2 * np.eye(len(b))
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        g = Z.T @ (w * (p - y)) + R @ b
        Hm = (Z * (w * p * (1 - p))[:, None]).T @ Z + R
        step = np.linalg.solve(Hm, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(mu=mu.tolist(), sd=sd.tolist(), coef=b.tolist())


def predict_lr(lr, X):
    Z = np.column_stack([np.ones(len(X)), (X - np.array(lr["mu"])) / np.array(lr["sd"])])
    return 1 / (1 + np.exp(-np.clip(Z @ np.array(lr["coef"]), -30, 30)))


def group_weights(groups):
    """每組總權重相同，避免 G02／G04 主導。"""
    c = collections.Counter(groups)
    return np.array([1.0 / c[g] for g in groups]) * len(c)


def decide(score, frames, thr, k):
    """score ≥ thr，且（k>0 時）在同張影像排前 k。"""
    keep = score >= thr
    if k:
        for f in np.unique(frames[keep]):
            idx = np.flatnonzero((frames == f) & keep)
            if len(idx) > k:
                keep[idx[np.argsort(-score[idx])[k:]]] = False
    return keep


def f1(keep, y):
    tp = int((keep & (y == 1)).sum())
    return 2 * tp / max(keep.sum() + y.sum(), 1), tp, int(keep.sum())


def select_rule(score, y, groups, frames):
    """在 G01～G04 上找讓各組 F1 平均最高的 (門檻, k)。"""
    best = None
    for k in (0, 1, 2, 3):
        for thr in THR_GRID:
            fs = []
            for g in POS_GROUPS:
                mk = groups == g
                fs.append(f1(decide(score[mk], frames[mk], thr, k), y[mk])[0])
            if best is None or np.mean(fs) > best[0] + 1e-9:
                best = (float(np.mean(fs)), float(thr), k)
    return dict(mean_f1=best[0], thr=best[1], k=best[2])


def report(name, score, y, groups, frames, rule):
    out = ["%-26s 門檻 %.4f k=%d" % (name, rule["thr"], rule["k"])]
    fs = []
    for g in POS_GROUPS:
        mk = groups == g
        v, tp, npred = f1(decide(score[mk], frames[mk], rule["thr"], rule["k"]), y[mk])
        fs.append(v)
        out.append("  %s F1 %.3f（GT %3d、預測 %4d、對 %3d）" % (g, v, y[mk].sum(), npred, tp))
    mk = groups == "REST"
    nfp = int(decide(score[mk], frames[mk], rule["thr"], rule["k"]).sum())
    out.append("  REST 誤報 %d 個／%d 張影像" % (nfp, len(np.unique(frames[mk]))))
    out.append("  G01～G04 平均 F1 %.3f" % np.mean(fs))
    return "\n".join(out)


def auc(score, y):
    from scipy.stats import rankdata
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    if not npos or not nneg:
        return float("nan")
    r = rankdata(score)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def split_diag(name, score, y, groups, frames, use=POS_GROUPS):
    """把問題拆兩半：(a) 有 hotspot 的影像裡，分數最高的模組是不是 hotspot；(b) 影像最高分能不能分出「這張有沒有 hotspot」。"""
    out = []
    for g in use:
        mk = groups == g
        fr, s, yy = frames[mk], score[mk], y[mk]
        hit = n_hs = 0
        fmax, fy = [], []
        for f in np.unique(fr):
            j = fr == f
            fmax.append(s[j].max())
            fy.append(int(yy[j].max()))
            if yy[j].max():
                n_hs += 1
                hit += int(yy[j][np.argmax(s[j])])
        out.append("  %-24s %s 影像內第 1 名是 hotspot %3d/%3d（%.2f）｜整張有無 hotspot AUC %.3f（有 %d／無 %d 張）" % (
            name, g, hit, n_hs, hit / max(n_hs, 1), auc(np.array(fmax), np.array(fy)), sum(fy), len(fy) - sum(fy)))
    return "\n".join(out)


def detector_scores(cache):
    """附的偵測器（IR TTA，混合提交用的那份）在 G01／G03 GT 模組上的 hotspot 信心（IoU ≥ 0.5 取最大）。
    偵測器訓練時看過這些影像，數字偏高，只當參考。"""
    lab_dir = os.path.join(ROOT, "outputs", "val_split", "tta_wbf", "detect", "test_IR", "labels")
    if not os.path.isdir(lab_dir):
        return None
    W, H = 640, 512
    score = np.full(len(cache["y"]), np.nan)
    polys = {}
    for sid in np.unique(cache["frame"][np.isin(cache["group"], ["G01", "G03"])]):
        d = json.load(open(os.path.join(TR, "label", sid + ".json"), encoding="utf-8"))
        polys[sid] = [np.array(s["points"], float) for s in d["shapes"] if s["label"] in ("hotspot", "solar_panel")]
    for sid, ps in polys.items():
        idx = np.flatnonzero(cache["frame"] == sid)
        bs = []
        p = os.path.join(lab_dir, sid + ".txt")
        if os.path.exists(p):
            for line in open(p):
                v = line.split()
                if int(float(v[0])) != 1:  # 0 crack, 1 hotspot, 2 solar_panel
                    continue
                xc, yc, w, h, c = map(float, v[1:6])
                bs.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H, c))
        for i, P in zip(idx, ps):
            a = (*P.min(0), *P.max(0))
            best = 0.0
            for b in bs:
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                if u > 0 and inter / u >= 0.5:
                    best = max(best, b[4])
            score[i] = best
    return score


# ---------------------------------------------------------------- 指令
def cmd_cv(args):
    cache = build_train_cache()
    y, frames = cache["y"].astype(np.int64), cache["frame"]
    groups = np.where(np.isin(cache["group"], POS_GROUPS), cache["group"], "REST").astype("<U8")
    oof = os.path.join(WORK, "oof_logit.npy")
    if os.path.exists(oof) and not args.retrain:
        logit = np.load(oof)
    else:
        logit = np.zeros(len(y), np.float32)
        for fold in FOLDS:
            t0 = time.time()
            tr = groups != fold
            print("[%s] 訓練 %d 個模組（hotspot %d）" % (fold, tr.sum(), y[tr].sum()), flush=True)
            m = train_cnn(cache["crops"][tr], y[tr], frames[tr])
            logit[~tr] = predict_cnn(m, cache["crops"][~tr])
            print("[%s] 完成 %.0f 秒" % (fold, time.time() - t0), flush=True)
        np.save(oof, logit)

    X = stack_features(logit, cache["thermal"], frames)
    # 第二層也留一組：預測 fold 時，只用其他組的 OOF 特徵擬合
    s_lr = np.zeros(len(y))
    for fold in FOLDS:
        tr = groups != fold
        lr = fit_lr(X[tr], y[tr], group_weights(groups[tr]))
        s_lr[~tr] = predict_lr(lr, X[~tr])
    s_cnn = 1 / (1 + np.exp(-logit.astype(np.float64)))
    # 熱特徵單獨（不需訓練；轉成 0～1 只是為了共用門檻格點）
    s_th = 1 / (1 + np.exp(-(cache["thermal"][:, 0] - 1.5)))

    lines = []
    rules = {}
    for name, s in (("CNN（留一組）", s_cnn), ("熱特徵 t_glob（免訓練）", s_th), ("CNN＋熱特徵 LR（留一組）", s_lr)):
        rule = select_rule(s, y, groups, frames)
        rules[name] = rule
        lines.append(report(name, s, y, groups, frames, rule))
    # 門檻固定、不在測試組上調：用「其他三組」選的規則套到第四組，看規則能不能搬過去
    lines.append("\n規則也留一組（門檻／k 只用其他 G 組選，再套到該組）：")
    for name, s in (("CNN（留一組）", s_cnn), ("CNN＋熱特徵 LR（留一組）", s_lr)):
        fs = []
        for g in POS_GROUPS:
            others = [x for x in POS_GROUPS if x != g]
            best = None
            for k in (0, 1, 2, 3):
                for thr in THR_GRID:
                    v = np.mean([f1(decide(s[groups == o], frames[groups == o], thr, k), y[groups == o])[0] for o in others])
                    if best is None or v > best[0] + 1e-9:
                        best = (v, thr, k)
            mk = groups == g
            fs.append(f1(decide(s[mk], frames[mk], best[1], best[2]), y[mk])[0])
            lines.append("  %-24s %s：門檻 %.4f k=%d → F1 %.3f" % (name, g, best[1], best[2], fs[-1]))
        lines.append("  %-24s 平均 %.3f" % (name, np.mean(fs)))

    lines.append("\n拆成兩半看：")
    for name, s in (("CNN（留一組）", s_cnn), ("熱特徵 t_glob（免訓練）", s_th), ("CNN＋熱特徵 LR（留一組）", s_lr)):
        lines.append(split_diag(name, s, y, groups, frames))
    det = detector_scores(cache)
    if det is not None:
        lines.append(split_diag("偵測器（看過；偏高）", np.nan_to_num(det), y, groups, frames, use=["G01", "G03"]))
        lines.append("\n附的偵測器（IR TTA；看過這些影像，偏高）vs LR，在 G01／G03：")
        for g in ("G01", "G03"):
            mk = groups == g
            for name, s, thr, k in (("偵測器 門檻 0.25（提交用）", det, 0.25, 0), ("LR 選出的規則", s_lr, rules["CNN＋熱特徵 LR（留一組）"]["thr"],
                                                                         rules["CNN＋熱特徵 LR（留一組）"]["k"])):
                v, tp, npred = f1(decide(s[mk], frames[mk], thr, k), y[mk])
                lines.append("  %s %-24s F1 %.3f（GT %d、預測 %d、對 %d）" % (g, name, v, y[mk].sum(), npred, tp))

    lr_all = fit_lr(X, y, group_weights(groups))
    lines.append("\nLR 係數（標準化後）：" + "、".join("%s %+.2f" % (n, c) for n, c in zip(["截距"] + FEATS, lr_all["coef"])))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(WORK, "cv_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(WORK, "cv_rule.json"), "w", encoding="utf-8") as f:
        json.dump(dict(lr=lr_all, rule=rules["CNN＋熱特徵 LR（留一組）"]), f, ensure_ascii=False, indent=1)
    np.savez(os.path.join(WORK, "oof_scores.npz"), s_cnn=s_cnn, s_th=s_th, s_lr=s_lr, y=y, group=groups, frame=frames)


def cmd_train(args):
    cache = build_train_cache()
    rule_path = os.path.join(WORK, "cv_rule.json")
    if not os.path.exists(rule_path):
        raise SystemExit("先跑 cv（LR 與規則來自留一組的 OOF）")
    m = train_cnn(cache["crops"], cache["y"].astype(np.int64), cache["frame"])
    rule = json.load(open(rule_path, encoding="utf-8"))
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    torch.save(dict(state=m.state_dict(), **rule), WEIGHTS)
    print("已存", WEIGHTS)


def cmd_apply(args):
    ck = torch.load(WEIGHTS, map_location=dev, weights_only=False)
    m = make_model(pretrained=False)
    m.load_state_dict(ck["state"])
    thr = args.thr if args.thr is not None else ck["rule"]["thr"]
    k = args.k if args.k is not None else ck["rule"]["k"]
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    reasons = collections.Counter(o.get("reason") for v in sub.values() for o in v if o["label"] == "hotspot" and o.get("reason"))
    default_reason = reasons.most_common(1)[0][0]
    st = collections.Counter()
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        cand = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        if not cand:
            continue
        if args.skip_color:
            raw = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_COLOR)
            if ir_is_color(raw):
                st["偽彩色影像略過"] += 1
                continue
        g = read_gray(os.path.join(args.ir_dir, os.path.basename(key)))
        crops, th = frame_features(g, [objs[i]["points"] for i in cand])
        fr = np.zeros(len(cand), dtype=object)
        X = stack_features(predict_cnn(m, crops), th, fr)
        s = predict_lr(ck["lr"], X)
        was = np.array([objs[i]["label"] == "hotspot" for i in cand])
        if args.mode == "relocate":  # 張數與每張個數照偵測器，只換成分類器排名前 m 的模組；reason 依分數順序搬過去
            m_hs = int(was.sum())
            if m_hs == 0:
                continue
            keep = np.zeros(len(cand), bool)
            keep[np.argsort(-s)[:m_hs]] = True
            old = [objs[cand[j]].get("reason") or default_reason for j in np.flatnonzero(was)[np.argsort(-s[was])]]
            new_idx = np.flatnonzero(keep)[np.argsort(-s[keep])]
            moved = {}
            for j, r in zip(new_idx, old):
                moved[j] = r
            for j, i in enumerate(cand):
                o = objs[i]
                if keep[j]:
                    if not was[j]:
                        st["新位置（原本 solar_panel）"] += 1
                    else:
                        st["hotspot 位置不變"] += 1
                    objs[i] = {"label": "hotspot", "points": o["points"], "reason": moved[j]}
                elif was[j]:
                    objs[i] = {"label": "solar_panel", "points": o["points"]}
                    st["原 hotspot 改成 solar_panel"] += 1
            st["hotspot 之後"] += int(keep.sum())
            st["有 hotspot 的影像"] += 1
            st["影像內第 1 名換人"] += int(not was[np.argmax(s)])
            continue
        if args.mode == "replace":
            keep = decide(s, fr, thr, k)
        elif args.mode == "filter":  # 只能刪偵測器的 hotspot，不新增
            keep = decide(np.where(was, s, -1.0), fr, thr, k)
        else:  # add：偵測器的 hotspot 全留，另外加分類器很有把握的
            keep = was | decide(np.where(was, -1.0, s), fr, thr, k)
        for j, i in enumerate(cand):
            o = objs[i]
            if keep[j] and not was[j]:
                objs[i] = {"label": "hotspot", "points": o["points"], "reason": default_reason}
                st["新增 hotspot（原本 solar_panel）"] += 1
            elif was[j] and not keep[j]:
                objs[i] = {"label": "solar_panel", "points": o["points"]}
                st["hotspot 改成 solar_panel"] += 1
            elif was[j]:
                st["hotspot 保留"] += 1
        st["hotspot 之後"] += int(keep.sum())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("模式 %s、門檻 %.3f、k=%d；新增的 hotspot 用 reason：%s" % (args.mode, thr, k, default_reason))
    for kk, n in st.items():
        print("  %-28s %6d" % (kk, n))
    print("已寫入", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cv")
    c.add_argument("--retrain", action="store_true", help="忽略已存的 OOF logit，重新訓練各 fold")
    sp.add_parser("train")
    a = sp.add_parser("apply")
    a.add_argument("--sub", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--ir-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"), help="灰階 IR（偽彩色已轉換）")
    a.add_argument("--skip-color", action="store_true", help="偽彩色 IR 影像不動（分類器只在灰階 train 上訓練過）")
    a.add_argument("--data-root", default=os.path.join(ROOT, "data"), help="submission 的 key 相對於這裡（判斷偽彩色用）")
    a.add_argument("--mode", choices=["relocate", "replace", "filter", "add"], default="replace")
    a.add_argument("--thr", type=float, default=None, help="預設用 cv 選出的門檻")
    a.add_argument("--k", type=int, default=None, help="每張最多幾個；0 = 不限；預設用 cv 選出的")
    args = ap.parse_args()
    {"cv": cmd_cv, "train": cmd_train, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
