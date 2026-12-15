# -*- coding: utf-8 -*-
"""module_cls 的外部資料版：先用公開的太陽能熱影像資料集預訓練 CNN，再用 train 微調。
熱特徵、第二層邏輯迴歸、規則、留一組驗證都沿用 tools/module_cls.py，只換 CNN 的起點（和可選的混合訓練）。

為什麼：train 的 444 個 hotspot 標註只有約 7 片實體模組（problem.md P15），監督式模型學不到能推廣到新案場的特徵；
「這張影像有沒有 hotspot」留一組 AUC 只有 0.59～0.99。外部資料有上萬片、十幾座電廠的實體瑕疵。

外部資料（競賽規則允許，最終報告要寫名稱、來源、授權、用途）：
  - PVF-10（Wang et al., Applied Energy 376:124187, 2024；github.com/wangbobby1026/PVF-Dataset；非商業研究免費、須引用）
    5,579 張無人機熱影像模組裁切、8 座電廠、10 類。用 PVF_10_Ori（原始大小約 60×100，DJI ironbow 偽彩色，
    和測試集偽彩色案場同一種調色盤）→ 和測試流程一樣用 ir_gray.to_gray 轉灰階。
    注意：train／test 資料夾的編號順序不同（train/01 是 bottom dirt、test/01 是 substring open circuit），一律用名稱對應。
  - InfraredSolarModules（Raptor Maps, ICLR 2020 AI4Earth workshop；github.com/RaptorMaps/InfraredSolarModules；MIT）
    20,000 張 24×40 灰階模組裁切、12 類。沒有官方切分，編號尾數 0 當驗證。

裁切：外部資料本身就是模組的外接矩形，四周鏡射補 PAD 後拉成 SIZE×SIZE，和 module_cls.frame_features 的樣子一致。
外部資料不做逐張亮度拉伸：偽彩色調色盤本身就是依整張影像的溫度範圍上色，轉灰階後已接近「整張影像拉伸」。

    python tools/module_cls_ext.py prep                                   # 讀外部資料 → outputs/module_cls_ext/ext_cache.npz
    python tools/module_cls_ext.py pretrain --data pvf  --out weights/ext_pre_pvf.pt
    python tools/module_cls_ext.py pretrain --data both --out weights/ext_pre_both.pt
    python tools/module_cls_ext.py cv --tag imagenet --init imagenet      # 基準（等同 module_cls cv）
    python tools/module_cls_ext.py cv --tag pvf --init weights/ext_pre_pvf.pt
    python tools/module_cls_ext.py cv --tag both_mix --init weights/ext_pre_both.pt --mix 0.5
    python tools/module_cls_ext.py summary                                # 各 tag 並排比較
    python tools/module_cls_ext.py train --tag both_mix                   # 用全部 train 訓練 → weights/module_cls_ext_both_mix.pt
    python tools/module_cls_ext.py score --weights weights/module_cls_ext_both_mix.pt \
        --sub outputs/rs_quadall_rules/submission.json --out outputs/module_cls_ext/scores_both_mix.json

灰階 IR 的 MIL 版（mil-cv／mil-train，2026-11-30）：
  為什麼：外部預訓練在灰階案場不適用——外部資料每片熱異常都標，本資料集每張只標 1～2 片（G04 約 146 片偏熱沒標）；
  而舊版分類器「哪一片」已經很準（G04 215/215），弱點是「這張有沒有」（AUC 0.59～0.99）。
  做法：一次看整張影像的所有模組，兩個頭分開學——
    模組頭：同一張影像內的排序（listwise：標註的那片分數要最高），對應「每張只標 1～2 片」的標註習慣；
    影像頭：attention pooling＋max pooling＋熱特徵統計＋模組分數的最高值與落差 → 這張有沒有 hotspot。
  輸出給 mv_fill 的模組機率 = P(這張有) × exp(s_i − max s)，同一張影像最高的那片就是 P(這張有)。
  外部資料只當 backbone 起點（--init），微調只用 train 的標註，避開標註習慣衝突。train 的 IR 都是灰階，所以只用在灰階（mv_fill --gray-*）。

    python tools/module_cls_ext.py mil-cv --tag mil_cnx --init weights/ext_pre_both_cnx.pt   # 留一組，約 30～60 分鐘（A100）
    python tools/module_cls_ext.py summary                                                     # 和 cnx_mix、imagenet 並排比較
    python tools/module_cls_ext.py mil-train --tag mil_cnx                                     # → weights/module_cls_ext_mil_cnx.pt
    python tools/module_cls_ext.py score --weights weights/module_cls_ext_mil_cnx.pt \
        --sub <和 cnx_mix 分數同一份 submission> --out outputs/module_cls_ext/scores_mil_cnx.json
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # PVF-10 的 GeoTIFF 標籤會讓 OpenCV 洗版

import argparse
import collections
import glob
import json
import re
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import module_cls as mc  # noqa: E402
from ir_gray import is_color  # noqa: E402

ROOT = mc.ROOT
EXT = os.path.join(ROOT, "data", "external")
WORK = os.path.join(ROOT, "outputs", "module_cls_ext")
dev = mc.dev
SIZE, PAD = mc.SIZE, mc.PAD

PVF_CLASSES = ["bottom dirt", "break", "Debris cover", "junction box heat", "hot cell", "shadow",
               "short circuit panel", "string short circuit", "substring open circuit", "healthy panel"]
ISM_CLASSES = ["Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi", "Hot-Spot", "Hot-Spot-Multi",
               "No-Anomaly", "Offline-Module", "Shadowing", "Soiling", "Vegetation"]
# 二元標籤：1 = 電性／破損造成的熱異常（train 的 hotspot 包含單點、旁路二極體亮帶、板破損多塊熱電池片）；
# 0 = 正常或非瑕疵的溫度變化（陰影、植被、底部髒污）；-1 = 不確定是否會被標成 hotspot，不算二元 loss（細類別照算）。
PVF_BIN = {"break": 1, "hot cell": 1, "short circuit panel": 1, "string short circuit": 1, "substring open circuit": 1,
           "healthy panel": 0, "bottom dirt": 0, "shadow": 0, "Debris cover": -1, "junction box heat": -1}
ISM_BIN = {"Cell": 1, "Cell-Multi": 1, "Cracking": 1, "Diode": 1, "Diode-Multi": 1, "Hot-Spot": 1, "Hot-Spot-Multi": 1,
           "Offline-Module": 1, "No-Anomaly": 0, "Shadowing": 0, "Vegetation": 0, "Soiling": -1}
SRC_PVF, SRC_ISM = 0, 1


# ---------------------------------------------------------------- 外部資料
def ext_crop(g):
    """模組裁切（灰階）→ SIZE×SIZE：模組佔中間 1/(1+2·PAD)，四周用鏡射補滿。
    train 的裁切四周是相鄰的模組（不是黑色），補黑會讓模型用「黑邊＝外部資料」偷懶，鏡射比較接近相鄰模組的樣子。"""
    inner = int(round(SIZE / (1 + 2 * PAD)))
    m = (SIZE - inner) // 2
    r = cv2.resize(g, (inner, inner), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(r, m, SIZE - inner - m, m, SIZE - inner - m, cv2.BORDER_REFLECT)


def read_any_gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)  # 偽彩色 → 亮度，和 ir_gray.to_gray 相同；灰階影像不變


def load_pvf(root, version):
    base = os.path.join(root, "PVF-10", "PVF_10_" + version)
    if not os.path.isdir(base):
        raise SystemExit("找不到 %s（先解壓 PVF-10.zip 到 %s）" % (base, root))
    C, F, S, n_color = [], [], [], 0
    for split in ("train", "test"):
        for d in sorted(glob.glob(os.path.join(base, split, "*"))):
            name = re.sub(r"^\d+", "", os.path.basename(d)).strip()
            if name not in PVF_CLASSES:
                raise SystemExit("PVF-10 有未知類別：%s" % d)
            for p in sorted(glob.glob(os.path.join(d, "*"))):
                if os.path.splitext(p)[1].lower() not in (".tif", ".tiff", ".png", ".jpg"):
                    continue
                raw = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                n_color += int(is_color(raw))
                C.append(ext_crop(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)))
                F.append(PVF_CLASSES.index(name))
                S.append(split)
    print("PVF-10（%s）%d 張，偽彩色 %d 張" % (version, len(C), n_color), flush=True)
    return C, F, S


def load_ism(root):
    base = os.path.join(root, "InfraredSolarModules")
    meta = json.load(open(os.path.join(base, "module_metadata.json"), encoding="utf-8"))
    C, F, S = [], [], []
    for k in sorted(meta, key=int):
        C.append(ext_crop(read_any_gray(os.path.join(base, meta[k]["image_filepath"]))))
        F.append(ISM_CLASSES.index(meta[k]["anomaly_class"]))
        S.append("test" if int(k) % 10 == 0 else "train")
    print("InfraredSolarModules %d 張" % len(C), flush=True)
    return C, F, S


def load_ext():
    path = os.path.join(WORK, "ext_cache.npz")
    if not os.path.exists(path):
        raise SystemExit("先跑 prep")
    d = np.load(path)
    return {k: d[k] for k in d.files}


def cmd_prep(args):
    t0 = time.time()
    pc, pf, ps = load_pvf(os.path.join(args.ext_root, "pvf10"), args.pvf_version)
    ic, if_, is_ = load_ism(os.path.join(args.ext_root, "ism"))
    src = np.array([SRC_PVF] * len(pc) + [SRC_ISM] * len(ic), np.int8)
    fine = np.array(pf + if_, np.int16)
    binl = np.array([PVF_BIN[PVF_CLASSES[f]] for f in pf] + [ISM_BIN[ISM_CLASSES[f]] for f in if_], np.int8)
    allc = np.stack(pc + ic)
    os.makedirs(WORK, exist_ok=True)
    np.savez(os.path.join(WORK, "ext_cache.npz"), crops=allc, src=src, fine=fine, bin=binl, split=np.array(ps + is_))
    for s, names in ((SRC_PVF, PVF_CLASSES), (SRC_ISM, ISM_CLASSES)):
        mk = src == s
        c = collections.Counter(fine[mk].tolist())
        print("  " + "、".join("%s %d" % (names[i], c[i]) for i in range(len(names))))
    print("二元標籤：正 %d、負 %d、不算 %d；%.0f 秒" % ((binl == 1).sum(), (binl == 0).sum(), (binl == -1).sum(), time.time() - t0))
    # 存幾張樣本，確認裁切長相和 train 的一致
    cache = os.path.join(mc.WORK, "train_cache.npz")
    rows = []
    for s in (SRC_PVF, SRC_ISM):
        idx = np.flatnonzero(src == s)
        rows.append(np.concatenate(list(allc[idx[::max(1, len(idx) // 12)][:12]]), 1))
    if os.path.exists(cache):
        tc = np.load(cache)["crops"]
        rows.append(np.concatenate(list(tc[::max(1, len(tc) // 12)][:12]), 1))
    cv2.imwrite(os.path.join(WORK, "ext_samples.png"), np.concatenate(rows, 0))
    print("樣本：", os.path.join(WORK, "ext_samples.png"), "（第 1 列 PVF-10、第 2 列 ISM、第 3 列 train）")


# ---------------------------------------------------------------- 模型
class Net(nn.Module):
    """backbone ＋ 三個頭：bin（hotspot 與否，微調和推論用這個）、PVF-10 細類別、ISM 細類別。"""

    def __init__(self, arch="resnet18", imagenet=True):
        super().__init__()
        w = "IMAGENET1K_V1" if imagenet else None
        if arch.startswith("resnet"):
            m = getattr(torchvision.models, arch)(weights=w)
            d = m.fc.in_features
            m.fc = nn.Identity()
        elif arch == "convnext_tiny":
            m = torchvision.models.convnext_tiny(weights=w)
            d = m.classifier[2].in_features
            m.classifier[2] = nn.Identity()
        else:
            raise SystemExit("不支援的 arch：" + arch)
        self.arch = arch
        self.body = m
        self.bin = nn.Linear(d, 1)
        self.pvf = nn.Linear(d, len(PVF_CLASSES))
        self.ism = nn.Linear(d, len(ISM_CLASSES))

    def forward(self, x):  # (N,1)，和 module_cls.predict_cnn 相容
        return self.bin(self.body(x))

    def heads(self, x):
        f = self.body(x)
        return self.bin(f), self.pvf(f), self.ism(f)


def build(init, arch):
    if init == "imagenet":
        return Net(arch, True).to(dev)
    ck = torch.load(init, map_location=dev, weights_only=False)
    m = Net(ck["arch"], False)
    m.load_state_dict(ck["state"])
    return m.to(dev)


def augment(xb):
    if torch.rand(1) < 0.5:
        xb = xb.flip(3)
    if torch.rand(1) < 0.5:
        xb = xb.flip(2)
    xb = torch.rot90(xb, int(torch.randint(0, 4, (1,))), (2, 3))
    n = len(xb)
    return xb * (1 + 0.5 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)) + 0.5 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)


@torch.no_grad()
def predict_heads(m, crops):
    m.eval()
    B, P, I = [], [], []
    for i in range(0, len(crops), 512):
        b, p, q = m.heads(mc.to_t(crops[i:i + 512]))
        B.append(b[:, 0].float().cpu().numpy())
        P.append(p.float().cpu().numpy())
        I.append(q.float().cpu().numpy())
    return np.concatenate(B), np.concatenate(P), np.concatenate(I)


def ext_eval(m, ext):
    """外部資料驗證切分：二元 AUC（不算 -1）與細類別正確率。PVF-10 的 test 是它自己的電廠／偽彩色，可當「新案場」參考。"""
    out = {}
    for s, name in ((SRC_PVF, "pvf"), (SRC_ISM, "ism")):
        mk = (ext["src"] == s) & (ext["split"] == "test")
        if not mk.any():
            continue
        b, p, q = predict_heads(m, ext["crops"][mk])
        yb = ext["bin"][mk]
        ok = yb >= 0
        out[name + "_bin_auc"] = float(mc.auc(b[ok], yb[ok].astype(np.int64)))
        logits = p if s == SRC_PVF else q
        out[name + "_fine_acc"] = float((logits.argmax(1) == ext["fine"][mk]).mean())
    return out


# ---------------------------------------------------------------- 預訓練
def cmd_pretrain(args):
    ext = load_ext()
    use = {"pvf": [SRC_PVF], "ism": [SRC_ISM], "both": [SRC_PVF, SRC_ISM]}[args.data]
    tr = np.flatnonzero(np.isin(ext["src"], use) & (ext["split"] == "train"))
    # 依（來源, 細類別）的 1/sqrt(數量) 抽樣：少數類別多看幾次，但不完全拉平
    key = ext["src"][tr].astype(np.int64) * 100 + ext["fine"][tr]
    cnt = collections.Counter(key.tolist())
    w = np.array([1 / np.sqrt(cnt[k]) for k in key])
    w /= w.sum()
    yb = ext["bin"][tr]
    pos_w = float((yb == 0).sum()) / max(int((yb == 1).sum()), 1)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    m = Net(args.arch, True).to(dev)
    bs = args.bs
    steps = args.epochs * ((len(tr) + bs - 1) // bs)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=dev), reduction="none")
    ce = nn.CrossEntropyLoss(reduction="none")
    print("預訓練 %s／%s：%d 張、%d epoch、正負比權重 %.2f" % (args.arch, args.data, len(tr), args.epochs, pos_w), flush=True)
    t0 = time.time()
    hist = []
    for ep in range(args.epochs):
        m.train()
        idx = tr[rng.choice(len(tr), len(tr), p=w)]
        tot = 0.0
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            xb = augment(mc.to_t(ext["crops"][j]))
            b, p, q = m.heads(xb)
            yb_t = torch.from_numpy(ext["bin"][j].astype(np.float32)).to(dev)
            sv = torch.from_numpy(ext["src"][j].astype(np.int64)).to(dev)
            fn = torch.from_numpy(ext["fine"][j].astype(np.int64)).to(dev)
            ok = (yb_t >= 0).float()
            loss = (bce(b[:, 0], yb_t.clamp(min=0)) * ok).sum() / ok.sum().clamp(min=1)
            for s, logits in ((SRC_PVF, p), (SRC_ISM, q)):
                mk = sv == s
                if mk.any():
                    loss = loss + ce(logits[mk], fn[mk]).sum() / len(j)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        msg = "  ep%02d loss %.4f %.0f 秒" % (ep, tot / len(idx), time.time() - t0)
        if ep % 5 == 4 or ep == args.epochs - 1:
            ev = ext_eval(m, ext)
            hist.append(dict(ep=ep, **ev))
            msg += "｜" + "、".join("%s %.3f" % kv for kv in ev.items())
        print(msg, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(dict(arch=args.arch, state=m.state_dict(), data=args.data, hist=hist), args.out)
    print("已存", args.out)


# ---------------------------------------------------------------- 微調（同 module_cls.train_cnn，可加外部資料一起訓練）
def finetune(crops, y, frames, init, arch, ext=None, mix=0.0, epochs=mc.EPOCHS, lr=3e-4, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    by_frame = collections.defaultdict(list)
    for i, f in enumerate(frames):
        by_frame[f].append(i)
    pos = np.flatnonzero(y == 1)
    negs = [np.array([i for i in idx if y[i] == 0]) for idx in by_frame.values()]
    n_ep = len(pos) + sum(min(len(n), mc.NEG_PER_FRAME) for n in negs)
    bs = 64
    m = build(init, arch)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((n_ep + bs - 1) // bs), pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(n_ep - len(pos)) / max(len(pos), 1)], device=dev))
    ext_lossf = nn.BCEWithLogitsLoss()
    if mix > 0:  # 外部資料：正負各半（只用二元標籤明確的、train 切分）
        ok = (ext["split"] == "train") & (ext["bin"] >= 0)
        e_pos, e_neg = np.flatnonzero(ok & (ext["bin"] == 1)), np.flatnonzero(ok & (ext["bin"] == 0))
        n_mix = max(1, int(round(bs * mix)))
    for ep in range(epochs):
        m.train()
        neg = np.concatenate([n if len(n) <= mc.NEG_PER_FRAME else rng.choice(n, mc.NEG_PER_FRAME, replace=False) for n in negs if len(n)])
        idx = rng.permutation(np.concatenate([pos, neg]))
        tot = 0.0
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            xb = augment(mc.to_t(crops[j]))
            yb = torch.from_numpy(y[j].astype(np.float32)).to(dev)[:, None]
            loss = lossf(m(xb), yb)
            if mix > 0:
                k = np.concatenate([rng.choice(e_pos, n_mix // 2 + n_mix % 2), rng.choice(e_neg, n_mix // 2)])
                xe = augment(mc.to_t(ext["crops"][k]))
                ye = torch.from_numpy(ext["bin"][k].astype(np.float32)).to(dev)[:, None]
                loss = loss + mix * ext_lossf(m(xe), ye)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        print("    ep%d loss %.4f" % (ep, tot / len(idx)), flush=True)
    return m


# ---------------------------------------------------------------- 評估
def frame_stats(score, y, frames, mk):
    fr, s, yy = frames[mk], score[mk], y[mk]
    fmax, fy, hit, nh = [], [], 0, 0
    for f in np.unique(fr):
        j = fr == f
        fmax.append(s[j].max())
        fy.append(int(yy[j].max()))
        if yy[j].max():
            nh += 1
            hit += int(yy[j][np.argmax(s[j])])
    return float(mc.auc(np.array(fmax), np.array(fy))), hit, nh


def evaluate(named, y, groups, frames):
    """回傳 (報告文字, 指標 dict)。指標：
    rule_logo_f1 —— 門檻／k 只用其他 G 組選再套到該組的平均 F1（最誠實，舊版 module_cls LR = 0.517 左右）；
    frame_auc_<G> —— 該組內「這張有沒有 hotspot」的 AUC；frame_auc_pool —— 所有組（含 REST）混在一起的 AUC（各案場比例不同，要能用同一個門檻）；
    top1_<G> —— 有 hotspot 的影像中，分數最高的模組是 hotspot 的比例。"""
    lines, metrics = [], {}
    for name, s in named:
        rule = mc.select_rule(s, y, groups, frames)
        lines.append(mc.report(name, s, y, groups, frames, rule))
    lines.append("\n規則也留一組（門檻／k 只用其他 G 組選，再套到該組）：")
    for name, s in named:
        fs = []
        for g in mc.POS_GROUPS:
            others = [x for x in mc.POS_GROUPS if x != g]
            best = None
            for k in (0, 1, 2, 3):
                for thr in mc.THR_GRID:
                    v = np.mean([mc.f1(mc.decide(s[groups == o], frames[groups == o], thr, k), y[groups == o])[0] for o in others])
                    if best is None or v > best[0] + 1e-9:
                        best = (v, thr, k)
            mk = groups == g
            fs.append(mc.f1(mc.decide(s[mk], frames[mk], best[1], best[2]), y[mk])[0])
            lines.append("  %-26s %s：門檻 %.4f k=%d → F1 %.3f" % (name, g, best[1], best[2], fs[-1]))
        lines.append("  %-26s 平均 %.3f" % (name, np.mean(fs)))
        metrics.setdefault(name, {})["rule_logo_f1"] = float(np.mean(fs))
        metrics[name].update({"rule_logo_f1_" + g: float(v) for g, v in zip(mc.POS_GROUPS, fs)})
    lines.append("\n拆成兩半看（影像內第 1 名是不是 hotspot｜這張有沒有 hotspot 的 AUC）：")
    for name, s in named:
        for g in mc.POS_GROUPS:
            a, hit, nh = frame_stats(s, y, frames, groups == g)
            metrics[name]["frame_auc_" + g] = a
            metrics[name]["top1_" + g] = hit / max(nh, 1)
            lines.append("  %-26s %s 第 1 名 %3d/%3d（%.2f）｜有無 AUC %.3f" % (name, g, hit, nh, hit / max(nh, 1), a))
        a, _, _ = frame_stats(s, y, frames, np.ones(len(y), bool))
        metrics[name]["frame_auc_pool"] = a
        lines.append("  %-26s 全部組混在一起的有無 AUC %.3f" % (name, a))
    return "\n".join(lines), metrics


def lr_logo(logit, thermal, y, groups, frames):
    X = mc.stack_features(logit, thermal, frames)
    s = np.zeros(len(y))
    for fold in mc.FOLDS:
        tr = groups != fold
        lr = mc.fit_lr(X[tr], y[tr], mc.group_weights(groups[tr]))
        s[~tr] = mc.predict_lr(lr, X[~tr])
    return s, mc.fit_lr(X, y, mc.group_weights(groups))


def cmd_cv(args):
    out_dir = os.path.join(WORK, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    cache = mc.build_train_cache()
    y, frames, crops = cache["y"].astype(np.int64), cache["frame"], cache["crops"]
    groups = np.where(np.isin(cache["group"], mc.POS_GROUPS), cache["group"], "REST").astype("<U8")
    ext = load_ext() if (args.mix > 0 or os.path.exists(os.path.join(WORK, "ext_cache.npz"))) else None
    cfg = dict(init=args.init, arch=args.arch, mix=args.mix, epochs=args.epochs, lr=args.lr)
    json.dump(cfg, open(os.path.join(out_dir, "cv_config.json"), "w", encoding="utf-8"), indent=1)

    named = []
    ext_fold = {}
    if args.init != "imagenet":  # 預訓練模型直接用（完全沒看過 train）：最接近「全新案場」的情況
        m0 = build(args.init, args.arch)
        z = mc.predict_cnn(m0, crops)
        named.append(("預訓練直接用（零樣本）", 1 / (1 + np.exp(-z.astype(np.float64)))))
        named.append(("零樣本＋熱特徵 LR", lr_logo(z, cache["thermal"], y, groups, frames)[0]))
        if ext is not None:
            ext_fold["zero_shot"] = ext_eval(m0, ext)
        del m0
    logit = np.zeros(len(y), np.float32)
    for fold in mc.FOLDS:
        t0 = time.time()
        tr = groups != fold
        print("[%s] 微調 %d 個模組（hotspot %d）" % (fold, tr.sum(), y[tr].sum()), flush=True)
        m = finetune(crops[tr], y[tr], frames[tr], args.init, args.arch, ext, args.mix, args.epochs, args.lr)
        logit[~tr] = mc.predict_cnn(m, crops[~tr])
        if ext is not None:
            ext_fold[fold] = ext_eval(m, ext)
        print("[%s] 完成 %.0f 秒｜外部驗證 %s" % (fold, time.time() - t0, ext_fold.get(fold)), flush=True)
    np.save(os.path.join(out_dir, "oof_logit.npy"), logit)
    s_lr, lr_all = lr_logo(logit, cache["thermal"], y, groups, frames)
    named = [("CNN（留一組）", 1 / (1 + np.exp(-logit.astype(np.float64)))), ("CNN＋熱特徵 LR（留一組）", s_lr)] + named
    old = os.path.join(mc.WORK, "oof_scores.npz")
    if os.path.exists(old):
        named.append(("舊版 module_cls LR（參考）", np.load(old)["s_lr"]))
    text, metrics = evaluate(named, y, groups, frames)
    text = "設定 %s\n外部資料驗證（每個 fold 的模型；PVF test 是另一批電廠的偽彩色）：%s\n\n" % (
        json.dumps(cfg, ensure_ascii=False), json.dumps(ext_fold, ensure_ascii=False)) + text
    print(text)
    open(os.path.join(out_dir, "cv_report.txt"), "w", encoding="utf-8").write(text + "\n")
    json.dump(dict(metrics=metrics, ext=ext_fold, cfg=cfg), open(os.path.join(out_dir, "cv_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    rule = mc.select_rule(s_lr, y, groups, frames)
    json.dump(dict(lr=lr_all, rule=rule), open(os.path.join(out_dir, "cv_rule.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez(os.path.join(out_dir, "oof_scores.npz"), s_lr=s_lr, y=y, group=groups, frame=frames)


def cmd_summary(args):
    rows = []
    for p in sorted(glob.glob(os.path.join(WORK, "*", "cv_metrics.json"))):
        d = json.load(open(p, encoding="utf-8"))
        tag = os.path.basename(os.path.dirname(p))
        for name, mt in d["metrics"].items():
            if name.startswith("舊版") and rows and any(r[1].startswith("舊版") for r in rows):
                continue
            rows.append((tag, name, mt))
    if not rows:
        raise SystemExit("沒有 cv 結果")
    keys = ["rule_logo_f1"] + ["frame_auc_" + g for g in mc.POS_GROUPS] + ["frame_auc_pool"] + ["top1_G01"]
    print("%-10s %-26s " % ("tag", "分數") + " ".join("%9s" % k.replace("frame_auc_", "AUC_").replace("rule_logo_f1", "LOGO_F1") for k in keys))
    for tag, name, mt in rows:
        print("%-10s %-26s " % (tag, name) + " ".join("%9.3f" % mt.get(k, float("nan")) for k in keys))
    print("\nLOGO_F1：門檻也留一組的平均 F1（越高越好）；AUC_Gxx：該組「這張有沒有 hotspot」；AUC_pool：全部組混在一起。")


# ---------------------------------------------------------------- 最終模型與推論
def cmd_train(args):
    out_dir = os.path.join(WORK, args.tag)
    cfg = json.load(open(os.path.join(out_dir, "cv_config.json"), encoding="utf-8"))
    rule = json.load(open(os.path.join(out_dir, "cv_rule.json"), encoding="utf-8"))
    cache = mc.build_train_cache()
    ext = load_ext() if cfg["mix"] > 0 or os.path.exists(os.path.join(WORK, "ext_cache.npz")) else None
    m = finetune(cache["crops"], cache["y"].astype(np.int64), cache["frame"], cfg["init"], cfg["arch"], ext, cfg["mix"],
                 cfg["epochs"], cfg["lr"], seed=args.seed)
    ev = ext_eval(m, ext) if ext is not None else {}
    # seed 0 維持原本的檔名（和 combD010 用的權重同名）；其他 seed 加後綴，集成用
    suffix = "" if args.seed == 0 else "_s%d" % args.seed
    out = args.out or os.path.join(ROOT, "weights", "module_cls_ext_%s%s.pt" % (args.tag, suffix))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(arch=m.arch, state=m.state_dict(), cfg=cfg, ext_eval=ev, **rule), out)
    print("外部驗證：", ev)
    print("已存", out)


def predict_tta(m, crops):
    """原圖＋左右、上下、兩者翻轉，四個版本的 logit 取平均（模組裁切翻轉後仍是同一片模組）。"""
    c = np.asarray(crops)
    vs = [c, c[:, :, ::-1], c[:, ::-1, :], c[:, ::-1, ::-1]]
    return np.mean([np.asarray(mc.predict_cnn(m, np.ascontiguousarray(v)), np.float64) for v in vs], 0)


def cmd_score(args):
    """對 submission 裡每個 IR 的 hotspot／solar_panel 框算分類器機率（給 mv_fill 的規則 C 用）。
    輸出 {key: [機率或 null（非 IR 模組框）, ...]}，順序和 submission 的物件一致。"""
    ck = torch.load(args.weights, map_location=dev, weights_only=False)
    if ck.get("kind") == "mil":
        return score_mil(ck, args)
    m = Net(ck["arch"], False)
    m.load_state_dict(ck["state"])
    m = m.to(dev)
    raw = args.raw or "lr" not in ck
    if raw:
        print("用 CNN 機率（不經過 LR）%s" % ("：這是預訓練權重，沒看過 train" if "lr" not in ck else ""))
    sub = json.load(open(args.sub, encoding="utf-8"))
    res, st = {}, collections.defaultdict(list)
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        cand = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        sc = [None] * len(objs)
        if cand:
            g = mc.read_gray(os.path.join(args.ir_dir, os.path.basename(key)))
            crops, th = mc.frame_features(g, [objs[i]["points"] for i in cand])
            logit = predict_tta(m, crops) if args.tta else mc.predict_cnn(m, crops)
            if raw:  # 只用 CNN 的機率（預訓練權重沒有 LR；也可以刻意略過 LR）
                p = 1 / (1 + np.exp(-logit.astype(np.float64)))
            else:
                p = mc.predict_lr(ck["lr"], mc.stack_features(logit, th, np.zeros(len(cand), dtype=object)))
            src_im = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_COLOR)
            col = "偽彩色" if is_color(src_im) else "灰階"
            for i, v in zip(cand, p):
                sc[i] = float(v)
                st["%s %s" % (col, objs[i]["label"])].append(float(v))
        res[key] = sc
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"))
    thr = ck["rule"]["thr"] if (not raw and "rule" in ck) else 0.5
    print("參考門檻 %.4f" % thr)
    for k, v in sorted(st.items()):
        v = np.array(v)
        print("  %-18s %5d 個｜中位數 %.3f｜≥ 門檻 %d 個" % (k, len(v), np.median(v), (v >= thr).sum()))
    print("已寫入", args.out)


# ---------------------------------------------------------------- 灰階 IR：整張影像一起看的 MIL 分類器
AMP = str(dev).startswith("cuda")


class MilNet(nn.Module):
    """Net 的 backbone＋bin 頭當模組分數，另外加：模組分數的熱特徵項、attention pooling、影像頭（這張有沒有 hotspot）。"""

    def __init__(self, base, n_th):
        super().__init__()
        d = base.bin.in_features
        self.base = base
        self.th_mod = nn.Linear(n_th, 1)
        self.att = nn.Sequential(nn.Linear(d + n_th, 128), nn.Tanh(), nn.Linear(128, 1))
        self.img = nn.Sequential(nn.Linear(2 * d + 3 * n_th + 2, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def frames(self, x, th, sizes):
        """x：好幾張影像的模組裁切接在一起；sizes：每張影像幾個模組。回傳（每張的模組分數 list, 每張的有無 logit）。"""
        f = self.base.body(x).float()
        s_all = (self.base.bin(f) + self.th_mod(th)).float()[:, 0]
        a_all = self.att(torch.cat([f, th], 1)).float()[:, 0]
        S, Z = [], []
        for fi, si, ai, ti in zip(f.split(sizes), s_all.split(sizes), a_all.split(sizes), th.split(sizes)):
            a = torch.softmax(ai, 0)
            top = si.max()
            tmax = ti.max(0).values
            v = torch.cat([(a[:, None] * fi).sum(0), fi.max(0).values, tmax, ti.mean(0), tmax - ti.median(0).values,
                           top[None], (top - si.median())[None]])
            Z.append(self.img(v[None]).float()[0, 0])
            S.append(si)
        return S, torch.stack(Z)


def thermal_matrix(th, n):
    th = np.nan_to_num(np.asarray(th, np.float32).reshape(n, -1))
    return th


def norm_th(th, mean, std):
    return np.clip((th - mean) / std, -10, 10).astype(np.float32)


def split_frames(frames):
    """模組的 frame 編號 → [每張影像的模組索引]（依 frame 排序）。"""
    _, inv = np.unique(frames, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])


def mil_fit(crops, y, th, frames, groups_orig, cfg, seed=0):
    """th 已經標準化。groups_orig 用原始 G 組（G01～G12），每個（組, 有無）各自平衡抽樣。"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    members = split_frames(frames)
    fy = np.array([int(y[m].max()) for m in members])
    fg = np.array([groups_orig[m[0]] for m in members])
    cells = collections.Counter(zip(fg.tolist(), fy.tolist()))
    n_pos_cells = sum(1 for (_, l) in cells if l == 1)
    n_neg_cells = sum(1 for (_, l) in cells if l == 0)
    w = np.array([(0.5 / max(n_pos_cells, 1) if l else 0.5 / max(n_neg_cells, 1)) / cells[(g, l)] for g, l in zip(fg, fy)])
    w /= w.sum()
    m = MilNet(build(cfg["init"], cfg["arch"]), th.shape[1]).to(dev)
    head = [p for n, p in m.named_parameters() if not n.startswith("base.body")]
    body = [p for n, p in m.named_parameters() if n.startswith("base.body")]
    lr, fpb = cfg["lr"], cfg["fpb"]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}], weight_decay=0.05)
    steps = cfg["epochs"] * ((len(members) + fpb - 1) // fpb)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 10], total_steps=steps, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()
    n_pos_mod = max(int(y.sum()), 1)
    mod_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min((len(y) - n_pos_mod) / n_pos_mod, 50.0)], device=dev))
    print("  MIL：%d 張影像（有 hotspot %d）、%d 個模組、%d 個（組, 有無）格子" % (len(members), fy.sum(), len(y), len(cells)), flush=True)
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        m.train()
        pick = rng.choice(len(members), len(members), p=w)
        tot = {"img": 0.0, "rank": 0.0, "mod": 0.0}
        for b in range(0, len(pick), fpb):
            idx, sizes = [], []
            for k in pick[b:b + fpb]:
                mk = members[k]
                pos, neg = mk[y[mk] == 1], mk[y[mk] == 0]
                if len(mk) > cfg["max_mod"]:  # 太多模組時保留全部 hotspot，負樣本隨機抽
                    neg = rng.choice(neg, max(cfg["max_mod"] - len(pos), 1), replace=False)
                j = np.concatenate([pos, neg])
                idx.append(j)
                sizes.append(len(j))
            cat = np.concatenate(idx)
            xb = augment(mc.to_t(crops[cat]))
            tb = torch.from_numpy(th[cat]).to(dev)
            yb = torch.from_numpy(y[cat].astype(np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                S, Z = m.frames(xb, tb, sizes)
            yimg = torch.tensor([float(y[j].max()) for j in idx], device=dev)
            l_img = bce(Z, yimg)
            l_rank, n_rank = torch.zeros((), device=dev), 0
            for si, yi in zip(S, yb.split(sizes)):
                if yi.max() > 0:  # listwise：-log Σ_hotspot softmax(s)
                    l_rank = l_rank + torch.logsumexp(si, 0) - torch.logsumexp(si[yi > 0], 0)
                    n_rank += 1
            l_rank = l_rank / max(n_rank, 1)
            l_mod = mod_bce(torch.cat(S), yb)
            loss = l_img + l_rank + cfg["mod_w"] * l_mod
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot["img"] += l_img.item()
            tot["rank"] += l_rank.item()
            tot["mod"] += l_mod.item()
        nb = (len(pick) + fpb - 1) // fpb
        print("    ep%02d 有無 %.4f｜排序 %.4f｜模組 %.4f｜%.0f 秒" % (ep, tot["img"] / nb, tot["rank"] / nb, tot["mod"] / nb,
                                                          time.time() - t0), flush=True)
    return m


@torch.no_grad()
def mil_predict_frame(m, crops, th):
    """一張影像的所有模組 → (模組機率 P(有)·exp(s−max s), 排序分數 exp(s−max s), P(有))。"""
    m.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        S, Z = m.frames(mc.to_t(crops), torch.from_numpy(th).to(dev), [len(crops)])
    s = S[0].float().cpu().numpy().astype(np.float64)
    q = np.exp(s - s.max())
    pz = float(1 / (1 + np.exp(-float(Z[0]))))
    return pz * q, q, pz


def mil_predict(m, crops, th, frames):
    p, q = np.zeros(len(crops)), np.zeros(len(crops))
    for mk in split_frames(frames):
        p[mk], q[mk], _ = mil_predict_frame(m, crops[mk], th[mk])
    return p, q


def mil_cfg(args):
    return dict(kind="mil", init=args.init, arch=args.arch, epochs=args.epochs, lr=args.lr, fpb=args.fpb,
                max_mod=args.max_mod, mod_w=args.mod_w)


def mil_data():
    cache = mc.build_train_cache()
    y, frames, crops = cache["y"].astype(np.int64), cache["frame"], cache["crops"]
    g_orig = cache["group"].astype(str)
    groups = np.where(np.isin(g_orig, mc.POS_GROUPS), g_orig, "REST").astype("<U8")
    return y, frames, crops, g_orig, groups, thermal_matrix(cache["thermal"], len(y))


def cmd_mil_cv(args):
    out_dir = os.path.join(WORK, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    y, frames, crops, g_orig, groups, th = mil_data()
    cfg = mil_cfg(args)
    json.dump(cfg, open(os.path.join(out_dir, "cv_config.json"), "w", encoding="utf-8"), indent=1)
    p, q = np.zeros(len(y)), np.zeros(len(y))
    for fold in mc.FOLDS:
        t0 = time.time()
        tr = groups != fold
        mean, std = th[tr].mean(0), th[tr].std(0) + 1e-6
        print("[%s] 訓練 %d 個模組（hotspot %d）" % (fold, tr.sum(), y[tr].sum()), flush=True)
        m = mil_fit(crops[tr], y[tr], norm_th(th[tr], mean, std), frames[tr], g_orig[tr], cfg)
        p[~tr], q[~tr] = mil_predict(m, crops[~tr], norm_th(th[~tr], mean, std), frames[~tr])
        print("[%s] 完成 %.0f 秒" % (fold, time.time() - t0), flush=True)
        del m
        torch.cuda.empty_cache() if AMP else None
    named = [("MIL 有無×排序（留一組）", p), ("MIL 只排序（看哪一片）", q)]
    old = os.path.join(mc.WORK, "oof_scores.npz")
    if os.path.exists(old):
        named.append(("舊版 module_cls LR（參考）", np.load(old)["s_lr"]))
    text, metrics = evaluate(named, y, groups, frames)
    text = "設定 %s\n\n" % json.dumps(cfg, ensure_ascii=False) + text
    print(text)
    open(os.path.join(out_dir, "cv_report.txt"), "w", encoding="utf-8").write(text + "\n")
    json.dump(dict(metrics=metrics, cfg=cfg), open(os.path.join(out_dir, "cv_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    rule = mc.select_rule(p, y, groups, frames)
    json.dump(dict(rule=rule), open(os.path.join(out_dir, "cv_rule.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez(os.path.join(out_dir, "oof_scores.npz"), s_lr=p, q=q, y=y, group=groups, frame=frames)


def cmd_mil_train(args):
    out_dir = os.path.join(WORK, args.tag)
    cfg = json.load(open(os.path.join(out_dir, "cv_config.json"), encoding="utf-8"))
    if cfg.get("kind") != "mil":
        raise SystemExit("%s 不是 mil-cv 的結果" % args.tag)
    rule_path = os.path.join(out_dir, "cv_rule.json")
    rule = json.load(open(rule_path, encoding="utf-8")) if os.path.exists(rule_path) else {}
    y, frames, crops, g_orig, _, th = mil_data()
    mean, std = th.mean(0), th.std(0) + 1e-6
    m = mil_fit(crops, y, norm_th(th, mean, std), frames, g_orig, cfg)
    out = args.out or os.path.join(ROOT, "weights", "module_cls_ext_%s.pt" % args.tag)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(kind="mil", arch=m.base.arch, n_th=th.shape[1], state=m.state_dict(), th_mean=mean, th_std=std,
                    cfg=cfg, **rule), out)
    print("已存", out)


def score_mil(ck, args):
    """MIL 權重的 score：每張 IR 的 hotspot／solar_panel 框一起送進模型，輸出格式同 cmd_score。"""
    m = MilNet(Net(ck["arch"], False), ck["n_th"])
    m.load_state_dict(ck["state"])
    m = m.to(dev)
    sub = json.load(open(args.sub, encoding="utf-8"))
    res, st, pres = {}, collections.defaultdict(list), collections.defaultdict(list)
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        cand = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        sc = [None] * len(objs)
        if cand:
            g = mc.read_gray(os.path.join(args.ir_dir, os.path.basename(key)))
            crops, th = mc.frame_features(g, [objs[i]["points"] for i in cand])
            th = norm_th(thermal_matrix(th, len(cand)), ck["th_mean"], ck["th_std"])
            p, _, pz = mil_predict_frame(m, np.asarray(crops), th)
            src_im = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_COLOR)
            col = "偽彩色" if is_color(src_im) else "灰階"
            pres[col].append(pz)
            for i, v in zip(cand, p):
                sc[i] = float(v)
                st["%s %s" % (col, objs[i]["label"])].append(float(v))
        res[key] = sc
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"))
    thr = ck["rule"]["thr"] if "rule" in ck else 0.5
    print("MIL 權重（只適合灰階 IR）；留一組選的參考門檻 %.4f" % thr)
    for k, v in sorted(pres.items()):
        v = np.array(v)
        print("  %-6s「這張有 hotspot」機率：%d 張｜中位數 %.3f｜≥0.5 %d 張" % (k, len(v), np.median(v), (v >= 0.5).sum()))
    for k, v in sorted(st.items()):
        v = np.array(v)
        print("  %-18s %5d 個｜中位數 %.3f｜≥ 門檻 %d 個" % (k, len(v), np.median(v), (v >= thr).sum()))
    print("已寫入", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--ext-root", default=EXT, help="底下要有 pvf10/PVF-10/ 與 ism/InfraredSolarModules/")
    p.add_argument("--pvf-version", default="Ori", choices=["Ori", "110x60", "112x112"])
    p = sp.add_parser("pretrain")
    p.add_argument("--data", choices=["pvf", "ism", "both"], default="both")
    p.add_argument("--arch", default="resnet18", help="resnet18／resnet34／resnet50／convnext_tiny")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sp.add_parser("cv")
    p.add_argument("--tag", required=True, help="結果存在 outputs/module_cls_ext/<tag>/")
    p.add_argument("--init", default="imagenet", help="imagenet，或 pretrain 存的 .pt")
    p.add_argument("--arch", default="resnet18", help="只在 --init imagenet 時有用；預訓練權重自帶 arch")
    p.add_argument("--mix", type=float, default=0.0, help="微調時每個 batch 另外加 bs×mix 張外部資料（loss 權重也是 mix）；0 = 不加")
    p.add_argument("--epochs", type=int, default=mc.EPOCHS)
    p.add_argument("--lr", type=float, default=3e-4)
    sp.add_parser("summary")
    p = sp.add_parser("train")
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0, help="微調的隨機種子；不同 seed 的模型拿來集成（tools/avg_scores.py）")
    p = sp.add_parser("score")
    p.add_argument("--weights", required=True)
    p.add_argument("--sub", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ir-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"))
    p.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    p.add_argument("--raw", action="store_true", help="只用 CNN 機率、不經過 LR（預訓練權重自動用這個）")
    p.add_argument("--tta", action="store_true", help="四個翻轉版本的 logit 取平均")
    p = sp.add_parser("mil-cv", help="灰階 IR：整張影像一起看的 MIL 分類器，留一組驗證")
    p.add_argument("--tag", required=True)
    p.add_argument("--init", default=os.path.join(ROOT, "weights", "ext_pre_both_cnx.pt"),
                   help="backbone 起點：pretrain 存的 .pt，或 imagenet")
    p.add_argument("--arch", default="convnext_tiny", help="只在 --init imagenet 時有用")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4, help="backbone 的學習率；新加的頭 ×10")
    p.add_argument("--fpb", type=int, default=4, help="每個 batch 幾張影像（4060 8 GB 用 2）")
    p.add_argument("--max-mod", type=int, default=96, help="訓練時每張影像最多幾個模組（hotspot 全留，負樣本隨機抽）")
    p.add_argument("--mod-w", type=float, default=0.1, help="模組層級 BCE 的權重（讓分數跨影像也有意義）")
    p = sp.add_parser("mil-train", help="用 mil-cv 的設定、全部 train 訓練最終模型")
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    {"prep": cmd_prep, "pretrain": cmd_pretrain, "cv": cmd_cv, "summary": cmd_summary, "train": cmd_train,
     "score": cmd_score, "mil-cv": cmd_mil_cv, "mil-train": cmd_mil_train}[args.cmd](args)


if __name__ == "__main__":
    main()