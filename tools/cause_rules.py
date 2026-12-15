# -*- coding: utf-8 -*-
"""成因規則：跨模態規則＋IR 熱區形狀量測，決定每個 hotspot／crack 的 reason（不看 Leaderboard、不訓練）。

train 的觀察（2026-11-22）：
  - 跨模態：G04 的 IR 有 hotspot 的 215 張中 214 張的 EO 也有 crack，反之亦然；其他組 0 張同時有。
    → hotspot 同張 EO 有 crack ＝ 模組板破損；crack 同張 IR 有 hotspot ＝ 板破裂影響導電。
  - 形狀：G03（旁路二極體）是貫穿整片模組、約占寬度 1/3 的亮帶；G02／G01（隱裂或電性異常）是單一小亮點；G04 是多塊散開的熱電池片。
    → 沒有 EO crack 的 hotspot：亮帶 ＝ 旁路二極體／電池串，否則 ＝ 隱裂或電性異常。
  - crack 沒有 IR hotspot 時（外力衝擊 vs 表層局部破損）規則分不出來，保留原本的 reason（之後交給 VLM）。

量測：把模組四邊形拉正成「短邊 × 長邊」的標準矩形，熱區＝亮度 > 中位數 + 0.5 ×（p99 − 中位數）。
以最大熱區連通塊在長邊方向的覆蓋率（length）、短邊方向的寬度比例（width）、飽滿度（fill），
以及寬度方向亮度剖面的邊緣陡度（sharp：亮帶是台階、漸層是緩坡）判斷是否為亮帶。

    python tools/cause_rules.py cv          # 在 train 各組 GT 上量特徵、驗證規則
    python tools/cause_rules.py apply --sub outputs/rs_quad_colorA/submission.json --out outputs/rs_quad_rules/submission.json
"""
import argparse
import collections
import csv
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "data", "train")
CW, CH = 60, 100  # 標準矩形：短邊 × 長邊

# 各成因類別用的句子（train 原句）
REASON = {
    "H_crack_elec": "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。",
    "H_board": "推測模組板破損導致導電截面減少，電阻增加並於該處發熱。",
    "H_bypass": "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。",
    "C_board": "模組板結構破裂，電流路徑的完整性受到破壞。",
}
GROUP_CAUSE = {"G01": "H_crack_elec", "G02": "H_crack_elec", "G03": "H_bypass", "G04": "H_board"}

# 亮帶判斷門檻。長度／寬度在看分布前就定好；fill、sharp 取 G03 的 p10（0.92、0.38）再留一點餘裕。
# fill、sharp 是看到偽彩色影像誤判後才加的：那裡的模組本身有中間偏熱的漸層（緩坡、熱區不飽滿），會被長度／寬度誤判成亮帶。
STRIP_LEN, STRIP_WMIN, STRIP_WMAX = 0.7, 0.15, 0.6
STRIP_FILL, STRIP_SHARP = 0.85, 0.30


def read_gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def rectify(g, pts):
    """模組四邊形 → CW×CH 的標準矩形（長邊直立）。"""
    pts = np.asarray(pts, np.float32)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)  # 4 點，順序依 OpenCV
    # 讓第 0→1 邊是短邊
    e01 = np.linalg.norm(box[1] - box[0])
    e12 = np.linalg.norm(box[2] - box[1])
    if e01 > e12:
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [CW - 1, 0], [CW - 1, CH - 1], [0, CH - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(g, M, (CW, CH), flags=cv2.INTER_LINEAR, borderValue=0)


def shape_features(g, pts):
    """回傳 dict：hot_frac、n_comp、length、width、fill。"""
    r = rectify(g, pts).astype(np.float32)
    m = 3  # 去掉模組邊框
    r = r[m:-m, m:-m]
    valid = r > 20
    if valid.sum() < 50:
        return None
    v = r[valid]
    med, p99 = np.median(v), np.percentile(v, 99)
    if p99 - med < 3:
        return dict(hot_frac=0.0, n_comp=0, length=0.0, width=0.0, fill=0.0, contrast=float(p99 - med), sharp=0.0)
    hot = ((r > med + 0.5 * (p99 - med)) & valid).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, 8)
    if n <= 1:
        return dict(hot_frac=0.0, n_comp=0, length=0.0, width=0.0, fill=0.0, contrast=float(p99 - med), sharp=0.0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = 1 + int(np.argmax(areas))
    ys, xs = np.nonzero(lab == k)
    h, w = r.shape
    length = (ys.max() - ys.min() + 1) / h
    width = (xs.max() - xs.min() + 1) / w
    fill = areas[k - 1] / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    big = int((areas >= 0.01 * h * w).sum())
    # 邊緣陡度：沿長邊平均得到「寬度方向」的亮度剖面；亮帶是陡的台階，漸層是緩坡。
    # sharp = 剖面上連續 3 格的最大落差總和 ÷ 剖面全距（台階接近 1，緩坡小）
    prof = np.array([r[:, j][valid[:, j]].mean() if valid[:, j].sum() > 10 else np.nan for j in range(w)])
    prof = prof[~np.isnan(prof)]
    sharp = 0.0
    if len(prof) > 5 and np.ptp(prof) > 0:
        d = np.abs(np.diff(prof))
        sharp = float(np.convolve(d, np.ones(3), "valid").max() / np.ptp(prof))
    return dict(hot_frac=float(hot.sum() / valid.sum()), n_comp=big, length=float(length), width=float(width),
                fill=float(fill), contrast=float(p99 - med), sharp=sharp)


def is_strip(f):
    return (f is not None and f["length"] >= STRIP_LEN and STRIP_WMIN <= f["width"] <= STRIP_WMAX
            and f["fill"] >= STRIP_FILL and f["sharp"] >= STRIP_SHARP)


def hotspot_cause(eo_has_crack, f):
    if eo_has_crack:
        return "H_board"
    return "H_bypass" if is_strip(f) else "H_crack_elec"


# ---------------------------------------------------------------- cv
def cmd_cv(args):
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "train_groups.csv"), encoding="utf-8"))}
    rows = []
    for sid, g in sorted(groups.items()):
        ir = json.load(open(os.path.join(TR, "IR", "label", sid + ".json"), encoding="utf-8"))["shapes"]
        eo = json.load(open(os.path.join(TR, "EO", "label", sid + ".json"), encoding="utf-8"))["shapes"]
        hs = [s for s in ir if s["label"] == "hotspot"]
        if not hs:
            continue
        eo_crack = any(s["label"] == "crack" for s in eo)
        gray = read_gray(os.path.join(TR, "IR", "image", sid + ".jpg"))
        for s in hs:
            rows.append((g, sid, eo_crack, shape_features(gray, s["points"])))

    print("各組 hotspot 的形狀特徵（中位數 [p10, p90]）：")
    for g in sorted({r[0] for r in rows}):
        F = [r[3] for r in rows if r[0] == g and r[3] is not None]
        line = "  %s n=%3d" % (g, len(F))
        for k in ("length", "width", "fill", "hot_frac", "sharp"):
            a = np.array([f[k] for f in F])
            line += " | %s %.2f [%.2f, %.2f]" % (k, np.median(a), np.percentile(a, 10), np.percentile(a, 90))
        print(line)

    print("\n規則（跨模態 → 亮帶）判斷的成因 vs 該組的成因：")
    tot = ok = 0
    for g in sorted({r[0] for r in rows}):
        R = [r for r in rows if r[0] == g]
        pred = collections.Counter(hotspot_cause(r[2], r[3]) for r in R)
        right = pred[GROUP_CAUSE[g]]
        tot += len(R)
        ok += right
        print("  %s（應為 %s）：%s → 判對 %d/%d（%.2f）" % (g, GROUP_CAUSE[g], dict(pred), right, len(R), right / len(R)))
    print("  全部 %d/%d（%.3f）" % (ok, tot, ok / tot))
    print("\n只看亮帶規則（不用 EO crack）：")
    for g in sorted({r[0] for r in rows}):
        R = [r for r in rows if r[0] == g]
        n = sum(is_strip(r[3]) for r in R)
        print("  %s 判成亮帶 %d/%d" % (g, n, len(R)))


# ---------------------------------------------------------------- apply
def cmd_apply(args):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    ids = sorted({os.path.basename(k)[:-4] for k in sub})
    st = collections.Counter()
    for i in ids:
        ke, ki = "test/EO/image/%s.jpg" % i, "test/IR/image/%s.jpg" % i
        eo, ir = sub.get(ke, []), sub.get(ki, [])
        eo_crack = any(o["label"] == "crack" for o in eo)
        ir_hot = any(o["label"] == "hotspot" for o in ir)
        hs = [o for o in ir if o["label"] == "hotspot"]
        if hs:
            gray = read_gray(os.path.join(args.ir_dir, i + ".jpg"))
            for o in hs:
                c = hotspot_cause(eo_crack, shape_features(gray, o["points"]))
                st["hotspot → " + c] += 1
                if o.get("reason") != REASON[c]:
                    st["hotspot reason 有改"] += 1
                o["reason"] = REASON[c]
        for o in eo:
            if o["label"] != "crack":
                continue
            if ir_hot:
                st["crack → C_board（IR 有 hotspot）"] += 1
                if o.get("reason") != REASON["C_board"]:
                    st["crack reason 有改"] += 1
                o["reason"] = REASON["C_board"]
            else:
                st["crack 保留原 reason（IR 無 hotspot）"] += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in sorted(st.items()):
        print("  %-36s %5d" % (k, n))
    print("已寫入", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("cv")
    a = sp.add_parser("apply")
    a.add_argument("--sub", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--ir-dir", default=os.path.join(ROOT, "outputs", "test_IR_gray"))
    args = ap.parse_args()
    {"cv": cmd_cv, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
