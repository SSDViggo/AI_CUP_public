"""
hotspot「熱度離群」檢查與過濾（不需 test GT）

想法：熱點面板在同一張 IR 影像中，亮度（溫度代理）應明顯高於其他面板。
  z = (hotspot 框內 p95 灰階 - 同影像其他面板 p95 的中位數) / (1.4826 * MAD)
1) 用 train GT 量出「真熱點」與「正常面板」的 z 分布 → 看可分性、選門檻
2) 量 test 預測 hotspot 的 z（原生灰階 / 偽彩色分開）→ 偽彩色若多數 z 很低 = 大量誤報
3) --write-filtered：輸出過濾後的新 submission（只刪 hotspot，其餘不動）

用法：
  python tools/diag_hotness.py --sub outputs/xxx/submission.json
  python tools/diag_hotness.py --sub outputs/xxx/submission.json --vis-dir outputs/vis_color --vis-n 12
  python tools/diag_hotness.py --sub outputs/xxx/submission.json --z-thr 3 --scope color \
      --write-filtered outputs/xxx/submission_zf.json
"""
import argparse, glob, json, os
import cv2
import numpy as np

COLOR_TOL = 2.0


def read_gray(path):
    im = cv2.imread(path)
    px = im.astype(np.int16)
    color = float((px.max(2) - px.min(2)).mean()) > COLOR_TOL
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), color, im  # 與 ir_gray.py 相同亮度公式


def box(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0


PCT = 95


def p95(g, b):
    H, W = g.shape
    x1, y1 = max(0, int(b[0])), max(0, int(b[1])); x2, y2 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
    roi = g[y1:y2, x1:x2]
    return float(np.percentile(roi, PCT)) if roi.size else np.nan


def zscores(g, hots, panels):
    """回傳 hotspot 的 z，以及「正常面板」的 z（排除和 hotspot 重疊的面板）"""
    normal = [p for p in panels if all(iou(p, h) < 0.3 for h in hots)]
    if len(normal) < 3:
        return [np.nan]*len(hots), []
    ref = np.array([p95(g, p) for p in normal]); ref = ref[~np.isnan(ref)]
    med = np.median(ref); mad = 1.4826 * np.median(np.abs(ref - med)) + 1.0  # +1 避免 MAD=0
    return [(p95(g, h) - med) / mad for h in hots], list((ref - med) / mad)


def q(a):
    a = np.array([x for x in a if not np.isnan(x)])
    if not len(a):
        return "n=0"
    qs = np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])
    return f"n={len(a):5d}  P5={qs[0]:6.2f} Q1={qs[1]:6.2f} 中位={qs[2]:6.2f} Q3={qs[3]:6.2f} P95={qs[4]:6.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--train-dir", default="data/train/IR")
    ap.add_argument("--test-images", default="data/test/IR/image")
    ap.add_argument("--z-thr", type=float, default=None, help="hotspot z 低於此值就刪除")
    ap.add_argument("--scope", choices=["color", "all"], default="color", help="過濾只套用在偽彩色影像或全部")
    ap.add_argument("--write-filtered")
    ap.add_argument("--pct", type=float, default=95, help="框內亮度取第幾百分位（95/99/99.5/100）")
    ap.add_argument("--train-only", action="store_true", help="只算 train 可分性，跳過 test")
    ap.add_argument("--vis-dir"); ap.add_argument("--vis-n", type=int, default=12)
    a = ap.parse_args()
    global PCT
    PCT = a.pct

    # ---- 1) train GT ----
    zt_hot, zt_norm = [], []
    for f in glob.glob(os.path.join(a.train_dir, "label", "*.json")):
        sh = json.load(open(f, encoding="utf-8")).get("shapes", [])
        hots = [box(s["points"]) for s in sh if s["label"] == "hotspot"]
        pans = [box(s["points"]) for s in sh if s["label"] == "solar_panel"]
        stem = os.path.splitext(os.path.basename(f))[0]
        img = os.path.join(a.train_dir, "image", stem + ".jpg")
        if not os.path.exists(img):
            continue
        g, _, _ = read_gray(img)
        zh, zn = zscores(g, hots, pans)
        zt_hot += zh; zt_norm += zn
    print("== train GT（亮度公式灰階）==")
    print("真熱點   z:", q(zt_hot))
    print("正常面板 z:", q(zt_norm))
    zh = np.array([x for x in zt_hot if not np.isnan(x)]); zn = np.array(zt_norm)
    if len(zh) and len(zn):
        print("門檻參考（保留真熱點比例 / 正常面板被誤當熱點比例）:")
        for t in [0, 1, 2, 3, 4, 5, 6, 8]:
            print(f"  z>{t}: 真熱點保留={np.mean(zh > t):.3f}  正常面板超過={np.mean(zn > t):.4f}")

    if a.train_only:
        return
    # ---- 2) test 預測 ----
    sub = json.load(open(a.sub, encoding="utf-8"))
    res = {"gray": [], "color": []}; info = {}
    for k, objs in sub.items():
        if "/IR/" not in k.replace("\\", "/"):
            continue
        img = os.path.join(a.test_images, os.path.basename(k))
        if not os.path.exists(img):
            continue
        g, color, raw = read_gray(img)
        hots = [box(o["points"]) for o in objs if o["label"] == "hotspot"]
        pans = [box(o["points"]) for o in objs if o["label"] == "solar_panel"]
        zs, _ = zscores(g, hots, pans)
        res["color" if color else "gray"] += zs
        info[k] = (color, zs, raw, hots, pans)
    print("\n== test 預測 hotspot z ==")
    print("原生灰階:", q(res["gray"]))
    print("偽彩色  :", q(res["color"]))

    # ---- 視覺化 ----
    if a.vis_dir:
        os.makedirs(a.vis_dir, exist_ok=True); n = 0
        for k, (color, zs, raw, hots, pans) in info.items():
            if not color or not hots:
                continue
            g3 = cv2.cvtColor(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            for im in (raw, g3):
                for p in pans:
                    cv2.rectangle(im, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (255, 160, 0), 1)
                for h, z in zip(hots, zs):
                    cv2.rectangle(im, (int(h[0]), int(h[1])), (int(h[2]), int(h[3])), (0, 140, 255), 2)
                    cv2.putText(im, f"{z:.1f}", (int(h[0]), int(h[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.imwrite(os.path.join(a.vis_dir, os.path.basename(k)), np.hstack([raw, g3]))
            n += 1
            if n >= a.vis_n:
                break
        print(f"\n視覺化 {n} 張 → {a.vis_dir}（左：原偽彩色，右：灰階；橘框=hotspot，數字=z）")

    # ---- 3) 過濾輸出 ----
    if a.write_filtered:
        if a.z_thr is None:
            ap.error("--write-filtered 需要 --z-thr")
        out, removed, kept = {}, 0, 0
        for k, objs in sub.items():
            if k not in info or (a.scope == "color" and not info[k][0]):
                out[k] = objs; continue
            zs = iter(info[k][1]); new = []
            for o in objs:
                if o["label"] == "hotspot":
                    z = next(zs)
                    if not np.isnan(z) and z < a.z_thr:
                        removed += 1; continue
                    kept += 1
                new.append(o)
            out[k] = new
        json.dump(out, open(a.write_filtered, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"\n已寫入 {a.write_filtered}：刪除 hotspot {removed} 個，保留 {kept} 個（scope={a.scope}, z<{a.z_thr}）")
        print("上傳前請先跑：python data/make_submission.py --check", a.write_filtered)


if __name__ == "__main__":
    main()