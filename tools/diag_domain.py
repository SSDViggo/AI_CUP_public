"""
比較 hotspot 分布：train GT vs test 原生灰階 vs test 偽彩色（用預測，不需 GT）
用法：
  python tools/diag_domain.py --sub outputs/submission.json \
      --test-images data/test/IR/image --train-labels data/train/IR/label
--sub 用你們目前最佳那份 submission json（key 例如 "test/IR/image/test_001.jpg"）
判斷彩色的方式與 tools/ir_gray.py 相同：每像素 max-min 的平均 > 2
"""
import argparse, glob, json, os
import cv2
import numpy as np

COLOR_TOL = 2.0


def is_color(path):
    im = cv2.imread(path)
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > COLOR_TOL


def box(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def stats(name, per_img):
    """per_img: list of (hotspot boxes, panel boxes)"""
    n = len(per_img)
    hs = [h for h, _ in per_img]
    cnt = np.array([len(h) for h in hs])
    areas = np.array([(b[2]-b[0])*(b[3]-b[1]) for h in hs for b in h] or [0])
    # hotspot 面積 / 同影像面板面積中位數 → 是「點」還是「整片面板」
    ratios = []
    for h, p in per_img:
        if not p:
            continue
        pm = np.median([(b[2]-b[0])*(b[3]-b[1]) for b in p])
        ratios += [((b[2]-b[0])*(b[3]-b[1])) / pm for b in h if pm > 0]
    ratios = np.array(ratios or [0])
    q = np.quantile(areas, [0.25, 0.5, 0.75])
    print(f"{name:14s} 影像={n:4d} 有hotspot比例={np.mean(cnt>0):.3f} 平均個數={cnt.mean():.2f} "
          f"面積Q1/Q2/Q3={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f} "
          f"整片面板型(面積比>0.7)={np.mean(ratios>0.7):.3f} 平均面板數={np.mean([len(p) for _,p in per_img]):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--test-images", default="data/test/IR/image")
    ap.add_argument("--train-labels", default="data/train/IR/label")
    a = ap.parse_args()

    train = []
    for f in glob.glob(os.path.join(a.train_labels, "*.json")):
        sh = json.load(open(f, encoding="utf-8")).get("shapes", [])
        train.append(([box(s["points"]) for s in sh if s["label"] == "hotspot"],
                      [box(s["points"]) for s in sh if s["label"] == "solar_panel"]))

    sub = json.load(open(a.sub, encoding="utf-8"))
    sub = {os.path.basename(k): v for k, v in sub.items() if "/IR/" in k.replace("\\", "/")}
    gray, color, color_names = [], [], []
    for f in sorted(glob.glob(os.path.join(a.test_images, "*.jpg"))):
        objs = sub.get(os.path.basename(f), [])
        rec = ([box(o["points"]) for o in objs if o["label"] == "hotspot"],
               [box(o["points"]) for o in objs if o["label"] == "solar_panel"])
        if is_color(f):
            color.append(rec); color_names.append(os.path.basename(f))
        else:
            gray.append(rec)

    print("hotspot 分布比較（train 為 GT，test 為你們的預測）")
    stats("train GT", train)
    stats("test 原生灰階", gray)
    stats("test 偽彩色", color)
    print(f"\n偽彩色影像共 {len(color)} 張，前 10 張：{color_names[:10]}")


if __name__ == "__main__":
    main()