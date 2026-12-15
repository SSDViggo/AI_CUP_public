"""
偽彩色 IR 影像「放大解析度重新偵測」工具

步驟：
  1) prep  ：挑出偽彩色 test IR，用與 tools/ir_gray.py 相同的亮度公式轉灰階，存到獨立資料夾
  2) （手動）用 prb/detect.py 以不同 --img-size 偵測該資料夾，需 --save-txt --save-conf
  3) stats ：比較各解析度的 hotspot / panel 數量與大小（不需 GT）
  4) merge ：把新偵測的框換進原 submission（只換偽彩色 IR 影像，其餘原封不動）

範例：
  python tools/pc_redetect.py prep --test-images data/test/IR/image --out outputs/pc_gray
  python tools/pc_redetect.py stats --labels prb/runs/detect/pc640/labels prb/runs/detect/pc1280/labels
  python tools/pc_redetect.py merge --sub outputs/prune_seg_geomv2_nocrk/submission.json \
      --labels prb/runs/detect/pc1280/labels --conf hotspot=0.25,solar_panel=0.25 \
      --replace hotspot --out outputs/prune_seg_geomv2_nocrk/submission_pc1280.json
"""
import argparse, glob, json, os
from collections import Counter
import cv2
import numpy as np

COLOR_TOL = 2.0
W, H = 640, 512


def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > COLOR_TOL


def cmd_prep(a):
    os.makedirs(a.out, exist_ok=True); n = 0
    for f in sorted(glob.glob(os.path.join(a.test_images, "*.jpg"))):
        im = cv2.imread(f)
        if not is_color(im):
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(a.out, os.path.basename(f)), cv2.merge([g, g, g]))
        n += 1
    print(f"已輸出 {n} 張偽彩色→灰階影像到 {a.out}")


def read_yolo(path, names, conf):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.split()
        if len(v) < 5:
            continue
        lab = names[int(v[0])]; sc = float(v[5]) if len(v) > 5 else 1.0
        if sc < conf.get(lab, 0.0):
            continue
        cx, cy, w, h = map(float, v[1:5])
        out.append((lab, [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H], sc))
    return out


def parse_conf(s):
    return {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))} if s else {}


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def cmd_stats(a):
    names = a.names.split(","); conf = parse_conf(a.conf)
    for d in a.labels:
        files = glob.glob(os.path.join(d, "*.txt"))
        nh, npn, ratios, imgs_h = [], [], [], 0
        for f in files:
            dets = read_yolo(f, names, conf)
            hs = [b for l, b, _ in dets if l == "hotspot"]; ps = [b for l, b, _ in dets if l == "solar_panel"]
            nh.append(len(hs)); npn.append(len(ps)); imgs_h += bool(hs)
            if ps:
                pm = np.median([area(b) for b in ps]); ratios += [area(b)/pm for b in hs]
        nh = np.array(nh or [0]); npn = np.array(npn or [0]); r = np.array(ratios or [0])
        print(f"{d}\n  影像={len(files)} 有hotspot={imgs_h} 平均hotspot={nh.mean():.2f} "
              f"平均panel={npn.mean():.1f} hotspot/面板面積比 中位={np.median(r):.2f} "
              f"(<0.7 比例={np.mean(r<0.7):.2f})")
    print("※ txt 檔只包含有偵測結果的影像；影像數少於 200 代表部分影像完全沒框")


def cmd_merge(a):
    names = a.names.split(","); conf = parse_conf(a.conf); rep = set(a.replace.split(","))
    sub = json.load(open(a.sub, encoding="utf-8"))
    # 全域備援 reason：原 submission 偽彩色影像中最常見的 hotspot reason
    pc = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(a.pc_dir, "*.jpg"))}
    glob_reason = Counter(o.get("reason", "") for k, objs in sub.items()
                          if "/IR/" in k and os.path.splitext(os.path.basename(k))[0] in pc
                          for o in objs if o["label"] == "hotspot").most_common(1)
    glob_reason = glob_reason[0][0] if glob_reason else ""
    before = Counter(); after = Counter(); changed = 0
    for k in list(sub):
        stem = os.path.splitext(os.path.basename(k))[0]
        if "/IR/" not in k.replace("\\", "/") or stem not in pc:
            continue
        changed += 1
        old = sub[k]
        for o in old:
            before[o["label"]] += 1
        old_h = [(o, *[f(p) for f in (min, max) for p in zip(*o["points"])]) for o in old if o["label"] == "hotspot"]
        keep = [o for o in old if o["label"] not in rep]
        dets = read_yolo(os.path.join(a.labels, stem + ".txt"), names, conf)
        new = []
        for lab, b, _ in dets:
            if lab not in rep:
                continue
            o = {"label": lab, "points": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]}
            if lab in ("hotspot", "crack"):
                # reason：沿用同影像中重疊最多的原 hotspot；沒有就用該影像最常見 reason；再沒有用全域
                best, bi = None, 0.0
                for oo, x1, y1, x2, y2 in old_h:
                    ix = max(0, min(b[2], x2) - max(b[0], x1)); iy = max(0, min(b[3], y2) - max(b[1], y1))
                    u = area(b) + (x2-x1)*(y2-y1) - ix*iy
                    v = ix*iy/u if u > 0 else 0
                    if v > bi:
                        best, bi = oo, v
                if best is None and old_h:
                    best = Counter(oo.get("reason", "") for oo, *_ in old_h).most_common(1)[0][0]
                    o["reason"] = best
                else:
                    o["reason"] = best.get("reason", glob_reason) if best else glob_reason
            new.append(o)
        sub[k] = keep + new
        for o in sub[k]:
            after[o["label"]] += 1
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"替換 {changed} 張偽彩色 IR 影像的 {sorted(rep)}")
    print(f"  替換前：{dict(before)}\n  替換後：{dict(after)}")
    print(f"已寫入 {a.out}\n上傳前請跑：python data/make_submission.py --check {a.out}")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--test-images", default="data/test/IR/image"); p.add_argument("--out", default="outputs/pc_gray")
    p = sp.add_parser("stats"); p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--names", default="solar_panel,hotspot,crack"); p.add_argument("--conf", default="")
    p = sp.add_parser("merge"); p.add_argument("--sub", required=True); p.add_argument("--labels", required=True)
    p.add_argument("--pc-dir", default="outputs/pc_gray"); p.add_argument("--names", default="solar_panel,hotspot,crack")
    p.add_argument("--conf", default="solar_panel=0.25,hotspot=0.25,crack=0.25")
    p.add_argument("--replace", default="hotspot", help="要換掉的類別，逗號分隔，例如 hotspot 或 hotspot,solar_panel")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prep": cmd_prep, "stats": cmd_stats, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()