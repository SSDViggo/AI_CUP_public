# -*- coding: utf-8 -*-
"""把 GT 標註（多邊形）以半透明遮罩疊回原圖，同編號的 EO、IR 左右並排輸出一張圖。

    python visualize_exprient/visualize_gt.py --id train_0001 train_0005
    python visualize_exprient/visualize_gt.py --random 6 --has hotspot --val-only
    python visualize_exprient/visualize_gt.py --id train_0001 --hide-panels

GT 來源：data/train/{EO,IR}/label/<id>.json（LabelMe 格式，points 是原圖座標的多邊形）。
異常框標 #編號，對應下方文字區的類別與 reason；solar_panel 只畫淡色遮罩與細邊。
"""
import argparse
import glob
import json
import os
import random
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from visualize import COLORS, ROOT, load_font  # noqa: E402

ALPHA = {"solar_panel": 50, "hotspot": 110, "crack": 110}


def load_gt(train_root, mod, sid):
    p = os.path.join(train_root, mod, "label", sid + ".json")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [s for s in json.load(f)["shapes"] if s["label"] in COLORS]


def draw_one(img_path, shapes, start_idx, hide_panels, scale, font):
    base = Image.open(img_path).convert("RGBA")
    base = base.resize((round(base.width * scale), round(base.height * scale)))
    mask = Image.new("RGBA", base.size, (0, 0, 0, 0))
    md = ImageDraw.Draw(mask)
    shapes = [s for s in shapes if not (hide_panels and s["label"] == "solar_panel")]
    shapes.sort(key=lambda s: s["label"] != "solar_panel")  # 面板先畫，異常疊在上面
    polys = [[(x * scale, y * scale) for x, y in s["points"]] for s in shapes]
    for s, poly in zip(shapes, polys):
        md.polygon(poly, fill=COLORS[s["label"]] + (ALPHA[s["label"]],))
    im = Image.alpha_composite(base, mask).convert("RGB")
    d = ImageDraw.Draw(im)
    legend, idx = [], start_idx
    for s, poly in zip(shapes, polys):
        color = COLORS[s["label"]]
        panel = s["label"] == "solar_panel"
        d.line(poly + [poly[0]], fill=color, width=1 if panel else 3)
        if panel:
            continue
        x0, y0 = min(p[0] for p in poly), min(p[1] for p in poly)
        tag = "#{}".format(idx)
        tw, th = d.textbbox((0, 0), tag, font=font)[2:]
        ty = y0 - th - 4 if y0 - th - 4 > 0 else max(p[1] for p in poly) + 2
        d.rectangle((x0, ty, x0 + tw + 6, ty + th + 4), fill=color)
        d.text((x0 + 3, ty), tag, fill=(0, 0, 0), font=font)
        legend.append((idx, s))
        idx += 1
    return im, legend, idx


def render(train_root, sid, out_dir, hide_panels, height):
    font, small = load_font(20), load_font(18)
    tiles, legend, idx = [], [], 1
    for mod in ("EO", "IR"):
        path = os.path.join(train_root, mod, "image", sid + ".jpg")
        if not os.path.exists(path):
            print("找不到", path)
            continue
        shapes = load_gt(train_root, mod, sid)
        with Image.open(path) as tmp:
            scale = height / tmp.height
        im, lg, idx = draw_one(path, shapes, idx, hide_panels, scale, font)
        n = {c: sum(s["label"] == c for s in shapes) for c in COLORS}
        tiles.append((mod, im, n))
        legend += [(mod,) + x for x in lg]
    if not tiles:
        return None

    gap, head = 10, 34
    width = sum(t[1].width for t in tiles) + gap * (len(tiles) - 1)
    lines = ["#{} [{}] {}  {}".format(i, mod, s["label"], (s.get("reason") or "").strip() or "（無 reason）")
             for mod, i, s in legend] or ["GT 沒有 hotspot / crack"]
    canvas = Image.new("RGB", (width, head + height + 16 + 28 * len(lines)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    x = 0
    for mod, im, n in tiles:
        d.text((x + 4, 5), "{} {} GT   面板 {}、hotspot {}、crack {}".format(
            sid, mod, n["solar_panel"], n["hotspot"], n["crack"]), fill=(0, 0, 0), font=font)
        canvas.paste(im, (x, head))
        x += im.width + gap
    y = head + height + 8
    for line in lines:
        d.text((8, y), line, fill=(0, 0, 0), font=small)
        y += 28

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "{}_gt.jpg".format(sid))
    canvas.save(out, quality=92)
    return out, lines


def pick_ids(train_root, n, has, val_only, seed):
    ids = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(train_root, "EO", "label", "*.json")))
    if val_only:
        with open(os.path.join(ROOT, "local_eval", "splits", "val_ids.txt"), encoding="utf-8") as f:
            keep = set(f.read().split())
        ids = [i for i in ids if i in keep]
    if has:
        ids = [i for i in ids if any(s["label"] == has for m in ("EO", "IR") for s in load_gt(train_root, m, i))]
    random.Random(seed).shuffle(ids)
    return ids[:n]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", nargs="+", help="影像編號，例如 train_0001（EO、IR 都會畫）")
    ap.add_argument("--random", type=int, default=0, help="隨機挑 N 張")
    ap.add_argument("--has", choices=["hotspot", "crack"], help="--random 時只挑含此類別的")
    ap.add_argument("--val-only", action="store_true", help="--random 時只從驗證集挑")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--out", default=os.path.join(ROOT, "visualize_exprient", "output_gt"))
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--hide-panels", action="store_true", help="不畫 solar_panel，只看異常")
    args = ap.parse_args()

    ids = list(args.id or [])
    if args.random:
        ids += pick_ids(args.train_root, args.random, args.has, args.val_only, args.seed)
    if not ids:
        sys.exit("請給 --id 或 --random N")
    for sid in ids:
        r = render(args.train_root, sid, args.out, args.hide_panels, args.height)
        if r:
            print("已輸出", r[0])
            for line in r[1]:
                print("  ", line)


if __name__ == "__main__":
    main()
