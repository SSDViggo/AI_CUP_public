# -*- coding: utf-8 -*-
"""把偵測結果（與 reason）疊到原圖上，同編號的 EO、IR 左右並排輸出一張圖。

    python visualize_exprient/visualize.py --id test_011
    python visualize_exprient/visualize.py --id test_011 test_028 --hide-panels

框的來源：
  outputs/detections.json  類別、框、信心分數（dets 步驟的輸出）
  outputs/submission.json  reason（submit 步驟的輸出；沒有這個檔也能畫，只是沒有 reason）
畫面上異常框標 #編號，對應下方文字區的類別、信心與 reason；solar_panel 只畫細框不標字。
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# hotspot 用青色：IR 偽彩色是紫→橘→黃，紅橘色框會看不見
COLORS = {"solar_panel": (0, 200, 0), "hotspot": (0, 230, 255), "crack": (255, 0, 255)}
FONT_PATHS = [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msyh.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def load_font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    print("找不到中文字型，reason 可能顯示成方塊")
    return ImageFont.load_default()


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def key_of(o):
    return o["label"], tuple(tuple(round(v, 1) for v in p) for p in o["points"])


def collect(key, dets, sub):
    """以 detections.json 為主，依 (類別, 座標) 從 submission.json 補上 reason。"""
    reasons = {}
    for o in (sub or {}).get(key, []):
        if "reason" in o:
            reasons[key_of(o)] = o["reason"]
    if dets is not None and key in dets:
        objs = [dict(o) for o in dets[key]["objects"]]
    elif sub is not None and key in sub:
        objs = [dict(o) for o in sub[key]]  # 只有 submission 時沒有信心分數
    else:
        return []
    for o in objs:
        o["reason"] = reasons.get(key_of(o))
    return objs


def draw_one(img_path, objs, start_idx, hide_panels, scale):
    im = Image.open(img_path).convert("RGB")
    im = im.resize((round(im.width * scale), round(im.height * scale)))
    d = ImageDraw.Draw(im)
    font = load_font(20)
    legend, idx = [], start_idx
    # 面板先畫，異常後畫，避免被面板框蓋住
    for o in sorted(objs, key=lambda o: o["label"] != "solar_panel"):
        if hide_panels and o["label"] == "solar_panel":
            continue
        xs = [p[0] * scale for p in o["points"]]
        ys = [p[1] * scale for p in o["points"]]
        box = (min(xs), min(ys), max(xs), max(ys))
        color = COLORS[o["label"]]
        if o["label"] == "solar_panel":
            d.rectangle(box, outline=color, width=1)
            continue
        d.rectangle(box, outline=color, width=3)
        tag = "#{}".format(idx)
        tw, th = d.textbbox((0, 0), tag, font=font)[2:]
        ty = box[1] - th - 4 if box[1] - th - 4 > 0 else box[3] + 2
        d.rectangle((box[0], ty, box[0] + tw + 6, ty + th + 4), fill=color)
        d.text((box[0] + 3, ty), tag, fill=(0, 0, 0), font=font)
        legend.append((idx, o))
        idx += 1
    return im, legend, idx


def render(test_root, sid, dets, sub, out_dir, hide_panels, height):
    tiles, legend, idx = [], [], 1
    for mod in ("EO", "IR"):
        rel = "test/{}/image/{}.jpg".format(mod, sid)
        path = os.path.join(test_root, mod, "image", sid + ".jpg")
        if not os.path.exists(path):
            print("找不到", path)
            continue
        objs = collect(rel, dets, sub)
        with Image.open(path) as tmp:
            scale = height / tmp.height
        im, lg, idx = draw_one(path, objs, idx, hide_panels, scale)
        n = {c: sum(o["label"] == c for o in objs) for c in COLORS}
        tiles.append((mod, im, n))
        legend += [(mod,) + x for x in lg]
    if not tiles:
        return None

    font = load_font(20)
    small = load_font(18)
    gap, head = 10, 34
    width = sum(t[1].width for t in tiles) + gap * (len(tiles) - 1)
    lines = ["#{} [{}] {}  conf={}  {}".format(i, mod, o["label"],
                                               o.get("conf", "-"), o["reason"] or "（無 reason）")
             for mod, i, o in legend] or ["沒有偵測到 hotspot / crack"]
    text_h = 16 + 28 * len(lines)
    canvas = Image.new("RGB", (width, head + height + text_h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    x = 0
    for mod, im, n in tiles:
        d.text((x + 4, 5), "{} {}   面板 {}、hotspot {}、crack {}".format(
            sid, mod, n["solar_panel"], n["hotspot"], n["crack"]), fill=(0, 0, 0), font=font)
        canvas.paste(im, (x, head))
        x += im.width + gap
    y = head + height + 8
    for line in lines:
        d.text((8, y), line, fill=(0, 0, 0), font=small)
        y += 28

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "{}.jpg".format(sid))
    canvas.save(out, quality=92)
    return out, lines


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", nargs="+", required=True, help="影像編號，例如 test_011（EO、IR 都會畫）")
    ap.add_argument("--test-root", default=os.path.join(ROOT, "data", "test"))
    ap.add_argument("--dets", default=os.path.join(ROOT, "outputs", "detections.json"))
    ap.add_argument("--sub", default=os.path.join(ROOT, "outputs", "submission.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "visualize_exprient", "output"))
    ap.add_argument("--height", type=int, default=720, help="EO、IR 縮放到同一個高度後並排")
    ap.add_argument("--hide-panels", action="store_true", help="不畫 solar_panel，只看異常")
    args = ap.parse_args()

    dets, sub = load_json(args.dets), load_json(args.sub)
    if dets is None and sub is None:
        sys.exit("找不到 {} 或 {}，請先跑 pipeline".format(args.dets, args.sub))
    for sid in args.id:
        r = render(args.test_root, sid, dets, sub, args.out, args.hide_panels, args.height)
        if r:
            print("已輸出", r[0])
            for line in r[1]:
                print("  ", line)


if __name__ == "__main__":
    main()
