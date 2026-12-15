# -*- coding: utf-8 -*-
"""依 train_groups.csv 以 group 為單位切出驗證集，並建立可以當成 --test-root 的資料夾。

    python local_eval/make_split.py                          # 預設驗證集 G01,G03,G07
    python local_eval/make_split.py --val-groups G01,G03

產出：
  local_eval/splits/val_ids.txt、train_ids.txt    影像編號清單（evaluate.py 用）
  data/val_split/{EO,IR}/image/*.jpg              驗證集影像（硬連結到 data/train，不多佔空間；不要直接修改）
之後把驗證集當測試集跑 pipeline：
  python pipeline.py ir-norm detect dets sft-data submit --test-root data/val_split --work outputs/val_split --reason-model weights/qwen_reason
"""
import argparse
import collections
import csv
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "reason"))
from common import approx_group  # noqa: E402


def place(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stats(ids, train_root):
    c, groups = collections.Counter(), collections.Counter()
    for sid in ids:
        for mod in ("EO", "IR"):
            p = os.path.join(train_root, mod, "label", sid + ".json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                for s in json.load(f)["shapes"]:
                    c[s["label"]] += 1
                    if s["label"] != "solar_panel":
                        groups[approx_group(s["label"], s.get("reason"))] += 1
    return c, groups


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-csv", default=os.path.join(ROOT, "data", "train_groups.csv"))
    ap.add_argument("--val-groups", default="G01,G03,G07")
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "val_split"))
    ap.add_argument("--split-dir", default=os.path.join(HERE, "splits"))
    args = ap.parse_args()

    with open(args.groups_csv, encoding="utf-8-sig") as f:
        gmap = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    val_groups = {g.strip() for g in args.val_groups.split(",")}
    unknown = val_groups - set(gmap.values())
    if unknown:
        sys.exit("train_groups.csv 裡沒有 {}".format(sorted(unknown)))
    val = sorted(k for k, g in gmap.items() if g in val_groups)
    train = sorted(k for k, g in gmap.items() if g not in val_groups)

    os.makedirs(args.split_dir, exist_ok=True)
    for name, ids in (("val_ids.txt", val), ("train_ids.txt", train)):
        with open(os.path.join(args.split_dir, name), "w", encoding="utf-8") as f:
            f.write("\n".join(ids) + "\n")
    with open(os.path.join(args.split_dir, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump({"val_groups": sorted(val_groups), "n_val": len(val), "n_train": len(train)}, f, indent=1)

    for mod in ("EO", "IR"):
        d = os.path.join(args.out_root, mod, "image")
        if os.path.isdir(d):
            for fn in os.listdir(d):  # 清掉上一次的切分，避免殘留其他 group 的影像
                os.remove(os.path.join(d, fn))
        os.makedirs(d, exist_ok=True)
        for sid in val:
            place(os.path.join(args.train_root, mod, "image", sid + ".jpg"), os.path.join(d, sid + ".jpg"))

    print("驗證 group：", sorted(val_groups))
    for name, ids in (("train", train), ("val", val)):
        c, g = stats(ids, args.train_root)
        print("{:5s} {:4d} 個編號  面板 {}、hotspot {}、crack {}".format(
            name, len(ids), c["solar_panel"], c["hotspot"], c["crack"]))
        for k, v in sorted(g.items()):
            print("        {:24s} {}".format(k, v))
    print("已寫入 {} 與 {}".format(args.split_dir, args.out_root))


if __name__ == "__main__":
    main()
