# -*- coding: utf-8 -*-
"""把某一類影像上某個類別的 reason 全部換成同一句（框完全不動，所以 F1_TIoU 不變，只有 F1_TEXT 會變）。

用途：在 Leaderboard 上單獨測試成因文字。F1_TEXT 只看配對成功的 GT（evaluation kit 第 7 節），
同一份框換 reason，F1_TIoU 一定和原本一樣，分數差異全部來自 reason。

    python tools/set_reason.py --sub outputs/mix_h025_rs_quad/submission.json --label hotspot --frames color \
        --reason "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。" --out outputs/rs_quad_colorA/submission.json
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_gray import is_color  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", choices=["hotspot", "crack"], required=True)
    ap.add_argument("--frames", choices=["all", "color", "gray"], default="all", help="只改偽彩色／灰階 IR 影像（crack 用 all）")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    st = collections.Counter()
    for key, objs in sub.items():
        hit = [o for o in objs if o["label"] == args.label]
        if not hit:
            continue
        if args.frames != "all":
            im = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), np.uint8), cv2.IMREAD_COLOR)
            if is_color(im) != (args.frames == "color"):
                continue
        for o in hit:
            st["改前：" + o.get("reason", "")] += 1
            o["reason"] = args.reason
        st["影像"] += 1
        st["改了幾個框"] += len(hit)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in sorted(st.items(), key=lambda x: -x[1]):
        print("%5d  %s" % (n, k))
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
