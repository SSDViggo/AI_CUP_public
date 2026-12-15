# -*- coding: utf-8 -*-
"""用「目前最佳的提交檔」當近似 GT，在本地預估其他 submission 的各類別 F1_TIoU（不上傳）。

為什麼可以：最佳版在 Public 上 crack 0.988、panel 0.934，幾乎就是正確答案，拿它當 GT 算出的 crack／panel 分數，
應該接近真正上傳的分數。hotspot 最佳版只有 0.586（精確度約 0.45），當 GT 不可靠，只列出來參考。
算法和官方一樣（local_eval/scoring.py）；差別只在 GT 是近似的、而且用全部測試集（Public 只是其中一部分）。

先用 Public 分數已知的檔案驗證，再拿來預估新的檔案：
    python tools/proxy_eval.py --ref outputs/prune_seg_geomv2_nocrk/submission.json \
        --pred outputs/submission.json outputs/newdet_base/submission.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "local_eval"))
from scoring import CLASSES, ClassImage, f1, to_poly  # noqa: E402


def tail(k):
    return "/".join(k.replace("\\", "/").split("/")[-3:])


def load(path):
    return {tail(k): v for k, v in json.load(open(path, encoding="utf-8")).items()}


def score(ref, pred):
    tot = {c: np.zeros(4) for c in CLASSES}
    for k in set(ref) | set(pred):
        R, Pd = ref.get(k, []), pred.get(k, [])
        for c in CLASSES:
            G = [to_poly(o["points"]) for o in R if o["label"] == c]
            P = [to_poly(o["points"]) for o in Pd if o["label"] == c]
            G = [g for g in G if g is not None]
            if not G and not P:
                continue
            tot[c] += ClassImage(G, P).evaluate()
    return {c: f1(*tot[c])[2] for c in CLASSES}, {c: (int(tot[c][1]), int(tot[c][3])) for c in CLASSES}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="當近似 GT 的提交檔（目前最佳）")
    ap.add_argument("--pred", nargs="+", required=True)
    a = ap.parse_args()
    ref = load(a.ref)
    print("近似 GT：%s" % a.ref)
    print("%-55s %10s %10s %10s   %s" % ("檔案", "crack", "panel", "hotspot*", "框數（近似 GT／預測）crack、hotspot"))
    for p in a.pred:
        s, n = score(ref, load(p))
        print("%-55s %10.4f %10.4f %10.4f   %d／%d、%d／%d" % (
            os.path.relpath(p), s["crack"], s["solar_panel"], s["hotspot"], *n["crack"], *n["hotspot"]))
    print("\n* hotspot 的近似 GT 本身精確度只有約 0.45，這一欄只能看相對高低，不能當成預估分數。")
    print("先看 Public 分數已知的檔案（例如官方 baseline：crack 0.49985、panel 0.89336）對不對得上，再相信其他檔案的預估。")


if __name__ == "__main__":
    main()