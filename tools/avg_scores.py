# -*- coding: utf-8 -*-
"""把多個分類器分數檔（module_cls_ext.py score 的輸出，對同一份 submission 算的）在 logit 空間取平均。
集成多個 seed 的 cnx_mix，排序通常比單一模型穩（2026-12-02，配合 tools/hotspot_prune.py）。

    python tools/avg_scores.py --scores outputs/diag/scores_s0.json outputs/diag/scores_s1.json outputs/diag/scores_s2.json \
        --out outputs/diag/scores_ens.json
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    S = [json.load(open(p, encoding="utf-8")) for p in args.scores]
    keys = set(S[0])
    for p, d in zip(args.scores[1:], S[1:]):
        if set(d) != keys or any(len(d[k]) != len(S[0][k]) for k in keys):
            raise SystemExit("%s 和 %s 的物件對不上：要對同一份 submission 算分數" % (p, args.scores[0]))
    out, pairs = {}, []
    for k in keys:
        row = []
        for i in range(len(S[0][k])):
            v = [d[k][i] for d in S]
            if any(x is None for x in v):
                row.append(None)
                continue
            z = np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
            row.append(float(1 / (1 + np.exp(-z.mean()))))
            pairs.append(v)
        out[k] = row
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"))
    P = np.array(pairs)
    if len(S) > 1 and len(P):
        rk = np.argsort(np.argsort(P, 0), 0)
        c = np.corrcoef(rk.T)
        print("各模型分數的等級相關（越低表示錯誤越不重疊，集成越有幫助）：")
        for i, p in enumerate(args.scores):
            print("  %-50s %s" % (os.path.basename(p), " ".join("%.3f" % x for x in c[i])))
    print("平均 %d 個模型、%d 個框；已寫入 %s" % (len(S), len(P), args.out))


if __name__ == "__main__":
    main()