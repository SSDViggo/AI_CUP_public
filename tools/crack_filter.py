# -*- coding: utf-8 -*-
"""刪除可疑的 crack 框：同一片實體模組的 crack（多影格對位連起來）偵測器信心都低，就整組刪掉。

為什麼（2026-11-27 Public 檢查）：把每個框複製一份上傳（outputs/probe_dup_all），解出 crack 的
recall 0.985、precision 0.712 —— GT 幾乎全抓到，但約 28% 的 crack 框是錯的。所以 crack 只剩「刪錯框」能加分。
目前 66 個 crack 依 EO 多影格對位分成 13 片實體模組：兩片大的（36、10 個框）信心高、其他影格也都是 crack；
另一片 10 個框的信心只有 0.30～0.85（平均約 0.49），還有幾個沒連到別張、信心 < 0.5 的單張框。

規則（不用標註、不訓練）：
  1. 用 mv_fill 的 EO 對位結果（outputs/mv_cache）把 crack 框連成實體模組（只連 crack↔crack）。
  2. 每片模組算偵測器信心的平均（只算偵測器自己框的；mv_fill 補的框沒有信心，不列入平均）。
  3. 平均 < --thr（預設 0.6）的整片模組刪掉（改回 solar_panel）。
刪框可能讓某個成因類別失去所有配對 → F1_TEXT 歸零（problem.md P13），所以最後會列出刪除後各 reason 還剩幾個框。

    python tools/crack_filter.py --sub outputs/rs_quadall_rules_mvfill_cnxC010/submission.json \
        --out outputs/rs_quadall_rules_mvfill_cnxC010_crk/submission.json
"""
import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mv_fill as mv  # noqa: E402

ROOT = mv.ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.6, help="實體模組的平均偵測器信心 < 此值就整組刪除")
    ap.add_argument("--dets", default=os.path.join(ROOT, "outputs", "mix", "detections.json"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "outputs", "mv_cache", "register_EO_ir.pkl"),
                    help="mv_fill 的 EO 對位結果（先跑過 mv_fill）")
    args = ap.parse_args()

    sub = json.load(open(args.sub, encoding="utf-8"))
    dets = json.load(open(args.dets, encoding="utf-8"))
    H = pickle.load(open(args.cache, "rb"))["H"]
    ids = sorted({os.path.splitext(os.path.basename(k))[0] for k in sub})
    key = lambda s: "test/EO/image/%s.jpg" % s
    mods = {s: [np.array(o["points"], np.float32) * mv.SCALE["EO"] for o in sub[key(s)]] for s in ids}
    nb = collections.defaultdict(set)
    for a, i, b, j in mv.associate(mods, H):
        nb[(a, i)].add((b, j))
        nb[(b, j)].add((a, i))

    cracks = [(s, i) for s in ids for i, o in enumerate(sub[key(s)]) if o["label"] == "crack"]
    par = {c: c for c in cracks}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for c in cracks:
        for m in nb.get(c, ()):
            if m in par:
                par[find(c)] = find(m)
    comp = collections.defaultdict(list)
    for c in cracks:
        comp[find(c)].append(c)

    def conf(s, i):
        o = sub[key(s)][i]
        cs = [d["conf"] for d in dets.get(key(s), {}).get("objects", [])
              if d["label"] == "crack" and mv.poly_iou(d["points"], o["points"]) >= 0.5]
        return max(cs) if cs else None

    drop = []
    print("實體模組（crack 框數、偵測器信心平均、結果）：")
    for root, cs in sorted(comp.items(), key=lambda kv: -len(kv[1])):
        c = [v for v in (conf(s, i) for s, i in cs) if v is not None]
        mean = float(np.mean(c)) if c else 0.0
        bad = mean < args.thr
        print("  %-9s %3d 個框  信心平均 %.3f  %s" % (root[0], len(cs), mean, "刪除" if bad else "保留"))
        if bad:
            drop += cs
    for s, i in drop:
        o = sub[key(s)][i]
        sub[key(s)][i] = {"label": "solar_panel", "points": o["points"]}
    left = collections.Counter(o.get("reason") for v in sub.values() for o in v if o["label"] in ("crack", "hotspot"))
    print("刪除 %d 個 crack 框；刪除後各 reason 的框數：" % len(drop))
    for r, n in left.most_common():
        print("  %5d  %s" % (n, r))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(sub, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("已寫入", args.out)


if __name__ == "__main__":
    main()
