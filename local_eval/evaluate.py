# -*- coding: utf-8 -*-
"""本地評分：在 group 切分的驗證集上，依官方規則算 F1_TIoU、F1_TEXT 與總分。

    python local_eval/evaluate.py --pred outputs/val_split/submission.json
    python local_eval/evaluate.py --pred outputs/val_split/detections.json --no-bert   # 只看定位

--pred 可以是 submission.json（key → 物件陣列）或 detections.json（key → {"objects": [...]}，含 conf）。
key 只看「EO/IR + 檔名」，所以 test/EO/image/train_0003.jpg、train/EO/image/train_0003.jpg 都能對上標註。

F1_TIoU 與官方完全相同的規則；F1_TEXT 只能近似（官方成因類別與參考描述不公開）：
  成因類別 = reason/common.py 的 approx_group()（關鍵字分群）
  參考描述 = 訓練標註中同一成因類別出現過的所有 reason（--refs all：整個 train；train-only：不含驗證集）
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "reason"))
from common import approx_group  # noqa: E402
from scoring import ANOMALY, CLASSES, BertSingleScore, ClassImage, f1_tiou, is_blank, text_aggregate, to_poly  # noqa: E402

MODS = ("EO", "IR")


# ---------------------------------------------------------------- 讀檔
def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip()]


def key_of(path_key):
    parts = path_key.replace("\\", "/").split("/")
    return parts[-3], os.path.splitext(parts[-1])[0]  # (EO/IR, 編號)


def load_gt(train_root, ids):
    gt = {}
    for sid in ids:
        for mod in MODS:
            p = os.path.join(train_root, mod, "label", sid + ".json")
            objs = []
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    for s in json.load(f)["shapes"]:
                        if s["label"] in CLASSES:
                            objs.append({"label": s["label"], "geom": to_poly(s["points"]), "reason": s.get("reason")})
            gt[(mod, sid)] = objs
    return gt


def load_pred(path, keys, conf=None):
    """回傳 {(mod, id): [物件...]}（保留提交檔中的順序）與「不在驗證集」的 key 數。"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pred, skipped = {k: [] for k in keys}, 0
    for k, v in data.items():
        kk = key_of(k)
        if kk not in pred:
            skipped += 1
            continue
        objs = v["objects"] if isinstance(v, dict) else v
        for o in objs:
            c = o.get("conf")
            if conf and c is not None and c < conf.get(o["label"], 0.0):
                continue
            pred[kk].append({"label": o["label"], "geom": to_poly(o["points"]),
                             "reason": o.get("reason"), "conf": c})
    return pred, skipped


def build_refs(train_root, ids):
    refs = collections.defaultdict(set)
    for (mod, sid), objs in load_gt(train_root, ids).items():
        for o in objs:
            if o["label"] in ANOMALY and not is_blank(o["reason"]):
                refs[approx_group(o["label"], o["reason"])].add(o["reason"].strip())
    return {k: tuple(sorted(v)) for k, v in refs.items()}


# ---------------------------------------------------------------- 評分
def prepare(gt, pred):
    """{(mod, id, 類別): ClassImage}，以及對應的 GT／預測物件（索引和 ClassImage 一致）。"""
    out = {}
    for key in gt:
        for c in CLASSES:
            g = [o for o in gt[key] if o["label"] == c]
            p = [o for o in pred.get(key, []) if o["label"] == c]
            if g or p:
                out[key + (c,)] = (ClassImage([o["geom"] for o in g], [o["geom"] for o in p]), g, p)
    return out


def score(prep, refs=None, bert=None, keep=None):
    """keep：{(mod, id, 類別): bool 陣列}，沒給的全部保留。refs/bert 為 None 時不算 F1_TEXT。"""
    totals = {c: [0.0, 0, 0.0, 0] for c in CLASSES}
    categories, pairs = set(), []
    n_anom_pred = collections.Counter()
    for (mod, sid, c), (ci, g, p) in prep.items():
        k = None if keep is None else keep.get((mod, sid, c))
        for i, v in enumerate(ci.evaluate(k)):
            totals[c][i] += v
        if c in ANOMALY:
            n_anom_pred[c] += len(p) if k is None else int(sum(k))
            for o in g:
                categories.add(approx_group(c, o["reason"]))
            for gi, pi, iou in ci.match(k):
                gcat = approx_group(c, g[gi]["reason"])
                pairs.append({"img": "{}/{}".format(mod, sid), "label": c, "gt_cat": gcat, "iou": iou,
                              "gt_reason": g[gi]["reason"], "reason": p[pi]["reason"],
                              "pred_cat": None if is_blank(p[pi]["reason"]) else approx_group(c, p[pi]["reason"])})
    tiou, per = f1_tiou({c: tuple(v) for c, v in totals.items()})
    res = {"F1_TIoU": tiou, "per_class": per, "totals": totals, "pairs": pairs,
           "categories": sorted(categories), "n_anom_pred": dict(n_anom_pred)}
    if bert is not None and refs is not None:
        missing = sorted({p["gt_cat"] for p in pairs if p["gt_cat"] not in refs})
        if missing:
            print("注意：參考描述裡沒有成因類別 {}（例如 --refs train-only 而這類只出現在驗證集），"
                  "這些配對的 s 記 0".format(missing))
        ok = [p for p in pairs if p["gt_cat"] in refs]
        ss = bert.score_many([(p["reason"], refs[p["gt_cat"]]) for p in ok])
        for p in pairs:
            p["s"] = 0.0
        for p, s in zip(ok, ss):
            p["s"] = s
        res["F1_TEXT"], res["raw"], res["text_detail"] = text_aggregate(
            categories, [(p["gt_cat"], p["s"]) for p in pairs])
        res["score"] = 0.7 * tiou + 0.3 * res["F1_TEXT"]
    return res


# ---------------------------------------------------------------- 報告
def report(res, gt, show):
    print("\n========== 定位 F1_TIoU ==========")
    print("{:12s} {:>7s} {:>7s} {:>7s} {:>8s} {:>8s}".format("類別", "P", "R", "F1", "GT 數", "預測數"))
    for c in CLASSES:
        P, R, F = res["per_class"][c]
        t = res["totals"][c]
        print("{:12s} {:7.4f} {:7.4f} {:7.4f} {:8d} {:8d}".format(c, P, R, F, t[1], t[3]))
    print("F1_TIoU = {:.4f}".format(res["F1_TIoU"]))

    print("\n========== 異常配對（IoU ≥ 0.5）==========")
    n_gt = collections.Counter(o["label"] for objs in gt.values() for o in objs if o["label"] in ANOMALY)
    n_pair = collections.Counter(p["label"] for p in res["pairs"])
    for c in ANOMALY:
        print("{:8s} GT {:3d} 個，配對成功 {:3d}（漏 {}）；預測 {} 個，沒配對到的 {}".format(
            c, n_gt[c], n_pair[c], n_gt[c] - n_pair[c], res["n_anom_pred"].get(c, 0),
            res["n_anom_pred"].get(c, 0) - n_pair[c]))

    gcount = collections.Counter(approx_group(o["label"], o["reason"])
                                 for objs in gt.values() for o in objs if o["label"] in ANOMALY)
    print("\n========== 成因（近似）==========")
    print("{:26s} {:>5s} {:>6s} {:>10s} {:>8s}".format("成因類別（approx_group）", "GT", "配對", "類別判對", "平均 s"))
    for k in res["categories"]:
        ps = [p for p in res["pairs"] if p["gt_cat"] == k]
        ok = sum(p["pred_cat"] == k for p in ps)
        m = res.get("text_detail", {}).get(k, (None, 0))[0]
        print("{:26s} {:5d} {:6d} {:>10s} {:>8s}".format(
            k, gcount[k], len(ps), "{}/{}".format(ok, len(ps)), "-" if m is None else "{:.4f}".format(m)))
    if "F1_TEXT" in res:
        print("raw（調和平均）= {:.4f}  →  F1_TEXT = {:.4f}（近似，非官方）".format(res["raw"], res["F1_TEXT"]))
        print("\n總分 = 0.7 × {:.4f} + 0.3 × {:.4f} = {:.4f}".format(res["F1_TIoU"], res["F1_TEXT"], res["score"]))
    else:
        print("（沒有算 F1_TEXT）")

    if show:
        wrong = [p for p in res["pairs"] if p["pred_cat"] != p["gt_cat"]]
        print("\n成因類別判錯的配對（前 {} 筆，共 {} 筆）：".format(min(show, len(wrong)), len(wrong)))
        for p in wrong[:show]:
            print("  {} {}  GT[{}]「{}」\n      預測[{}]「{}」{}".format(
                p["img"], p["label"], p["gt_cat"], p["gt_reason"], p["pred_cat"], p["reason"],
                "  s={:.3f}".format(p["s"]) if "s" in p else ""))


def parse_conf(s):
    if not s:
        return None
    out = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        if k.strip() not in CLASSES:
            sys.exit("--conf 的類別只能是 {}".format(CLASSES))
        out[k.strip()] = float(v)
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="submission.json 或 detections.json")
    ap.add_argument("--ids", default=os.path.join(HERE, "splits", "val_ids.txt"))
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--conf", default=None, help="額外再濾一次信心門檻（只對有 conf 的檔案有效），例如 hotspot=0.4")
    ap.add_argument("--refs", choices=["all", "train-only"], default="all",
                    help="參考描述來源：all = 整個 train 的 reason；train-only = 不含驗證集")
    ap.add_argument("--no-bert", action="store_true", help="不算 BERTScore（只看定位與成因類別）")
    ap.add_argument("--show", type=int, default=10, help="列出幾筆成因類別判錯的配對")
    ap.add_argument("--save", help="把結果（含每個配對）存成 json")
    args = ap.parse_args()

    ids = read_ids(args.ids)
    gt = load_gt(args.train_root, ids)
    pred, skipped = load_pred(args.pred, gt.keys(), parse_conf(args.conf))
    n_img = sum(1 for k in gt if pred[k])
    print("驗證集 {} 個編號（{} 張影像），預測檔中有框的影像 {} 張；不在驗證集的 key {} 個（忽略）".format(
        len(ids), len(gt), n_img, skipped))
    if n_img == 0:
        sys.exit("預測檔裡沒有任何驗證集影像。請確認是用 --test-root data/val_split 跑出來的檔案")

    refs = bert = None
    has_reason = any(not is_blank(o["reason"]) for objs in pred.values() for o in objs if o["label"] in ANOMALY)
    if not args.no_bert and has_reason:
        all_ids = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.train_root, "EO", "label"))]
        ref_ids = all_ids if args.refs == "all" else sorted(set(all_ids) - set(ids))
        refs = build_refs(args.train_root, ref_ids)
        print("參考描述：{}，各成因類別句數 {}".format(args.refs, {k: len(v) for k, v in sorted(refs.items())}))
        print("載入 BERTScore（bert-base-chinese，第一次會下載約 400 MB）…")
        bert = BertSingleScore()
    elif not has_reason:
        print("預測檔沒有 reason（例如 detections.json），只算定位")

    res = score(prepare(gt, pred), refs, bert)
    report(res, gt, args.show)
    if args.save:
        out = {k: v for k, v in res.items() if k != "totals"}
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("已存", args.save)


if __name__ == "__main__":
    main()
