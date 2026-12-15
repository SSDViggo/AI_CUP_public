# -*- coding: utf-8 -*-
"""用 VLM（預設 Qwen2.5-VL-32B-Instruct）判斷 crack 的成因，給 tools/cause_rules.py 處理不了的那部分用。

規則（cause_rules.py）已經處理「同一張 IR 有 hotspot → 板破裂影響導電」；剩下 IR 沒有 hotspot 的 crack，
要分「表層局部破損」還是「外力衝擊」，只能看 EO 影像裡裂損本身的樣子。train 裡的樣子（2026-11-22 人工看圖）：
  surface 表層局部破損（G01）：玻璃表面一處或幾處小範圍缺損／碎點（常呈白色亮點），模組其他部分完好。
  impact  外力衝擊（G07）：一塊集中、看得到裂紋線條的破裂區（常在邊緣或角落），像被物體撞擊。
  board   整片破裂（G04，板破裂影響導電）：細碎裂紋網（龜裂紋理）擴散到模組大部分面積。
VLM 只做選擇題，選到的成因再對應到 train 的原句，不讓它自由寫 reason（自由寫的句子 BERTScore 通常較低）。
小模型會偏好第一個選項，所以預設把選項順序輪換 3 次（每個選項各當一次 A）再多數決；平手就保留原 reason。

注意：train 裡 surface、impact 各自只有 1 片實體模組（G01 的 34 個標註、G07 的 8 個標註都是同一片），
所以 eval-train 的準確率只能當參考；一定要搭配 --dump-dir 存下的圖人工抽查。

需要（在 GPU 伺服器上）：torch、transformers >= 4.49、accelerate、pillow、opencv-python、numpy。
資料放法與本 repo 相同（data/train、data/test；test 的 EO 不需轉換）。

    # 1) 不載模型，只產生要餵給 VLM 的圖，人工確認裁切對不對
    python tools/vlm_crack_cause.py test --sub outputs/rs_quad_rules/submission.json --dry-run --dump-dir outputs/vlm_crack/dump

    # 2) 在 train 上看 VLM 能不能分出三類（零樣本，每組最多 40 個）
    python tools/vlm_crack_cause.py eval-train --model Qwen/Qwen2.5-VL-32B-Instruct --out-dir outputs/vlm_crack

    # 3) 測試集：只判 IR 沒有 hotspot 的 crack，改寫 reason
    python tools/vlm_crack_cause.py test --model Qwen/Qwen2.5-VL-32B-Instruct \
        --sub outputs/rs_quad_rules/submission.json --out outputs/rs_quad_rules_vlm/submission.json --out-dir outputs/vlm_crack
"""
import argparse
import collections
import csv
import json
import os
import re
import time

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 成因（canonical key）→（選項說明, 對應的 train 原句）
OPTIONS = {
    "surface": ("表層局部破損：只有一處或少數幾處小範圍的缺損或碎點（常呈白色亮點），範圍很小，模組其他部分完好。",
                "該模組表層出現破損，屬物理性損害。"),
    "impact": ("外力衝擊造成的破裂：一塊集中的破裂區，看得到清楚的裂紋線條或碎裂，常位於邊緣或角落，像被物體撞擊。",
               "模組表面出現明顯裂紋，推測為外部物理衝擊所造成。"),
    "board": ("整片破裂：細碎的裂紋網（龜裂紋理）擴散到模組的大部分面積。",
              "模組板結構破裂，電流路徑的完整性受到破壞。"),
}
KEYS = list(OPTIONS)
LETTERS = "ABC"
GROUP_CAUSE = {"G01": "surface", "G07": "impact", "G04": "board"}

PROMPT_HEAD = """你會看到兩張太陽能板的可見光（RGB）空拍影像：
圖 1：一片被判定為「破損」的太陽能模組的放大圖。
圖 2：整張影像，紅框標出圖 1 那片模組的位置。

請只根據紅框內那片模組玻璃表面的破損樣子，選出最符合的一項：
"""
PROMPT_TAIL = """
不要考慮髒污、陰影、反光或鳥糞；它們不是破損。
先觀察再選擇，只輸出一行 JSON，格式為 {"evidence": "用一句中文描述你實際看到的破損樣子（不要照抄選項）", "choice": "A 或 B 或 C"}"""


def build_prompt(order):
    """order：成因 key 的排列，依序標成 A、B、C。"""
    return PROMPT_HEAD + "\n".join("%s. %s" % (LETTERS[n], OPTIONS[k][0]) for n, k in enumerate(order)) + PROMPT_TAIL


# ---------------------------------------------------------------- 影像
def read_rgb(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def make_inputs(rgb, pts, crop_size=672, frame_width=1280, pad=0.15):
    """回傳 (模組放大圖, 標出紅框的整張圖)，都是 PIL.Image。"""
    pts = np.asarray(pts, np.float64)
    H, W = rgb.shape[:2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h))
    cx1, cy1 = int(min(W, x1 + pad * w)), int(min(H, y1 + pad * h))
    crop = rgb[cy0:cy1, cx0:cx1]
    s = crop_size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    frame = rgb.copy()
    cv2.polylines(frame, [np.round(pts).astype(np.int32)], True, (255, 0, 0), max(2, round(W / 400)))
    s2 = frame_width / W
    frame = cv2.resize(frame, (frame_width, round(H * s2)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(crop), Image.fromarray(frame)


# ---------------------------------------------------------------- VLM
class VLM:
    def __init__(self, model_id, max_pixels):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoM
        except ImportError:  # 較舊的 transformers
            from transformers import Qwen2_5_VLForConditionalGeneration as AutoM
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.model = AutoM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

    def ask(self, images, prompt, max_new_tokens=160):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def parse(ans):
    """回傳 (字母 A/B/C 或 ?, evidence)。"""
    m = re.search(r"\{.*\}", ans, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            c = str(d.get("choice", "")).strip().upper()[:1]
            if c in LETTERS:
                return c, str(d.get("evidence", ""))
        except json.JSONDecodeError:
            pass
    m = re.search(r'choice"?\s*[:：]\s*"?([ABC])', ans) or re.search(r"\b([ABC])\b", ans)
    return (m.group(1), ans) if m else ("?", ans)


def vote(vlm, images, n_votes):
    """選項順序循環位移 n_votes 次，多數決。回傳 (成因 key 或 ?, evidence, 每次的紀錄)。"""
    votes, recs = collections.Counter(), []
    for v in range(n_votes):
        order = KEYS[v % len(KEYS):] + KEYS[:v % len(KEYS)]
        raw = vlm.ask(images, build_prompt(order))
        letter, ev = parse(raw)
        key = order[LETTERS.index(letter)] if letter in LETTERS else "?"
        votes[key] += 1
        recs.append(dict(order=order, letter=letter, key=key, evidence=ev, raw=raw))
    best, n = votes.most_common(1)[0]
    if list(votes.values()).count(n) > 1:  # 平手 → 不確定
        best = "?"
    ev = next((r["evidence"] for r in recs if r["key"] == best), recs[0]["evidence"])
    return best, ev, recs


def run(items, args, tag):
    """items：[(item_id, rgb_path, pts, meta)]。回傳 {item_id: (成因 key, evidence, votes)}。"""
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
    res, done = {}, set()
    log_path = os.path.join(args.out_dir, tag + ".jsonl")
    if args.resume and os.path.exists(log_path):
        for line in open(log_path, encoding="utf-8"):
            d = json.loads(line)
            res[d["id"]] = (d["choice"], d["evidence"], d["votes"])
            done.add(d["id"])
    vlm = None if args.dry_run else VLM(args.model, args.max_pixels)
    log = open(log_path, "a" if args.resume else "w", encoding="utf-8")
    cache = {}
    t0 = time.time()
    for n, (iid, path, pts, meta) in enumerate(items):
        if iid in done:
            continue
        if path not in cache:
            cache = {path: read_rgb(path)}  # 只留目前這張，省記憶體
        crop, frame = make_inputs(cache[path], pts)
        if args.dump_dir:
            crop.save(os.path.join(args.dump_dir, iid + "_crop.jpg"), quality=92)
            frame.save(os.path.join(args.dump_dir, iid + "_frame.jpg"), quality=85)
        if vlm is None:
            continue
        c, ev, recs = vote(vlm, [crop, frame], args.votes)
        res[iid] = (c, ev, recs)
        log.write(json.dumps(dict(id=iid, choice=c, evidence=ev, votes=recs, **meta), ensure_ascii=False) + "\n")
        log.flush()
        print("[%d/%d] %s → %-7s 票：%s  %s  (%.0fs)" % (n + 1, len(items), iid, c, "/".join(r["key"] for r in recs),
                                                        ev[:30], time.time() - t0), flush=True)
    log.close()
    return res


# ---------------------------------------------------------------- 指令
def cmd_eval_train(args):
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "train_groups.csv"), encoding="utf-8"))}
    rng = np.random.default_rng(0)
    by_g = collections.defaultdict(list)
    for sid, g in sorted(groups.items()):
        if g not in GROUP_CAUSE:
            continue
        for j, s in enumerate(json.load(open(os.path.join(ROOT, "data", "train", "EO", "label", sid + ".json"), encoding="utf-8"))["shapes"]):
            if s["label"] == "crack":
                by_g[g].append(("%s_%s_%d" % (g, sid, j), os.path.join(ROOT, "data", "train", "EO", "image", sid + ".jpg"),
                                s["points"], dict(group=g, frame=sid, expect=GROUP_CAUSE[g])))
    items = []
    for g, L in sorted(by_g.items()):
        if len(L) > args.max_per_group:
            L = [L[i] for i in sorted(rng.choice(len(L), args.max_per_group, replace=False))]
        if args.limit:
            L = L[:args.limit]
        items += L
        print("%s：%d 個 crack（期望 %s）" % (g, len(L), GROUP_CAUSE[g]))
    res = run(items, args, "eval_train")
    if not res:
        return
    print("\n各組 VLM 判斷分布（期望：G01→surface、G07→impact、G04→board；? ＝ 平手或無法解析）：")
    for g in sorted(by_g):
        cnt = collections.Counter(res[i[0]][0] for i in items if i[3]["group"] == g and i[0] in res)
        print("  %s 期望 %-7s：%s → 對 %d/%d" % (g, GROUP_CAUSE[g], dict(cnt), cnt[GROUP_CAUSE[g]], sum(cnt.values())))
    print("提醒：G01、G07 各自只有 1 片實體模組，這個數字只能當參考。")


def cmd_test(args):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    items = []
    for key, objs in sub.items():
        if "/EO/" not in key:
            continue
        i = os.path.basename(key)[:-4]
        ir_hot = any(o["label"] == "hotspot" for o in sub.get("test/IR/image/%s.jpg" % i, []))
        for j, o in enumerate(objs):
            if o["label"] != "crack" or (ir_hot and not args.all):
                continue
            items.append(("%s_%d" % (i, j), os.path.join(args.data_root, key), o["points"],
                          dict(key=key, idx=j, ir_hotspot=ir_hot, old_reason=o.get("reason", ""))))
    if args.limit:
        items = items[:args.limit]
    print("要判斷的 crack：%d 個（%s）" % (len(items), "全部" if args.all else "只取 IR 沒有 hotspot 的"))
    res = run(items, args, "test")
    if not res or not args.out:
        return
    st = collections.Counter()
    for iid, _, _, meta in items:
        c = res[iid][0]
        st["VLM 判 " + c] += 1
        if c not in OPTIONS:
            st["平手或無法解析，保留原 reason"] += 1
            continue
        if c == "board" and not meta["ir_hotspot"]:
            st["判 board 但 IR 沒有 hotspot（train 從未出現）"] += 1
        o = sub[meta["key"]][meta["idx"]]
        if o.get("reason") != OPTIONS[c][1]:
            st["reason 有改"] += 1
        o["reason"] = OPTIONS[c][1]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for k, n in sorted(st.items()):
        print("  %-40s %4d" % (k, n))
    print("已寫入", args.out, "（記得跑 data/make_submission.py --check）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("eval-train", "test"):
        p = sp.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen2.5-VL-32B-Instruct", help="Hugging Face 名稱或本機路徑")
        p.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="每張圖送進模型的最大像素數（Qwen2.5-VL processor 參數）")
        p.add_argument("--votes", type=int, default=3, help="選項順序輪換幾次後多數決（3 = 每個選項各當一次 A）")
        p.add_argument("--out-dir", default=os.path.join(ROOT, "outputs", "vlm_crack"), help="逐筆結果 jsonl")
        p.add_argument("--dump-dir", default=None, help="把餵給 VLM 的圖存下來，方便人工抽查")
        p.add_argument("--dry-run", action="store_true", help="不載模型，只產生圖（搭配 --dump-dir）")
        p.add_argument("--resume", action="store_true", help="接著上次的 jsonl 繼續，已判過的跳過")
        p.add_argument("--limit", type=int, default=0, help="只跑前 N 個（eval-train 是每組前 N 個；測試腳本用）")
        if name == "eval-train":
            p.add_argument("--max-per-group", type=int, default=40)
        else:
            p.add_argument("--sub", required=True)
            p.add_argument("--out", default=None, help="改寫 reason 後的 submission")
            p.add_argument("--all", action="store_true", help="IR 有 hotspot 的 crack 也判（預設交給規則）")
            p.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    args = ap.parse_args()
    {"eval-train": cmd_eval_train, "test": cmd_test}[args.cmd](args)


if __name__ == "__main__":
    main()
