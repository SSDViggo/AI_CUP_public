# -*- coding: utf-8 -*-
"""依官方 evaluation kit README（author-kit_1012）實作的本地評分核心。

  第 3.1 節  points → 多邊形（2 點 = 軸對齊矩形；不合法用 buffer(0) 修復；面積 0 = 無效多邊形）
  第 5 節    F1_TIoU：每類別 r(g)、s(p)、重複框、跨整個 subset 彙整，三類別取平均
  第 6 節    實例配對：同類別、IoU ≥ 0.5、依 IoU 由大到小貪婪一對一
  第 7 節    F1_TEXT：配對成功的 GT 算單句分數 s → 各成因類別平均 → 調和平均 raw → (raw−0.3)/0.4

本檔只有純計算（不讀檔），方便單元測試（test_scoring.py）。
ClassImage 先把「一張影像、一個類別」的所有交集算好，之後用 keep 遮罩挑選要保留的預測，
所以掃信心門檻時不必重算幾何（sweep_conf.py）。
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon, box

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


# ---------------------------------------------------------------- 幾何
def to_poly(points):
    """points → shapely 幾何；無效多邊形（面積 0、點數不對）回傳 None。"""
    try:
        pts = [(float(x), float(y)) for x, y in points]
    except (TypeError, ValueError):
        return None
    if len(pts) < 2:
        return None
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        g = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
    if g.is_empty or g.area <= 0:
        return None
    return g


def _inter_matrix(G, P):
    """G、P：幾何（或 None）的 list。回傳交集面積矩陣 [len(G), len(P)]。先用外接框篩掉不可能重疊的組合。"""
    inter = np.zeros((len(G), len(P)))
    gi = [i for i, g in enumerate(G) if g is not None]
    pj = [j for j, p in enumerate(P) if p is not None]
    if not gi or not pj:
        return inter
    gb = shapely.bounds(np.array([G[i] for i in gi], dtype=object))
    pb = shapely.bounds(np.array([P[j] for j in pj], dtype=object))
    ox = np.minimum(gb[:, None, 2], pb[None, :, 2]) - np.maximum(gb[:, None, 0], pb[None, :, 0])
    oy = np.minimum(gb[:, None, 3], pb[None, :, 3]) - np.maximum(gb[:, None, 1], pb[None, :, 1])
    a, b = np.nonzero((ox > 0) & (oy > 0))
    if len(a):
        ga = np.array([G[gi[k]] for k in a], dtype=object)
        pa = np.array([P[pj[k]] for k in b], dtype=object)
        inter[np.array(gi)[a], np.array(pj)[b]] = shapely.area(shapely.intersection(ga, pa))
    return inter


class ClassImage:
    """一張影像、一個類別的 GT 與預測（預測依提交檔中的順序）。"""

    def __init__(self, gt_geoms, pred_geoms):
        self.G, self.P = list(gt_geoms), list(pred_geoms)
        n, m = len(self.G), len(self.P)
        self.aG = np.array([g.area if g is not None else 0.0 for g in self.G])
        self.aP = np.array([p.area if p is not None else 0.0 for p in self.P])
        self.inter = _inter_matrix(self.G, self.P)
        union = self.aG[:, None] + self.aP[None, :] - self.inter
        self.iou = np.where(self.inter > 0, self.inter / np.maximum(union, 1e-12), 0.0)

        # 第 5 節第 2 步：每個預測對應「交集面積最大」的 GT（同分取較前面的 GT；argmax 取第一個）與 s(p)
        self.assign = np.full(m, -1)
        self.s_full = np.zeros(m)
        for j in range(m):
            if n == 0 or self.inter[:, j].max() <= 0:
                continue
            g = int(np.argmax(self.inter[:, j]))
            self.assign[j] = g
            others = [k for k in range(n) if k != g and self.inter[k, j] > 0]
            o = 0.0
            if others:
                u = shapely.union_all([self.G[k] for k in others])
                o = self.P[j].intersection(u).difference(self.G[g]).area / self.aP[j]
            self.s_full[j] = self.iou[g, j] * (1.0 - o)

    def evaluate(self, keep=None):
        """keep：bool 陣列（哪些預測要保留），None = 全部。回傳 (Σr, GT 數, Σs, 預測數)。"""
        m = len(self.P)
        keep = np.ones(m, bool) if keep is None else np.asarray(keep, bool)
        n_pred = int(keep.sum())
        sum_r = 0.0
        if len(self.G) and n_pred:
            inter = np.where(keep[None, :], self.inter, 0.0)
            for g in range(len(self.G)):
                if inter[g].max() <= 0:
                    continue
                j = int(np.argmax(inter[g]))  # 交集面積最大；同分取提交檔中較前面的預測
                sum_r += self.iou[g, j] * self.inter[g, j] / self.aG[g]
        # 第 3 步：同一個 GT 的多個預測只保留 s 最高的一個（同分保留較前面的），其餘記 0
        best = {}
        for j in np.nonzero(keep)[0]:
            g = self.assign[j]
            if g < 0:
                continue
            if g not in best or self.s_full[j] > best[g]:
                best[g] = self.s_full[j]
        return sum_r, len(self.G), float(sum(best.values())), n_pred

    def match(self, keep=None, thr=0.5):
        """第 6 節：IoU ≥ thr，依 (IoU 大→小, GT 先後, 預測先後) 貪婪一對一。回傳 [(gt 索引, 預測索引, IoU)]。"""
        keep = np.ones(len(self.P), bool) if keep is None else np.asarray(keep, bool)
        g_idx, p_idx = np.nonzero((self.iou >= thr) & keep[None, :])
        cand = sorted(zip(g_idx, p_idx), key=lambda t: (-self.iou[t[0], t[1]], t[0], t[1]))
        used_g, used_p, out = set(), set(), []
        for g, p in cand:
            if g in used_g or p in used_p:
                continue
            used_g.add(g)
            used_p.add(p)
            out.append((int(g), int(p), float(self.iou[g, p])))
        return out


def f1(sum_r, n_gt, sum_s, n_pred):
    R = sum_r / n_gt if n_gt else 0.0
    P = sum_s / n_pred if n_pred else 0.0
    return P, R, (2 * P * R / (P + R) if P + R > 0 else 0.0)


def f1_tiou(totals):
    """totals：{類別: (Σr, GT 數, Σs, 預測數)}（已跨整個 subset 加總）。
    回傳 (F1_TIoU, {類別: (P, R, F1)})；既沒有 GT 也沒有預測的類別不列入平均。"""
    per, used = {}, []
    for c in CLASSES:
        t = totals.get(c, (0.0, 0, 0.0, 0))
        per[c] = f1(*t)
        if t[1] > 0 or t[3] > 0:
            used.append(per[c][2])
    return (sum(used) / len(used) if used else 0.0), per


# ---------------------------------------------------------------- 文字
def is_blank(reason):
    return not isinstance(reason, str) or not reason.strip()


def text_aggregate(categories, records):
    """第 7.5 節。categories：subset 中所有異常 GT 的成因類別集合 G；
    records：配對成功的 GT 的 [(成因類別, s)]。回傳 (F1_TEXT, raw, {類別: (平均 s 或 None, 配對數)})。"""
    by = {k: [] for k in categories}
    for k, s in records:
        by.setdefault(k, []).append(s)
    detail = {k: ((sum(v) / len(v)) if v else None, len(v)) for k, v in by.items()}
    if not categories:
        return 0.0, 0.0, detail
    ms = [detail[k][0] for k in categories]
    if any(m is None or m <= 0 for m in ms):
        raw = 0.0
    else:
        raw = len(ms) / sum(1.0 / m for m in ms)
    return min(max((raw - 0.30) / 0.40, 0.0), 1.0), raw, detail


class BertSingleScore:
    """第 7.2、7.3 節的單句分數 s：與該成因類別每個參考描述的 BERTScore F1（rescale 後）取最高。結果會快取。"""

    def __init__(self, device=None):
        import torch
        from bert_score import BERTScorer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                                 rescale_with_baseline=True, device=device)
        self.cache = {}

    def score_many(self, items):
        """items：[(reason, refs tuple)] → [s]。空白 reason 直接記 0。"""
        todo = [(r.strip(), refs) for r, refs in items
                if not is_blank(r) and (r.strip(), refs) not in self.cache]
        todo = list(dict.fromkeys(todo))
        if todo:
            _, _, F = self.scorer.score([r for r, _ in todo], [list(refs) for _, refs in todo])
            for key, f in zip(todo, F.tolist()):
                self.cache[key] = f if math.isfinite(f) else 0.0
        return [0.0 if is_blank(r) else self.cache[(r.strip(), refs)] for r, refs in items]
