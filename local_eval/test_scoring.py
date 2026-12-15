# -*- coding: utf-8 -*-
"""用官方 evaluation kit README 的小算例檢查 scoring.py。

    python local_eval/test_scoring.py      （也可以用 pytest 跑）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import ClassImage, f1, f1_tiou, text_aggregate, to_poly  # noqa: E402


def rect(x0, y0, x1, y1):
    return to_poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def close(a, b, tol=1e-4):
    return abs(a - b) < tol


def readme_case():
    G = [rect(0, 0, 10, 10), rect(20, 0, 30, 10)]                      # GT A、B
    P = [rect(0, 0, 10, 8), rect(0, 0, 10, 5), rect(5, 0, 30, 10)]       # P1、P2、P3
    return G, P


def test_points_rules():
    assert to_poly([[10, 20], [0, 0]]).area == 200                          # 2 點 = 矩形，順序不影響
    assert close(to_poly([[0, 0], [10, 10], [10, 0], [0, 10]]).area, 25)    # 8 字形 buffer(0) 後剩一個三角形
    assert to_poly([[0, 0], [5, 5], [10, 10]]) is None                      # 共線 = 無效多邊形
    assert to_poly([[3, 0], [3, 9]]) is None                                # 2 點 x 相同 = 無效


def test_readme_tiou_example():
    """第 5 節小算例：r(A)=0.64、r(B)=0.4；s=0.8、0（重複）、0.32；F1_crack≈0.4346。"""
    G, P = readme_case()
    ci = ClassImage(G, P)
    assert close(ci.s_full[0], 0.8) and close(ci.s_full[1], 0.5) and close(ci.s_full[2], 0.32)
    sum_r, n_gt, sum_s, n_pred = ci.evaluate()
    assert close(sum_r, 1.04) and n_gt == 2 and close(sum_s, 1.12) and n_pred == 3
    P_, R_, F_ = f1(sum_r, n_gt, sum_s, n_pred)
    assert close(R_, 0.52) and close(P_, 0.37333) and close(F_, 0.4346)


def test_readme_invalid_polygon():
    """再多送一個無效多邊形：P = 1.12 / 4 = 0.28，F1_crack 降為 0.364。"""
    G, P = readme_case()
    ci = ClassImage(G, P + [to_poly([[0, 0], [5, 5], [10, 10]])])
    P_, R_, F_ = f1(*ci.evaluate())
    assert close(P_, 0.28) and close(F_, 0.364, 1e-3)


def test_keep_mask_and_dup():
    """拿掉 P1 之後，P2 不再是重複框，s(P2)=0.5；A 的 r 改由 P2 或 P3（交集都是 50，取較前面的 P2）。"""
    G, P = readme_case()
    ci = ClassImage(G, P)
    sum_r, _, sum_s, n_pred = ci.evaluate(keep=[False, True, True])
    assert n_pred == 2 and close(sum_s, 0.5 + 0.32)
    assert close(sum_r, 0.5 * 0.5 + 0.4)  # r(A) = IoU 0.5 × 覆蓋 0.5


def test_f1_tiou_mean():
    """沒有 GT 也沒有預測的類別不列入平均；有預測但沒有 GT 的類別以 0 列入。"""
    s, _ = f1_tiou({"solar_panel": (1.0, 1, 1.0, 1)})
    assert close(s, 1.0)
    s, _ = f1_tiou({"solar_panel": (1.0, 1, 1.0, 1), "crack": (0.0, 0, 0.0, 3)})
    assert close(s, 0.5)


def test_match():
    """第 6 節：IoU ≥ 0.5 才配對、一對一。P1 與 A（IoU 0.8）配對；P2 與 A 雖然 IoU 0.5，但 A 已配對；P3 IoU 0.4 不配對。"""
    G, P = readme_case()
    m = ClassImage(G, P).match()
    assert [(g, p) for g, p, _ in m] == [(0, 0)]
    m = ClassImage(G, P).match(keep=[False, True, True])
    assert [(g, p) for g, p, _ in m] == [(0, 1)]  # 剛好 0.5 也算


def test_readme_text_example():
    """第 7.5 節小算例的四種情況。"""
    G = {"A", "B"}
    base = [("A", 0.8), ("A", 0.6), ("A", 0.0)]
    t, raw, _ = text_aggregate(G, base + [("B", 0.7), ("B", 0.5)])
    assert close(raw, 0.525) and close(t, 0.5625)
    assert text_aggregate(G, base)[0] == 0                                   # B 沒有任何配對
    assert text_aggregate(G, base + [("B", 0.1), ("B", -0.2)])[0] == 0       # m_B ≤ 0
    t, raw, _ = text_aggregate(G, base + [("B", 0.2), ("B", 0.2)])
    assert close(raw, 0.28) and t == 0                                       # raw ≤ 0.30


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("通過", name)
            n += 1
    print("全部 {} 項測試通過".format(n))
