# -*- coding: utf-8 -*-
"""熱點兩階段分類：IR 面板 → 相對手工特徵 → 單調 GBDT 判斷是否為熱點，補進 submission。

背景（problem.md P2）：熱點有兩種型態——局部熱點（面板內 p99−p50 高）與整片偏熱（旁路二極體／電池串，亮像素比例高）。
官方偵測器在新場景（依 group 切分的驗證集）hotspot F1 約 0.09。這裡把每片面板和「同一張圖其他面板」比較，
並限制特徵越高只會越像熱點（單調限制），新場景 F1 約 0.57（P 0.89、R 0.42；用 GT 面板框評估）。

步驟（只需要 CPU）：
  python tools/hotspot_cls.py feats      # 訓練標註 → outputs/hotspot_cls/feats.npz
  python tools/hotspot_cls.py eval       # train 組訓練、val 組（新場景）評估，印出各精確度對應的門檻
  python tools/hotspot_cls.py train      # 全部編號訓練 → weights/hotspot_gbdt.joblib
  python tools/hotspot_cls.py apply --sub <輸入 submission> --out <輸出> --thr <門檻>
"""
import argparse, csv, glob, json, os, re
from collections import Counter

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

FEAT_NAMES = ['平均亮度', '亮度標準差', '亮度中位數', 'p99−p50', '(p99−p50)/MAD', '亮像素比例', '邊緣密度']
GB = dict(max_depth=3, learning_rate=0.05, max_iter=300, class_weight='balanced',
          monotonic_cst=[1] * 7, random_state=0)


# ---------- 特徵（訓練與套用共用，兩邊一定要一致） ----------
def read_gray(path):
    g = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f'讀不到影像：{path}')
    return g


def rect(pts, W, H):
    p = np.array(pts, float)
    return (int(max(0, p[:, 0].min())), int(max(0, p[:, 1].min())),
            int(min(W, p[:, 0].max())), int(min(H, p[:, 1].max())))


def hand(gray, edges, r):
    x0, y0, x1, y1 = r
    g = gray[y0:y1, x0:x1].astype(np.float32)
    e = edges[y0:y1, x0:x1]
    if g.size < 4:
        return np.zeros(7, np.float32)
    p50, p99 = np.percentile(g, [50, 99])
    mad = np.median(np.abs(g - p50)) + 1e-3
    return np.array([g.mean(), g.std(), p50, p99 - p50, (p99 - p50) / mad,
                     np.mean(g > p50 + 3 * mad), e.mean() / 255.0], np.float32)


def rel_feats(gray, rects):
    """每片面板的 7 個手工特徵，換算成「和同一張圖其他面板相比」的相對值。"""
    edges = cv2.Canny(gray, 50, 150)
    hs = np.stack([hand(gray, edges, r) for r in rects])
    med = np.median(hs, 0)
    mad = np.median(np.abs(hs - med), 0) + 1e-3
    return (hs - med) / mad


# ---------- feats ----------
def cmd_feats(a):
    R, Y, IDS = [], [], []
    files = sorted(glob.glob(os.path.join(a.train_root, 'IR', 'label', '*.json')))
    for k, f in enumerate(files):
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.search(r'train_\d+', stem)
        if not m:
            continue
        shapes = [s for s in json.load(open(f, encoding='utf-8')).get('shapes', [])
                  if s['label'] in ('solar_panel', 'hotspot')]
        if len(shapes) < 2:
            continue
        gray = read_gray(os.path.join(a.train_root, 'IR', 'image', stem + '.jpg'))
        H, W = gray.shape
        R.append(rel_feats(gray, [rect(s['points'], W, H) for s in shapes]))
        Y += [int(s['label'] == 'hotspot') for s in shapes]
        IDS += [m.group(0)] * len(shapes)
        if (k + 1) % 200 == 0:
            print(f'{k + 1}/{len(files)}')
    os.makedirs(os.path.dirname(a.feats), exist_ok=True)
    np.savez(a.feats, rel=np.concatenate(R), y=np.array(Y), ids=np.array(IDS))
    print(f'完成：{len(Y)} 片面板，其中 hotspot {sum(Y)} 片 → {a.feats}')


# ---------- eval ----------
def report(tag, y, p):
    P, R, _ = precision_recall_curve(y, p)
    f1 = 2 * P * R / (P + R + 1e-9); j = f1.argmax()
    hit = y[np.argsort(-p)[:y.sum()]].sum()
    print(f'  {tag:26s} AUC {roc_auc_score(y, p):.3f}  AP {average_precision_score(y, p):.3f}  '
          f'最佳F1 {f1[j]:.3f}（P {P[j]:.2f} R {R[j]:.2f}）  前{y.sum()}名命中 {hit}')


def cmd_eval(a):
    d = np.load(a.feats)
    val = {l.strip() for l in open(a.val_ids, encoding='utf-8') if l.strip()}
    v = np.array([i in val for i in d['ids']])
    X, y_all = d['rel'], d['y']
    y = y_all[v]
    print(f'train 組 {(~v).sum()} 片（hotspot {y_all[~v].sum()}）、val 組 {v.sum()} 片（hotspot {y.sum()}）')
    print('單一特徵（不訓練）：')
    for j in (3, 5):
        report('相對 ' + FEAT_NAMES[j], y, X[v][:, j])
    m = HistGradientBoostingClassifier(**GB).fit(X[~v], y_all[~v])
    p = m.predict_proba(X[v])[:, 1]
    print('單調 GBDT（train 組訓練）：')
    report('單調 GBDT', y, p)
    print('各精確度要求對應的門檻（新場景）：')
    P, R, T = precision_recall_curve(y, p)
    for target in (0.9, 0.8, 0.7, 0.6, 0.5):
        idx = np.where(P[:-1] >= target)[0]
        if len(idx):
            j = idx[np.argmax(R[idx])]
            print(f'  P ≥ {target}：門檻 {T[j]:.3f} → P {P[j]:.2f}  R {R[j]:.2f}')


# ---------- train ----------
def cmd_train(a):
    d = np.load(a.feats)
    m = HistGradientBoostingClassifier(**GB).fit(d['rel'], d['y'])
    os.makedirs(os.path.dirname(a.model), exist_ok=True)
    joblib.dump(m, a.model)
    print(f'已用全部 {len(d["y"])} 片面板訓練並存檔：{a.model}')


# ---------- apply ----------
def cmd_apply(a):
    clf = joblib.load(a.model)
    S = json.load(open(a.sub, encoding='utf-8'))
    Rs = json.load(open(a.reasons, encoding='utf-8'))
    hot = [o['reason'] for v in Rs.values() for o in v if o['label'] == 'hotspot' and o.get('reason')]
    glob_r = Counter(hot).most_common(1)[0][0]
    s = Counter(r for r in hot if '旁路二極體' in r or '電池串' in r).most_common(1)
    string_r = s[0][0] if s else glob_r

    st, before, probs, added = Counter(), 0, [], []
    for key, objs in S.items():
        parts = key.replace('\\', '/').split('/')
        if 'IR' not in parts:
            continue
        before += sum(o['label'] == 'hotspot' for o in objs)
        idx = [i for i, o in enumerate(objs) if o['label'] in ('solar_panel', 'hotspot')]
        if len(idx) < a.min_panels:              # 面板太少時「和鄰居比」不可靠
            st['略過：面板太少'] += 1
            continue
        gray = read_gray(os.path.join(a.ir_dir, parts[-1]))
        H, W = gray.shape
        rel = rel_feats(gray, [rect(objs[i]['points'], W, H) for i in idx])
        prob = clf.predict_proba(rel)[:, 1]
        same = Counter(o['reason'] for o in Rs.get(key, [])
                       if o['label'] == 'hotspot' and o.get('reason')).most_common(1)
        for k, i in enumerate(idx):
            o = objs[i]
            if o['label'] != 'solar_panel':
                continue
            probs.append(prob[k])
            if prob[k] < a.thr:
                continue
            o['label'] = 'hotspot'
            if same:
                o['reason'] = same[0][0]; how = '同圖 reason'
            elif rel[k, 5] > rel[k, 3]:          # 亮像素比例大 → 整片偏熱型
                o['reason'] = string_r; how = '整片偏熱型 reason'
            else:
                o['reason'] = glob_r; how = '全域 reason'
            st['新增：' + how] += 1
            added.append([key, i, f'{prob[k]:.3f}', f'{rel[k, 3]:.2f}', f'{rel[k, 5]:.2f}', how])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    log = os.path.splitext(a.out)[0] + '_added.csv'
    with open(log, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'obj_index', 'prob', '相對p99−p50', '相對亮像素比例', 'reason來源'])
        w.writerows(sorted(added, key=lambda r: -float(r[2])))
    probs = np.array(probs)
    n_add = sum(v for k, v in st.items() if k.startswith('新增'))
    print('面板分數分布：', '  '.join(f'P{q} {np.percentile(probs, q):.3f}' for q in (50, 90, 99, 99.9)))
    print(f'hotspot：原本 {before} 個，新增 {n_add} 個', dict(st))
    print('已寫入', a.out, '；新增清單', log)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--feats', default='outputs/hotspot_cls/feats.npz')
ap.add_argument('--model', default='weights/hotspot_gbdt.joblib')
sub = ap.add_subparsers(dest='cmd', required=True)
p = sub.add_parser('feats'); p.add_argument('--train-root', default='data/train')
p = sub.add_parser('eval'); p.add_argument('--val-ids', default='local_eval/splits/val_ids.txt')
sub.add_parser('train')
p = sub.add_parser('apply')
p.add_argument('--sub', required=True, help='要補熱點的 submission（框已修成四邊形）')
p.add_argument('--reasons', default='outputs/submission.json', help='借 reason 的 baseline submission')
p.add_argument('--ir-dir', default='outputs/test_IR_gray', help='已轉灰階的測試 IR')
p.add_argument('--thr', type=float, required=True)
p.add_argument('--min-panels', type=int, default=4)
p.add_argument('--out', required=True)
a = ap.parse_args()
{'feats': cmd_feats, 'eval': cmd_eval, 'train': cmd_train, 'apply': cmd_apply}[a.cmd](a)