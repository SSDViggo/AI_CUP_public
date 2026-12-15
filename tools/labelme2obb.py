"""labelme 標註 → Ultralytics YOLO-OBB 資料集（四邊形）。
用法：
  python tools/labelme2obb.py --out outputs_obb/ds                  # 依群組切分（和 PRB 公平比較）
  python tools/labelme2obb.py --out outputs_obb/ds_all --all-train  # 全部資料（最終上傳用）
"""
import argparse, json, os, re, shutil
from pathlib import Path
import numpy as np, cv2

NAMES = ['crack', 'hotspot', 'solar_panel']
ap = argparse.ArgumentParser()
ap.add_argument('--train-root', default='data/train')
ap.add_argument('--out', required=True)
ap.add_argument('--val-ids', default='local_eval/splits/val_ids.txt')
ap.add_argument('--all-train', action='store_true')
a = ap.parse_args()

val_ids = set() if a.all_train else {l.strip() for l in open(a.val_ids, encoding='utf-8') if l.strip()}
out = Path(a.out)
if out.exists():
    shutil.rmtree(out)
for s in ('train', 'val'):
    (out / 'images' / s).mkdir(parents=True); (out / 'labels' / s).mkdir(parents=True)

def quad(pts, typ):
    p = np.array(pts, dtype=np.float32)
    if typ == 'rectangle' or len(p) == 2:                 # 兩點矩形 → 四角
        (x1, y1), (x2, y2) = p[0], p[1]
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    if len(p) == 4:
        return p
    return cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)   # 多邊形 → 最小外接旋轉矩形

st = {'train': 0, 'val': 0, 'obj': 0, 'skip': 0, '非四點標註': 0}
for mod in ('EO', 'IR'):
    for lj in sorted((Path(a.train_root) / mod / 'label').glob('*.json')):
        d = json.load(open(lj, encoding='utf-8'))
        m = re.search(r'train_\d+', lj.stem)
        img = Path(a.train_root) / mod / 'image' / (lj.stem + '.jpg')
        if not img.exists() or not m:
            st['skip'] += 1; continue
        W, H = d.get('imageWidth'), d.get('imageHeight')
        if not W:
            H, W = cv2.imdecode(np.fromfile(str(img), np.uint8), 0).shape
        lines = []
        for s in d.get('shapes', []):
            if s['label'] not in NAMES:
                continue
            if len(s['points']) not in (2, 4):
                st['非四點標註'] += 1
            q = quad(s['points'], s.get('shape_type'))
            q[:, 0] = np.clip(q[:, 0] / W, 0, 1); q[:, 1] = np.clip(q[:, 1] / H, 0, 1)
            lines.append(f"{NAMES.index(s['label'])} " + ' '.join(f'{v:.6f}' for v in q.ravel()))
        lines = list(dict.fromkeys(lines))                  # 去掉重複標註
        split = 'val' if m.group(0) in val_ids else 'train'
        name = f'{mod}_{lj.stem}'
        dst = out / 'images' / split / (name + '.jpg')
        try:
            os.link(img, dst)
        except OSError:
            shutil.copy2(img, dst)
        (out / 'labels' / split / (name + '.txt')).write_text('\n'.join(lines) + ('\n' if lines else ''))
        st[split] += 1; st['obj'] += len(lines)

if a.all_train:   # Ultralytics 一定要有 val：抽 5% 影像只供監看（會偏高）
    for f in sorted((out / 'images' / 'train').glob('*.jpg'))[::20]:
        os.link(f, out / 'images' / 'val' / f.name)
        shutil.copy2(out / 'labels' / 'train' / (f.stem + '.txt'), out / 'labels' / 'val' / (f.stem + '.txt'))

(out / 'data.yaml').write_text(
    f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
    + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)), encoding='utf-8')
print(st, '→', out / 'data.yaml')