"""YOLO11-OBB 對測試集預測 → submission.json（四邊形），reason 從 baseline 提交檔搬過來。
用法：
python tools/obb2submission.py --weights runs/obb/outputs_obb/all_m-3/weights/best.pt \
  --template outputs/submission.json --out outputs/obb_all/submission.json
"""
import argparse, json, os
from collections import Counter
from shapely.geometry import Polygon
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--template', default='outputs/submission.json', help='baseline 提交檔：取影像 key 與 reason')
ap.add_argument('--eo-dir', default='data/test/EO/image')
ap.add_argument('--ir-dir', default='outputs/test_IR_gray', help='已轉灰階的測試 IR')
ap.add_argument('--out', required=True)
ap.add_argument('--conf', default='solar_panel=0.25,hotspot=0.25,crack=0.25')
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--match-iou', type=float, default=0.5)
a = ap.parse_args()

conf = {k: float(v) for k, v in (s.split('=') for s in a.conf.split(','))}
T = json.load(open(a.template, encoding='utf-8'))
keys = list(T.keys())
sample = next(o for v in T.values() for o in v)
print('key 範例：', keys[0], '\n物件範例：', sample)
as_int = isinstance(sample['points'][0][0], int)
panel_has_reason = any('reason' in o for v in T.values() for o in v if o['label'] == 'solar_panel')

def resolve(key):
    parts = key.replace('\\', '/').split('/')
    mod = 'IR' if 'IR' in parts else 'EO'
    p = os.path.join(a.ir_dir if mod == 'IR' else a.eo_dir, parts[-1])
    if not os.path.exists(p):
        raise SystemExit(f'找不到影像：{key} → {p}（請把 key 範例貼給 Claude）')
    return p, mod

def poly(pts):
    g = Polygon(pts)
    return g if g.is_valid else g.buffer(0)

def piou(g1, g2):
    inter = g1.intersection(g2).area
    u = g1.area + g2.area - inter
    return inter / u if u > 0 else 0.0

glob_fb = {}
for lab in ('crack', 'hotspot'):
    c = Counter(o['reason'] for v in T.values() for o in v if o['label'] == lab and o.get('reason')).most_common(1)
    glob_fb[lab] = c[0][0] if c else ''

model = YOLO(a.weights)
names = model.names
out, st = {}, Counter()
for i, key in enumerate(keys):
    p, mod = resolve(key)
    r = model.predict(p, imgsz=a.imgsz, conf=0.05, iou=0.7, max_det=1500, verbose=False)[0]
    objs = []
    if r.obb is not None and len(r.obb):
        for q, c, s in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy()):
            lab = names[int(c)]
            if s < conf.get(lab, 0.25):
                continue
            if (lab == 'crack' and mod != 'EO') or (lab == 'hotspot' and mod != 'IR'):
                continue          # crack 只在 EO、hotspot 只在 IR（官方後處理同規則）
            pts = [[int(round(x)), int(round(y))] if as_int else [round(float(x), 1), round(float(y), 1)] for x, y in q]
            objs.append({'label': lab, 'points': pts})
    # 異常框取代面板：刪掉和異常框 IoU ≥ 0.5 的面板（官方後處理同規則）
    anom = [poly(o['points']) for o in objs if o['label'] != 'solar_panel']
    if anom:
        objs = [o for o in objs if o['label'] != 'solar_panel'
                or max(piou(poly(o['points']), g) for g in anom) < 0.5]
    # reason：同影像同類別 IoU ≥ 門檻 → 沿用 baseline；否則同影像最常見；再否則全域最常見
    refs = [o for o in T.get(key, []) if o.get('reason')]
    for o in objs:
        if o['label'] == 'solar_panel':
            if panel_has_reason:
                o['reason'] = ''
            continue
        g, best, bv = poly(o['points']), None, a.match_iou
        for rf in refs:
            if rf['label'] == o['label']:
                v = piou(g, poly(rf['points']))
                if v >= bv:
                    best, bv = rf, v
        if best:
            o['reason'] = best['reason']; st['reason 搬移'] += 1
        else:
            same = Counter(rf['reason'] for rf in refs if rf['label'] == o['label']).most_common(1)
            o['reason'] = same[0][0] if same else glob_fb[o['label']]
            st['reason 同圖' if same else 'reason 全域'] += 1
    for o in objs:
        st[o['label']] += 1
    out[key] = objs
    if (i + 1) % 200 == 0:
        print(f'{i + 1}/{len(keys)}', dict(st))

os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
base_cnt = Counter(o['label'] for v in T.values() for o in v)
print('OBB：', dict(st), '\nbaseline：', dict(base_cnt), '\n→', a.out)