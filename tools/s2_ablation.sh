#!/usr/bin/env bash
# 第二階段（助教固定 val，168 對）的消融表：每一步都用 score_val.py 評分。
#
#   bash tools/s2_ablation.sh                       # 預設：官方偵測器＋官方 Qwen（都看過 val，只能當參考）
#   DET=prb/runs/train/pv_s2/weights/best.pt QWEN=weights/qwen_reason_s2 TAG=s2train bash tools/s2_ablation.sh
#
# 需要：data/s2/test/{EO,IR}/image（val 168 對）、data/s2/train/{EO,IR}/{image,label}（train.csv 878 對）、
#       weights/quad_refine_s2train.pt（v1）與 weights/quad_refine_s2train_v2.pt（v2），兩者都只用 train.csv 訓練。
# 結果：outputs/s2_<TAG>/<步驟>/submission.json、score.json，最後印出消融表（也存成 outputs/s2_<TAG>/ablation.md）。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
[ -x "$PY" ] || PY=python
DET=${DET:-prb/runs/train/pv/weights/best.pt}
QWEN=${QWEN:-weights/qwen_reason}
TAG=${TAG:-official}
VAL_ROOT=data/s2/test
TRAIN_ROOT=data/s2/train
W=outputs/s2_$TAG
SV=stage2_deliver/stage2_val_release
mkdir -p "$W"
echo "偵測器 $DET｜Qwen $QWEN｜輸出 $W"

score() {  # $1 = 步驟資料夾
  [ -f "$W/$1/score.json" ] || $PY $SV/score_val.py --pred "$W/$1/submission.json" --val $SV/val.csv \
      --train-root data/train --json-out "$W/$1/score.json" > "$W/$1/score.log" 2>&1
}

# 1. base：官方 baseline 流程（IR 轉灰階 → 偵測 → 門檻 0.25 → Qwen 寫 reason）
B=$W/base
if [ ! -f "$B/submission.json" ]; then
  mkdir -p "$B"
  $PY tools/ir_gray.py --images $VAL_ROOT/IR/image --out $B/test_IR_gray
  (cd prb && ../$PY detect.py --weights ../$DET --source ../$VAL_ROOT/EO/image --img-size 1280 --conf-thres 0.05 \
      --iou-thres 0.45 --save-txt --save-conf --nosave --no-trace --device 0 --project ../$B/detect --name test_EO --exist-ok)
  (cd prb && ../$PY detect.py --weights ../$DET --source ../$B/test_IR_gray --img-size 1280 --conf-thres 0.05 \
      --iou-thres 0.45 --save-txt --save-conf --nosave --no-trace --device 0 --project ../$B/detect --name test_IR --exist-ok)
  $PY reason/yolo2dets.py --test-root $VAL_ROOT --eo-labels $B/detect/test_EO/labels --ir-labels $B/detect/test_IR/labels \
      --prb-dir prb --weights $DET --conf solar_panel=0.25,hotspot=0.25,crack=0.25 --out $B/detections.json
  $PY reason/build_sft_data.py --train-root $TRAIN_ROOT --out $B/sft_data --val-ratio 0.15
  $PY reason/infer_submission.py --dets $B/detections.json --model $QWEN --candidates $B/sft_data/candidates.json \
      --mode snap --out $B/submission.json
fi
score base

# 2. ＋四邊形修正器 v1／v2（只用 train.csv 訓練）
for v in "quad_v1:weights/quad_refine_s2train.pt" "quad_v2:weights/quad_refine_s2train_v2.pt"; do
  n=${v%%:*}; wt=${v#*:}
  [ -f "$W/$n/submission.json" ] || $PY tools/quad_refine.py apply --sub $B/submission.json --out $W/$n/submission.json \
      --img-root $VAL_ROOT --ir-dir $B/test_IR_gray --weights $wt
  score $n
done

# 3. ＋灰階亮帶補 hotspot（旁路二極體）
[ -f "$W/quad_v2_band/submission.json" ] || $PY tools/band_hotspot.py apply --sub $W/quad_v2/submission.json \
    --img-dir $VAL_ROOT/IR/image --site all --need-links 0 --cz 1.5 --cov 0.85 --out $W/quad_v2_band/submission.json
score quad_v2_band

# 消融表
$PY - "$W" <<'EOF'
import json, os, sys
W = sys.argv[1]
rows = [("base", "官方 baseline 流程"), ("quad_v1", "＋四邊形修正器 v1"), ("quad_v2", "＋四邊形修正器 v2"),
        ("quad_v2_band", "＋灰階亮帶補 hotspot")]
out = ["| 步驟 | 總分 | F1_TIoU | panel | hotspot | crack | F1_TEXT（原始） |", "|---|---|---|---|---|---|---|"]
for d, name in rows:
    p = os.path.join(W, d, "score.json")
    if not os.path.exists(p):
        continue
    s = json.load(open(p, encoding="utf-8"))
    raw = s.get("text_detail", {}).get("raw", float("nan"))
    out.append("| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f（%.4f） |" % (
        name, s["score"], s["F1_TIoU"], s["TIoU_solar_panel"], s["TIoU_hotspot"], s["TIoU_crack"], s["F1_TEXT"], raw))
txt = "\n".join(out)
print(txt)
open(os.path.join(W, "ablation.md"), "w", encoding="utf-8").write(txt + "\n")
EOF
