#!/usr/bin/env bash
# 第一階段最終提交的完整流程：從原始測試影像一路產生 submission.json（Colab／Linux／Git Bash 都可以跑）。
#
#   bash colab/final_pipeline.sh                 # 輸出在 outputs_final/
#   W=outputs_xxx STOP_AFTER=combD010 bash colab/final_pipeline.sh
#
# 每一步的輸出已存在就跳過，所以中斷後重跑會從沒完成的步驟繼續。
# 步驟（括號內是當時的 Public 分數，供對照）：
#    1 官方 baseline（偵測＋Qwen reason）                       → $W/submission.json
#    2 IR 翻轉 TTA＋WBF                                         → $W/tta_wbf
#    3 混合偵測：EO 官方 detect、IR 用 TTA；門檻 0.55/0.25/0.275 → $W/mix_h025/submission.json（另存 hotspot 0.15 的 $W/mix/detections.json 給規則 B）
#    4 reason 改用 baseline 同位置框的                          → $W/mix_h025_rs
#    5 四邊形修正器 v1（全部 1046 個編號）＋ v2（之後只換框形用） → $W/rs_quadall、$W/rs_quadall_v2
#    6 成因規則（reason）                                       → $W/rs_quadall_rules
#    7 模組分類器（PVF-10＋InfraredSolarModules 預訓練、train 微調）打分數
#    8 多影格補標籤 mv_fill：規則 A／B／C／D、偽彩色刪框、灰階無佐證刪框
#    9 刪可疑 crack（crack_filter）                             → $W/combD010（0.8752297）
#   10 偽彩色刪 95 個 hotspot → 灰階亮帶 → 框形換成修正器 v2（crack 保留 v1） → $W/final_1202（0.8819671）
#   11 分段刪框 → 同一片模組 label 統一 → 框形換成 v2（hotspot_edits.py） → $W/final_1203（0.8864763）
#   12 12-04 最後上傳的 submission_3.json（Private 計分）= 步驟 11 的 final_1203 重新上傳，沒有額外步驟
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${W:-outputs_final}
DATA=${DATA:-data}
CLS=${CLS:-weights/module_cls_ext_cnx_mix_4060.pt}  # 步驟 7、8 用（產生 combD010 的那份，RTX 4060 訓練）
CLS_PRUNE=${CLS_PRUNE:-weights/module_cls_ext_cnx_mix.pt} # 步驟 10、11 用（A100 重訓、隊友 12-12 推上 git LFS 的那份，problem.md P17）
STOP_AFTER=${STOP_AFTER:-}
export USE_TF=0 PYTHONIOENCODING=utf-8
mkdir -p "$W"
log() { echo; echo "=== $(date '+%H:%M:%S') $*"; }
stop() { [ "$STOP_AFTER" = "$1" ] && { echo "STOP_AFTER=$1，結束"; exit 0; } || true; }
need() { for f in "$@"; do [ -e "$f" ] || { echo "缺少 $f（見 colab/README.md 的權重清單）"; exit 1; }; done; }

need $DATA/test/EO/image $DATA/test/IR/image $DATA/train/EO/label $DATA/train_groups.csv \
     prb/runs/train/pv/weights/best.pt weights/qwen_reason weights/quad_refine_all.pt weights/quad_refine_all_v2.pt "$CLS"

# 1. 官方 baseline
log "1 baseline"
[ -f $W/submission.json ] || $PY pipeline.py all --work $W --test-root $DATA/test --train-root $DATA/train --reason-model weights/qwen_reason
stop baseline

# 2. IR 翻轉 TTA＋WBF
log "2 IR TTA"
[ -d $W/tta_wbf/detect/test_IR/labels ] || $PY visualize_exprient/tta_wbf.py --all --no-compare --test-root $DATA/test \
    --ir-dir $W/test_IR_gray --baseline $W/detect --out $W/tta_wbf

# 3. 混合偵測
log "3 混合偵測"
for d in mix mix_h025; do
  mkdir -p $W/$d/detect
  [ -d $W/$d/detect/test_EO ] || cp -r $W/detect/test_EO $W/$d/detect/
  [ -d $W/$d/detect/test_IR ] || cp -r $W/tta_wbf/detect/test_IR $W/$d/detect/
  cp $W/detect/_detect.json $W/$d/detect/
done
[ -f $W/mix/detections.json ] || $PY pipeline.py dets --test-root $DATA/test --work $W/mix --conf solar_panel=0.55,hotspot=0.15,crack=0.275
[ -f $W/mix_h025/submission.json ] || $PY pipeline.py dets sft-data submit --test-root $DATA/test --train-root $DATA/train \
    --work $W/mix_h025 --reason-model weights/qwen_reason --conf solar_panel=0.55,hotspot=0.25,crack=0.275

# 4. reason 搬家
log "4 transplant reason"
[ -f $W/mix_h025_rs/submission.json ] || $PY tools/transplant_reason.py --boxes $W/mix_h025/submission.json \
    --reasons $W/submission.json --out $W/mix_h025_rs/submission.json

# 5. 四邊形修正器
log "5 四邊形修正器 v1／v2"
[ -f $W/rs_quadall/submission.json ] || $PY tools/quad_refine.py apply --sub $W/mix_h025_rs/submission.json \
    --weights weights/quad_refine_all.pt --img-root $DATA/test --ir-dir $W/test_IR_gray --out $W/rs_quadall/submission.json
[ -f $W/rs_quadall_v2/submission.json ] || $PY tools/quad_refine.py apply --sub $W/mix_h025_rs/submission.json \
    --weights weights/quad_refine_all_v2.pt --img-root $DATA/test --ir-dir $W/test_IR_gray --out $W/rs_quadall_v2/submission.json

# 6. 成因規則
log "6 cause_rules"
[ -f $W/rs_quadall_rules/submission.json ] || $PY tools/cause_rules.py apply --sub $W/rs_quadall/submission.json \
    --ir-dir $W/test_IR_gray --out $W/rs_quadall_rules/submission.json
stop rules

# 7. 模組分類器分數
log "7 模組分類器分數（$CLS）"
[ -f $W/scores/rules.json ] || $PY tools/module_cls_ext.py score --weights "$CLS" --sub $W/rs_quadall_rules/submission.json \
    --ir-dir $W/test_IR_gray --data-root $DATA --out $W/scores/rules.json

# 8. 多影格補標籤（第一次要對位，CPU 約 15 分鐘；結果存在 $W/mv_cache）
log "8 mv_fill"
[ -f $W/mvfill/submission.json ] || $PY tools/mv_fill.py --sub $W/rs_quadall_rules/submission.json \
    --data-root $DATA --ir-gray $W/test_IR_gray --cache $W/mv_cache --dets $W/mix/detections.json \
    --cls-scores $W/scores/rules.json --cls-frames color --cls-thr 0.1 --cls-solo 0.1 \
    --cls-drop 0.05 --drop-frames color --cls-drop-nolink 0.1 --nolink-frames gray \
    --out $W/mvfill/submission.json

# 9. 刪可疑 crack
log "9 crack_filter"
[ -f $W/combD010/submission.json ] || $PY tools/crack_filter.py --sub $W/mvfill/submission.json --dets $W/mix/detections.json \
    --cache $W/mv_cache/register_EO_ir.pkl --out $W/combD010/submission.json
stop combD010

# 10. 偽彩色刪 95 個 hotspot → 灰階亮帶 → 框形換成 v2（crack 保留 v1）
log "10 刪框＋亮帶＋v2 框形"
if [ ! -f "$CLS_PRUNE" ]; then
  echo "注意：沒有 $CLS_PRUNE（A100 版分類器，git LFS），改用 $CLS；步驟 10、11 的結果會和當時不同（problem.md P17）"
  CLS_PRUNE=$CLS
fi
[ -f $W/scores/combD010.json ] || $PY tools/module_cls_ext.py score --weights "$CLS_PRUNE" --sub $W/combD010/submission.json \
    --ir-dir $W/test_IR_gray --data-root $DATA --out $W/scores/combD010.json
[ -f $W/combD010_prune/submission.json ] || $PY tools/hotspot_prune.py --sub $W/combD010/submission.json \
    --cls-scores $W/scores/combD010.json --cur-hotspot 0.55325 --n-drop 95 --dets $W/mix/detections.json \
    --data-root $DATA --ir-gray $W/test_IR_gray --cache $W/mv_cache --report $W/diag/hotspot_prune.csv \
    --out $W/combD010_prune/submission.json
[ -f $W/prune_band15/submission.json ] || $PY tools/band_hotspot.py apply --sub $W/combD010_prune/submission.json \
    --cz 1.5 --cov 0.85 --reason "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。" \
    --img-dir $W/test_IR_gray --data-root $DATA --cache $W/mv_cache --out $W/prune_band15/submission.json
[ -f $W/final_1202/submission.json ] || $PY tools/swap_geometry.py --labels $W/prune_band15/submission.json \
    --geom $W/rs_quadall_v2/submission.json --classes solar_panel,hotspot --out $W/final_1202/submission.json
stop final_1202

# 11. 12-03：分段刪框 → 同一片模組 label 統一 → 框形換成 v2
log "11 分段刪框＋模組 label 統一"
[ -f $W/prune_seg/submission.json ] || $PY tools/hotspot_edits.py seg --sub $W/prune_band15/submission.json \
    --report $W/diag/hotspot_prune.csv --out $W/prune_seg/submission.json
[ -f $W/diag/module_consistency.csv ] || $PY tools/module_consistency.py --sub $W/prune_seg/submission.json \
    --cls-scores $W/scores/combD010.json --cur-hotspot 0.58619 --data-root $DATA --ir-gray $W/test_IR_gray \
    --cache $W/mv_cache --out $W/diag/module_consistency.csv
[ -f $W/prune_seg_mc/submission.json ] || $PY tools/hotspot_edits.py consistency --sub $W/prune_seg/submission.json \
    --mc $W/diag/module_consistency.csv --out $W/prune_seg_mc/submission.json
[ -f $W/final_1203/submission.json ] || $PY tools/swap_geometry.py --labels $W/prune_seg_mc/submission.json \
    --geom $W/rs_quadall_v2/submission.json --classes solar_panel,hotspot --out $W/final_1203/submission.json
stop final_1203

# 12. 12-04 最後上傳的 submission_3.json 就是 final_1203（12-03、12-04 兩次上傳的 Public 都是 0.8864763），沒有額外步驟

log "格式檢查"
$PY $DATA/make_submission.py --check $W/final_1203/submission.json
echo "完成：$W/final_1203/submission.json"
