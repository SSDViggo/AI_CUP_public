# 12/01 上傳清單

## 今天測什麼：四邊形修正器v2

修正器v2（`tools/quad_refine.py`）：ConvNeXt-tiny、裁切128、外擴0.2、翻轉＋亮度增強、多邊形soft IoU loss。v1是ResNet18、裁切96、外擴0.15。

上傳前的本地驗證（只用train訓練）：

| 驗證方式 | v1 | v2 | 差距 |
|---|---|---|---|
| 驗證組G01/G03/G07，模擬偵測誤差（`quad_refine.py eval`，三類平均IoU） | 0.9673 | 0.9737 | +0.0064 |
| 第二階段val，真實偵測框（`score_val.py`總分，base加修正器） | 0.9529 | 0.9556 | +0.0027 |

第二階段val上三類都進步約+0.004，F1_TEXT完全不變。只換增強與loss、backbone維持ResNet18的v2a反而變差（三類平均0.9482），不採用。

## 今天的結果

基準：`2026-11-30/2_combD010`（0.8752297；panel 0.92229、hotspot 0.55325、crack 0.98766）

| 次 | 檔案 | 做法 | 總分 | panel | hotspot | crack | 排名 |
|---|---|---|---|---|---|---|---|
| 1 | `1_qv2/submission.json` | A100從baseline整條重建，修正器換v2 | 0.8743091 | 0.93219 | 0.54504 | 0.98408 | 73/348 |
| **2** | **`2_geomv2/submission.json`** | **combD010的label、reason不動，只把框形換成v2** | **0.8775550** | **0.93272** | **0.55842** | **0.98408** | **72/348** |
| 3 | `3_geomv2_nocrk/submission.json` | 同2，但crack保留v1框形 | 待填（預期約0.8784） | | | | |

F1_TEXT三次都是1.0。

觀察：
- **第1次輸給combD010（−0.0009）**：panel +0.0099是v2的效果；hotspot −0.0082來自A100重訓的cnx_mix分類器，規則D門檻0.1剛好落在機率最密集的地方，分類器稍有不同，補的片數就差很多。重建流程混進了修正器以外的變因。
- **第2次只差框形，+0.0023**：mv_fill、crack_filter只改label和reason、不動框形，所以用`tools/swap_geometry.py`把combD010的每個框換成v2的四邊形（同影像IoU最高的一對一配對，IoU ≥ 0.5）。64137個框只有110個solar_panel配不到；換框前後平均IoU 0.97～0.99。
- **crack的v2框形在測試集上比較差**：第2次的crack判斷跟combD010完全相同，crack仍然下降0.0036，跟第1次的降幅一模一樣。第二階段val上crack是進步的；推測測試集的crack多在新案場，而且只有53個框，少數框不準就影響分數。所以第3次crack改回v1框形。

**結論：最終版改成`2_geomv2`（0.8775550）；第3次分數更高就改成`3_geomv2_nocrk`。**
今天最後一次上傳若低於0.8775550，明天第一次上傳要換回目前最佳的那份（最終排名看截止前最後一次提交）。

## 重現（A100，bash）

```bash
# 1. 修正器v2（全部編號）
python tools/quad_refine.py train --backbone convnext_tiny --size 128 --pad 0.2 --aug --iou-w 1 --epochs 12 --lr 5e-4 \
    --ids all --out weights/quad_refine_all_v2.pt

# 2. mv_fill之前的submission（baseline → IR TTA混合 → 搬reason），再套v2修正器
export USE_TF=0
python pipeline.py all --reason-model weights/qwen_reason
python visualize_exprient/tta_wbf.py --all --no-compare --test-root data/test --ir-dir outputs/test_IR_gray --out outputs/tta_wbf
for w in outputs/mix outputs/mix_h025; do
  mkdir -p $w/detect
  cp -r outputs/detect/test_EO outputs/tta_wbf/detect/test_IR $w/detect/
  cp outputs/detect/_detect.json $w/detect/
done
python pipeline.py dets --test-root data/test --work outputs/mix --conf solar_panel=0.55,hotspot=0.15,crack=0.275
python pipeline.py dets sft-data submit --test-root data/test --work outputs/mix_h025 --reason-model weights/qwen_reason \
    --conf solar_panel=0.55,hotspot=0.25,crack=0.275
python tools/transplant_reason.py --boxes outputs/mix_h025/submission.json --reasons outputs/submission.json \
    --out outputs/mix_h025_rs/submission.json
python tools/quad_refine.py apply --weights weights/quad_refine_all_v2.pt --sub outputs/mix_h025_rs/submission.json \
    --out outputs/rs_quadall_v2/submission.json

# 3a. 第2次：只換框形
python tools/swap_geometry.py --labels submissions/2026-11-30/2_combD010/submission.json \
    --geom outputs/rs_quadall_v2/submission.json --out submissions/2026-12-01/2_geomv2/submission.json
# 3b. 第3次：crack保留v1框形
python tools/swap_geometry.py --labels submissions/2026-11-30/2_combD010/submission.json \
    --geom outputs/rs_quadall_v2/submission.json --classes solar_panel,hotspot \
    --out submissions/2026-12-01/3_geomv2_nocrk/submission.json

# 第1次（整條重建，不採用）：rs_quadall_v2 → cause_rules → cnx_mix重訓＋score → mv_fill（combD010參數，--cls-solo 0.1）→ crack_filter
python tools/cause_rules.py apply --sub outputs/rs_quadall_v2/submission.json --out outputs/rs_quadall_v2_rules/submission.json
python tools/module_cls_ext.py train --tag cnx_mix
python tools/module_cls_ext.py score --weights weights/module_cls_ext_cnx_mix.pt \
    --sub outputs/rs_quadall_v2_rules/submission.json --out outputs/module_cls_ext/scores_cnx_mix_v2.json
python tools/mv_fill.py --sub outputs/rs_quadall_v2_rules/submission.json --cls-scores outputs/module_cls_ext/scores_cnx_mix_v2.json \
    --cls-frames color --cls-thr 0.1 --cls-drop 0.05 --drop-frames color --cls-drop-nolink 0.1 --nolink-frames gray \
    --cls-solo 0.1 --out tmp.json
python tools/crack_filter.py --sub tmp.json --out submissions/2026-12-01/1_qv2/submission.json
```

`2_geomv2`與`3_geomv2_nocrk`只依賴combD010的提交檔與`rs_quadall_v2`的框形，不需要重訓cnx_mix，也不受A100與4060的分類器差異影響。
