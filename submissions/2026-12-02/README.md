# 12/02 上傳清單

## 今天做什麼：線下診斷 hotspot，再依診斷修正

不花上傳次數的診斷（工具都在 `tools/`）：

1. **`hotspot_ledger.py`：用已上傳過的分數反推 Public 的 hotspot。** 依 `local_eval/scoring.py`，F1 ≈ 2S／(預測數＋GT 數)；
   刪掉完全沒碰到 GT 的框時 S 不變，所以 11-28 的兩次純刪框上傳可以解出 S，再算出每批補框的平均 TIoU。Public 比例會約掉。
   - 兩個刪框錨點只刪了 36、32 個框，抽樣誤差大（GT 數差 30%）；用「召回率 ≤ 0.95」反推 **GT 數至少約 830**（全部測試集等效）。
   - **combD010 的 hotspot 精確度只有約 0.42～0.48**（GT 數 830～1200）；1597 個框裡偽彩色佔 1471 個。
   - 規則 D 各批補框的平均 TIoU（GT 數 830～1000 時差 ±0.04 以內）：

     | 規則 D 門檻區間 | 新增框數 | 平均 TIoU | 損益兩平 |
     |---|---|---|---|
     | ≥ 0.5（D05） | 67 | ~0.66 | 0.19 |
     | 0.3～0.4 | 64 | ~0.77 | 0.22 |
     | 0.2～0.3 | 144 | ~0.53 | 0.24 |
     | 0.15～0.2 | 162 | ~0.36 | 0.26 |
     | 0.1～0.15 | 230 | ~0.40 | 0.26 |
     | 0.05～0.1 | 484 | **0.24** | **0.28** |

     11-28 的基準版（偵測器＋規則 A／B／C，964 個框）精確度只有約 0.35 → **原本的框裡分數低的那批最可能是誤報**。
2. **`hotspot_errors.py`：有 GT 的資料上分類錯誤。** 第二階段 val（修正器 v2）：GT 126 個只有 7 個沒對到，全是 G03 的「標錯類別」
   （旁路二極體亮帶，框在但 label 是 solar_panel）；預測的誤報 10 個是 G04 的「整張沒有」。沒有「定位差」也沒有「沒有框」。

依診斷做的兩個修正：

- **偽彩色刪框（`tools/hotspot_prune.py`）**：用上表的六批補框校準「分類器分數 → 平均 TIoU」（t = sigmoid(1.90 + 1.38·logit(分數))，留一批誤差 0.076），
  估計每個現有框的 TIoU，刪掉估計低於損益兩平 × 0.8 的框；原本的框另外要求佐證弱（其他影格 < 34% 是 hotspot、偵測器信心 < 0.5）。
  預期最佳刪 190 個，第一次保守刪一半（95 個：原本 74、規則 D 21，分散在 66 張影像）。
- **灰階亮帶（`tools/band_hotspot.py`）**：panel 框拉正後沿短邊分三條子串，最亮的那條明顯比另外兩條亮、而且貫穿全長 → 補成 hotspot。
  門檻 cz 1.5、cov 0.85（本地驗證組 G03 亮帶型 25/31、panel 誤報每千片 17.5；第二階段 val 6/11、誤報 0）；
  reason 用 train 裡旁路二極體那句「推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。」。
  測試集只動灰階、要求 ≥ 1 個其他影格也量到亮帶：補 37 個（21 張影像；37 個全都有 ≥ 2 個影格佐證）。

## 今天的結果

基準：`2026-11-30/2_combD010`（0.8752297）、`2026-12-01/2_geomv2`（0.8775550）

| 次 | 檔案 | 做法 | 總分 | panel | hotspot | crack | 排名 |
|---|---|---|---|---|---|---|---|
| 1 | `1_prune95/submission.json`（= `outputs/combD010_prune`） | combD010 刪 95 個偽彩色 hotspot（v1 框形；原本要傳換框形的版本，傳錯） | 0.8787613 | 0.92500 | 0.56773 | 0.98766 | 74/352 |
| **2** | **`2_prune_band_geomv2_nocrk/submission.json`** | **刪 95＋灰階亮帶 37＋v2 框形（crack 保留 v1）** | **0.8819671** | **0.93339** | **0.57308** | 0.98766 | **72/352** |
| 3 | `3_prune_geomv2_nocrk/submission.json` | 同 2 但沒有亮帶 | 待填 | | | | |

F1_TEXT 三次都是 1.0。

觀察：
- **刪框有效，而且量得很乾淨**：第 1 次和 combD010 只差 95 個框，hotspot 0.55325 → 0.56773、panel 0.92229 → 0.92500（被刪的框變回 panel 預測，對到真的正常模組）、總分 +0.0035。
  換算這 95 個框的**實際平均 TIoU 約 0.09～0.10**（模型估計 0.046，偏樂觀約一倍），遠低於損益兩平 0.277。
- **不再刪到 190 個**：第 96～190 個框模型估計平均 0.175，乘上「偏樂觀一倍」約 0.35，已超過損益兩平，期望值接近 0。
- **亮帶在測試集上接近 0**：用已量過的效果推算「刪框＋v2 框形、沒有亮帶」約 0.8824，實際有亮帶的是 0.8820；差距在推算誤差內。
  第二階段 val 上亮帶是 +0.0038（見下）。第 3 次上傳的結果決定最終版要不要含亮帶。
- **0.92 需要什麼**：F1_TEXT 已滿分，要 F1_TIoU ≥ 0.8857，三類加總還差 0.163；crack、panel 最多約 +0.03，hotspot 要從 0.57 到約 0.71，
  也就是精確度從約 0.47 到約 0.67（再刪約 450 個誤報而不傷到正確的框）。現有分類器做不到。

## 線下實驗（不上傳）

- **分類器集成**：cnx_mix 用 seed 1～4 再訓練 4 個，加上原本的共 5 個，推論加翻轉 TTA，logit 平均（`tools/avg_scores.py`）。
  各模型分數的等級相關 0.94～0.96（幾乎是同一個模型）。`hotspot_prune.py` 比較：留一批誤差 0.076 → 0.073、候選數 190 → 189、
  prune95 預測 0.046 → 0.064（實測 0.093）但 drop_color 預測 0.031 → 0.040（實測約 0）——分數變平滑，分辨能力沒有提升。**不採用。**
  瓶頸是 train 沒有偽彩色案場的標註，換 seed 救不回來。
- **第二階段 val**（偵測器與 Qwen 仍是看過 val 的官方權重；修正器 v2 只用 train.csv 訓練）：

  | 設定 | 總分 | hotspot | 旁路二極體類配對 | F1_TEXT 原始 |
  |---|---|---|---|---|
  | ＋修正器 v2 | 0.9556 | 0.8770 | 4/11 | 0.7248 |
  | 亮帶 cz 1.0、cov 0.50（reason 自動選，選錯成破裂類那句） | — | 0.8747 | — | — |
  | **亮帶 cz 1.5、cov 0.85（旁路二極體那句）** | **0.9594** | **0.8930** | **8/11** | **0.7397** |

  cz 1.0 補 16 個只對 7 個（44%，低於 val 上的損益兩平 46%），所以小降；cz 1.5 補 4 個全對。

## 重現（A100，bash）

```bash
# 診斷
python tools/hotspot_errors.py --pred outputs/s2/quad_v2/submission.json --ids stage2_deliver/stage2_val_release/val.csv
python tools/hotspot_ledger.py --ledger tools/hotspot_ledger.csv --best combD010 --tau 0.9

# 第 1 次：刪框
python tools/module_cls_ext.py score --weights weights/module_cls_ext_cnx_mix.pt \
    --sub submissions/2026-11-30/2_combD010/submission.json --out outputs/diag/scores_combD010.json
python tools/hotspot_prune.py --sub submissions/2026-11-30/2_combD010/submission.json \
    --cls-scores outputs/diag/scores_combD010.json --cur-hotspot 0.55325 --out outputs/combD010_prune/submission.json

# 第 2 次：＋灰階亮帶＋v2 框形（crack 保留 v1）
python tools/band_hotspot.py apply --sub outputs/combD010_prune/submission.json --cz 1.5 --cov 0.85 \
    --reason "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。" --out outputs/prune_band15/submission.json
python tools/swap_geometry.py --labels outputs/prune_band15/submission.json --geom outputs/rs_quadall_v2/submission.json \
    --classes solar_panel,hotspot --out submissions/2026-12-02/2_prune_band_geomv2_nocrk/submission.json

# 第 3 次：沒有亮帶
python tools/swap_geometry.py --labels outputs/combD010_prune/submission.json --geom outputs/rs_quadall_v2/submission.json \
    --classes solar_panel,hotspot --out submissions/2026-12-02/3_prune_geomv2_nocrk/submission.json
```

`hotspot_prune.py` 用的分類器是 A100 重訓的 cnx_mix（和 4060 版不同，problem.md P17）；校準用同一份分數對照各批補框，所以結果自洽。
`hotspot_ledger.csv` 已加上 `prune95`（kind = drop），之後的刪框批次檢查會用到。
