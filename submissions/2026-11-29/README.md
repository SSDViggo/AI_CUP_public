# 11/29 上傳清單（3 次）

## 11/28 的結果（都在 0.8321 上只改 hotspot；基準 hotspot 0.37017）

| 測試 | 總分 | TIoU_hotspot | 結論 |
|---|---|---|---|
| 1 規則 D：偽彩色補 67 片 | **0.8400600** | **0.40407**（+0.034） | 有效，命中率很高 |
| 2 偽彩色刪 36 個（多影格反對） | 0.8340873 | 0.37831（+0.008） | 有效，刪掉的都是錯框 |
| 3 灰階刪 32 個（沒有多影格佐證） | 0.8340991 | 0.37831（+0.008） | 有效，刪掉的都是錯框 |

2、3 的 hotspot 到小數第 5 位相同：兩邊刪掉的都只有錯框，而且落在 Public 的框數剛好一樣。三個改動互不衝突，可以合併。

## 結果

- 1_combD04：**0.8472019**（hotspot 0.43361、panel 0.92387，排名 95/335）
- 2_combD03：**0.8560748**（hotspot 0.47121、panel 0.92429，排名 85/335）
- 3_combD02：**0.8657449**（hotspot 0.51242、panel 0.92453，排名 78/335）← 目前最佳

## 第 3 次改成看第 2 次結果

| 第 2 次（`2_combD03`）hotspot | 第 3 次傳 |
|---|---|
| > 0.43361 | `3_combD02/submission.json`（規則 D 門檻 0.2，補 309 片） |
| ≤ 0.43361 | `1_combD04/submission.json` 再傳一次（讓排行榜顯示最好的） |

`3_comb`（門檻 0.5）不用傳了：0.4 已經比 0.5 好。

## 今天三份（都已合併 2、3 兩種刪框，只差規則 D 補多少）

| 次 | 上傳這個檔案 | 規則 D 補幾片 | 預期 |
|---|---|---|---|
| 1 | `1_combD04/submission.json` | 101（分類器多影格平均 ≥ 0.4） | 看規則 D 放寬是否還有效 |
| 2 | `2_combD03/submission.json` | 165（≥ 0.3） | 再放寬一次 |
| 3 | `3_comb/submission.json` | 67（≥ 0.5，昨天測過的設定） | 三個有效改動直接合併，預估約 0.844（hotspot 約 0.42） |

- 三份的刪框都一樣：偽彩色刪 36 個、灰階刪 32 個；crack 和 0.8321 完全相同。
- 第 3 份放最後，確認合併後的實際分數；如果 1 或 2 比較高，之後就以那份為基底。
- 0.85 需要 TIoU_hotspot 約 0.447。

記下三份的總分、F1_TEXT、TIoU_hotspot、TIoU_solar_panel。

## 手機下載

GitHub 網頁版切到 `mv-fill` 分支 → 點進檔案 → 右上角下載圖示（Download raw file）。上傳時檔名維持 `submission.json`。

## 重現

```powershell
$B = "--sub outputs/rs_quadall_rules/submission.json --cls-scores outputs/module_cls_ext/scores_cnx_mix.json --cls-frames color --cls-thr 0.1 --cls-drop 0.05 --drop-frames color --cls-drop-nolink 0.1 --nolink-frames gray".Split(' ')
python tools/mv_fill.py @B --cls-solo 0.4 --out tmp1.json   # 1（2 用 0.3、3 用 0.5）
python tools/crack_filter.py --sub tmp1.json --out submissions/2026-11-29/1_combD04/submission.json
```
