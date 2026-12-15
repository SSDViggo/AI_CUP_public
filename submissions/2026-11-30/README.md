# 11/30 上傳清單

## 到 11/29 為止（都已合併：規則 C、偽彩色刪 36、灰階刪 32、刪 crack 13；只差規則 D 門檻）

| 規則 D 門檻 | 偽彩色補幾片 | 總分 | TIoU_hotspot | 每多補 1 片的提升 |
|---|---|---|---|---|
| 0.4 | 101 | 0.8472019 | 0.43361 | — |
| 0.3 | 165 | 0.8560748 | 0.47121 | 0.00059 |
| **0.2** | **309** | **0.8657449** | **0.51242** | 0.00029 |

還在升，但每片的提升減半。粗估（假設 Public 約佔一半影像）：0.3→0.2 多補的框約六成命中，損益兩平約三成；
所以 0.15 應該還會升一點，0.1 可能開始持平或下降。

## 今天的結果

| 規則 D 門檻 | 偽彩色補幾片 | 總分 | TIoU_hotspot | 每多補 1 片的提升 |
|---|---|---|---|---|
| 0.15 | 471 | 0.8691308 | 0.52698 | 0.00009 |
| **0.1** | **701** | **0.8752297** | **0.55325** | 0.00011 |
| 0.05 | 1185 | 0.8716460 | 0.53994 | 降 |

**結論：規則 D 門檻定為 0.1，最終版 = `2_combD010/submission.json`（Public 0.8752297）。** 0.05 開始下降，0.1 兩側（0.15、0.05）都比較低。

0.1 還在升（排名 69/343）。第 3 次改傳 `3_combD005/submission.json`（門檻 0.05，補 1185 片，比 0.1 多 484 片）。
粗估多補的框約四成命中、損益兩平約三成，有機會再升；降了的話最佳就是 `2_combD010`（0.8752）。

## 原本的計畫

| 次 | 上傳這個檔案 | 規則 D 門檻 | 偽彩色補幾片 |
|---|---|---|---|
| 1 | `1_combD015/submission.json` | 0.15 | 471（比 0.2 多 162） |
| 2 | 第 1 次 hotspot > 0.51242 → `2_combD010/submission.json`（0.1，701 片）；否則 → `best_0.8657/submission.json` | | |
| 3 | 三份裡分數最高的那份（讓排行榜顯示最好的） | | |

`best_0.8657/submission.json` = 11/29 的 3_combD02（目前最佳）。

## 重現

```powershell
$B = "--sub outputs/rs_quadall_rules/submission.json --cls-scores outputs/module_cls_ext/scores_cnx_mix.json --cls-frames color --cls-thr 0.1 --cls-drop 0.05 --drop-frames color --cls-drop-nolink 0.1 --nolink-frames gray".Split(' ')
python tools/mv_fill.py @B --cls-solo 0.15 --out tmp.json
python tools/crack_filter.py --sub tmp.json --out submissions/2026-11-30/1_combD015/submission.json
```
