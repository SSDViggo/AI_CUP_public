# 11/28 上傳清單（3 次，三個獨立測試）

目前最佳：`best_0.8321` = **0.8320898**（crack 0.98766、**hotspot 0.37017**、panel 0.92254、F1_TEXT 1.0）。

三份都是在 0.8321 那份上**只改 hotspot**，crack 完全相同。每份只測一件事，**看 TIoU_hotspot 和 0.37017 比**，並確認 F1_TEXT 仍是 1.0、crack 仍是 0.98766。

| 次 | 上傳這個檔案 | 測什麼 | 改了什麼 |
|---|---|---|---|
| 1 | `1_D05_crk/submission.json` | 偽彩色：補「偵測器所有影格都漏掉」的模組 | 補 67 片：沒有任何影格是 hotspot、但分類器多影格平均 ≥ 0.5（規則 D） |
| 2 | `2_drop_crk/submission.json` | 偽彩色：刪多影格反對的 hotspot | 刪 36 個：≥ 2 個其他影格對得到、都不是 hotspot，分類器 < 0.05 |
| 3 | `3_graydrop_crk/submission.json` | **灰階**：刪沒有佐證的 hotspot | 刪 32 個：沒有任何其他影格對得到（無法多影格確認），分類器 < 0.1 |

- 刪框都不動「旁路二極體」那句 reason 的框（全部只有 29 個，刪光會讓該成因類別失去配對、F1_TEXT 歸零）。
- 第 3 份測的是灰階案場：之前在灰階影像搬 hotspot 位置，前後都沒碰到 GT，推測灰階影像的 hotspot 很多是錯框。
- 今天的最後一次是測試檔，排行榜會顯示它的分數；如果比 0.8321 低，下一次上傳時再換成更好的版本（最終名次只看 12/04 截止前最後一次）。
- `best_0.8321/submission.json` 是目前最佳，留著備用。

把三次的分數（總分、F1_TEXT、TIoU_hotspot、TIoU_solar_panel）記下來，回到電腦後依結果合併有效的改動。

## 手機下載檔案

GitHub 網頁版：切到 `mv-fill` 分支 → 點進檔案 → 右上角下載圖示（Download raw file）。檔案約 6.7 MB，上傳時檔名維持 `submission.json` 即可。

## 怎麼產生的（電腦上重現）

```powershell
$B = "--sub outputs/rs_quadall_rules/submission.json --cls-scores outputs/module_cls_ext/scores_cnx_mix.json --cls-frames color --cls-thr 0.1".Split(' ')
python tools/mv_fill.py @B --cls-solo 0.5 --out tmp1.json                              # 1
python tools/mv_fill.py @B --cls-drop 0.05 --out tmp2.json                             # 2
python tools/mv_fill.py @B --cls-drop-nolink 0.1 --drop-frames gray --out tmp3.json    # 3
python tools/mv_fill.py @B --out tmp_best.json                                         # best_0.8321
# 每一份再刪可疑 crack（實體模組的偵測器信心平均 < 0.6）：
python tools/crack_filter.py --sub tmp1.json --out submissions/2026-11-28/1_D05_crk/submission.json
```

分數紀錄（11/26～11/27）：cnxC020 0.7926 → cnxC010 0.7944 → 複製框檢查（crack P 0.712／R 0.985、hotspot P 0.368／R 0.373）→ 刪 crack 0.8321 → 零樣本模型 0.8233（hotspot 0.3336，不採用）。
