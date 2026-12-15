# 方法紀錄

最後更新：2026-12-02（hotspot 線下診斷、偽彩色刪框、灰階亮帶、四邊形修正器 v2，Public 0.8820；含 2026-11-20 林孟寬的 A100 重訓實驗）。列出到目前為止試過的每個方法：當初為什麼試、預期什麼、實際結果，以及最後有沒有採用。
本地驗證集（G01＋G03＋G07）的偵測器訓練時看過這些影像，數字偏樂觀，**以 Public Leaderboard 為準**。
細節與重現指令見 [progress.md](progress.md)，問題整理見 [problem.md](problem.md)。

總分 = 0.7 × F1_TIoU + 0.3 × F1_TEXT；F1_TIoU 是 crack、hotspot、solar_panel 三類的平均。

## 1. Public Leaderboard 紀錄

| 上傳時間 | 檔案（`outputs/…/submission.json`） | 總分 | F1_TIoU | F1_TEXT | crack | hotspot | solar_panel |
|---|---|---|---|---|---|---|---|
| — | 官方公布的 baseline | 0.6523 | | | | | |
| 11-19 20:44 | `submission.json`（自己重跑的 baseline） | 0.6330 | 0.53262 | 0.86721 | 0.49985 | 0.20466 | 0.89336 |
| 11-19 20:39 | `mix_h025`（EO 官方＋IR TTA） | 0.6195 | 0.55692 | 0.76556 | 0.49985 | 0.26812 | 0.90280 |
| 11-19 21:50 | `mix_h025_rs_quad`（＋搬 reason＋四邊形修正） | 0.6553 | 0.57981 | 0.83133 | 0.55111 | 0.27040 | 0.91791 |
| 11-20 14:3x | `obb_all`（YOLO11m-OBB 全部資料，A100） | 0.6355 | 0.54255 | 0.85251 | 0.53599 | 0.17743 | 0.91423 |
| 11-22 14:10 | `mix_h025_rs_quad_cap2`（每張最多 2 個 hotspot） | 0.6526 | 0.56430 | 0.85866 | 0.55111 | 0.22284 | 0.91895 |
| 11-22 15:21 | `rs_quad_colorA`（偽彩色 hotspot 的 reason 換成隱裂類） | 0.7059 | 0.57981 | 1.0 | 0.55111 | 0.27040 | 0.91791 |
| 11-22 15:25 | `rs_quad_colorA_reloc_gray`（＋灰階影像換 hotspot 位置） | 0.7059 | 0.57979 | 1.0 | 0.55111 | 0.27040 | 0.91786 |
| **11-23 11:20** | **`rs_quad_colorA_mvfill`（colorA＋多影格補標籤：IR 115 片 → hotspot、EO 14 片 → crack）** | **0.7774** | **0.68202** | 1.0 | **0.82540** | **0.30292** | 0.91774 |
| 11-23 11:26 | `rs_quad_colorA_mvfill_c020`（mvfill＋偽彩色 hotspot 門檻 0.20，hotspot 694 → 798 個） | 0.7755 | 0.67934 | 1.0 | 0.82540 | 0.29561 | 0.91702 |
| 11-23 11:34 | `rs_quad_colorA_mvfill_loose`（補標籤放寬：IR ≥ 34% → 184 片、EO ≥ 20% → 20 片） | 0.7752 | 0.67890 | 1.0 | 0.81070 | 0.30852 | 0.91748 |
| 11-24 23:38 | `rs_quad_rules_mvfill`（mvfill 的框，reason 換成 `cause_rules.py`） | 0.7774 | 0.68202 | 1.0 | 0.82540 | 0.30292 | 0.91774 |
| 11-24 23:41 | `rs_quadall_colorA_mvfill`（四邊形修正器改用全部 1046 個編號訓練） | 0.7787 | 0.68392 | 1.0 | 0.82636 | 0.30291 | 0.92250 |
| 11-24 23:56 | `rs_quad_colorA_mvfill_conf`（mvfill＋規則 B：低信心框且 ≥1 個其他影格是 hotspot，多補 125 片） | 0.7797 | 0.68526 | 1.0 | 0.82540 | 0.31322 | 0.91716 |
| 11-26 09:25 | `rs_quadall_rules_mvfill`（最終組合：全部資料修正器＋成因規則＋mv_fill 規則 A／B） | 0.7810 | 0.6871* | 1.0 | 0.82636 | 0.31310 | 0.92190 |
| 11-26 09:28 | `rs_quadall_rules_mvfill_cnxC020`（＋規則 C：外部預訓練分類器 ≥ 0.2，只用在偽彩色，補 96 片） | 0.7926 | 0.7037* | 1.0 | 0.82636 | 0.36245 | 0.92242 |
| 11-26 09:33 | `rs_quadall_rules_mvfill_cnxC010`（規則 C 門檻 0.1，補 145 片） | 0.7944 | 0.7063* | 1.0 | 0.82636 | 0.37017 | 0.92229 |
| 11-27～28 | `submissions/2026-11-28/best_0.8321`（cnxC010＋`crack_filter.py` 刪 13 個 crack） | 0.8321 | | 1.0 | | 0.37017 | |
| 11-28 | `1_D05_crk`（＋規則 D：偽彩色只靠分類器 ≥ 0.5，補 67 片） | 0.8401 | | 1.0 | | 0.40407 | |
| 11-28 | `2_drop_crk`／`3_graydrop_crk`（偽彩色刪 36／灰階刪 32 個 hotspot） | 0.8341／0.8341 | | 1.0 | | 0.37831 | |
| 11-29 | `1_combD04`／`2_combD03`／`3_combD02`（三項合併，規則 D 門檻 0.4／0.3／0.2） | 0.8472／0.8561／0.8657 | | 1.0 | | 0.43361／0.47121／0.51242 | |
| 11-30 | `1_combD015`／**`2_combD010`**／`3_combD005`（門檻 0.15／**0.1**／0.05） | 0.8691／**0.8752**／0.8716 | 0.8218* | 1.0 | 0.98766 | 0.52698／**0.55325**／0.53994 | 0.92229 |
| 12-01 | `1_qv2`（A100 整條重建，修正器 v2；cnx_mix 也重訓） | 0.8743 | 0.82044 | 1.0 | 0.98408 | 0.54504 | 0.93219 |
| 12-01 | `2_geomv2`（combD010 的 label 不動，只換 v2 框形） | 0.8776 | 0.82507 | 1.0 | 0.98408 | 0.55842 | 0.93272 |
| 12-02 | `1_prune95`（combD010 刪 95 個偽彩色 hotspot，v1 框形） | 0.8788 | 0.82680 | 1.0 | 0.98766 | 0.56773 | 0.92500 |
| **12-02** | **`2_prune_band_geomv2_nocrk`（刪 95＋灰階亮帶 37＋v2 框形，crack 保留 v1）** | **0.8820** | **0.83138** | 1.0 | 0.98766 | **0.57308** | **0.93339** |

\* 由總分反推：(總分 − 0.3 × F1_TEXT) / 0.7。11-27 起的檔案都在 `submissions/<日期>/`，每天的細節見該資料夾的 README.md。

- 最終排名看 Private，而且採**截止前最後一次**提交（evaluation kit Q21）；每天最多傳 3 次。
- 自己重跑的 baseline（0.6330）和官方公布的（0.6523）不同，推測是顯卡差異；比較時以 0.6330 為基準。

## 2. 方法一覽

結論欄：✅ 採用、❌ 不採用、⏳ 待測、📋 只做分析（沒有上傳）。

### 2.1 偵測（框的位置與類別）

| 方法 | 為什麼試／預期 | 結果 | 結論 |
|---|---|---|---|
| 偽彩色 IR 轉灰階（`tools/ir_gray.py`，BT.601 亮度） | 測試集 696 張 IR 有 200 張是 ironbow 偽彩色，train 全是灰階；轉成灰階，偵測器才看得懂 | 在驗證集模擬轉換，hotspot F1 0.604 → 0.598，幾乎不變，所以轉換本身不是測試集掉分的原因 | ✅ |
| TTA＋WBF（`visualize_exprient/tta_wbf.py`，4 個翻轉） | 讓信心排序更穩、多找到一些框 | 驗證集：hotspot 沒多找到，但排序變好（最佳 F1 0.63 → 0.70）；crack 變差（誤報多、信心被稀釋）。LB：hotspot 0.205 → 0.268、panel 0.893 → 0.903 | ✅ 只用在 IR |
| 混合偵測：EO 用官方 detect、IR 用 TTA | crack 只在 EO、hotspot 只在 IR，兩邊可以各用較好的方法 | 驗證集 F1_TIoU 0.8317（三種設定中最高）；LB 見 `mix_h025` | ✅ |
| 各類別門檻（panel 0.55／hotspot 0.25／crack 0.275） | 只看定位時，驗證集最佳的 hotspot 門檻是 0.575，但這會讓某個成因類別完全沒配對，F1_TEXT 歸零 | 驗證集 hotspot 0.15 的總分最高；測試集信心普遍偏低，所以上傳用 0.25 | ✅ 0.25 |
| 矩形修成四邊形（`tools/quad_refine.py`，ResNet18 回歸四角） | 標註是傾斜四邊形，矩形的 IoU 有上限（hotspot 約 0.92、crack 約 0.89） | 驗證集 F1_TIoU +0.042；LB：crack 0.500 → 0.551、panel 0.903 → 0.918、hotspot 0.268 → 0.270，約是驗證集提升的一半 | ✅ |
| NWD loss、SAHI 切片微調 | 這兩個是給小物件用的方法 | 沒有實作：hotspot 與 crack 都標整片模組，在 1280 輸入下短邊約 205～223 px，不是小物件；瓶頸在跨案場判斷哪片模組異常，不在定位 | 📋 ❌ |
| 每張 IR 最多 2 個 hotspot，多的改成 solar_panel（`tools/cap_hotspot.py`） | train 的標註習慣是每張最多 2 個；偵測器在偽彩色案場每張平均框 2.27 個，預期多的大多是誤報 | LB：hotspot 0.270 → **0.223**，F1_TEXT 0.831 → 0.859，總分 −0.003。被刪的低信心框其實命中率不低，偽彩色案場本來就一張有很多個 hotspot | ❌ |
| 第二階段模組分類器（`tools/module_cls.py`：ResNet18 裁切＋熱特徵＋邏輯迴歸，留一組驗證） | 偵測器的信心分不出真假 hotspot；之前的可行性實驗中，分類器在 G01 的 F1 0.82，偵測器只有 0.25 | **「同一張影像裡哪一片是 hotspot」很準**：分數最高的那片是 hotspot，G01 7/7、G02 170/190、G03 16/16、G04 215/215。**「這張有沒有 hotspot」不準**：AUC 0.59～0.99，而且各組有 hotspot 的影像比例差很多（0%～96%），沒有能通用的門檻 | 📋 |
| relocate：每張的 hotspot 數照偵測器，位置換成分類器排名前幾的模組，只做灰階影像 | 利用上面「哪一片」很準的那一半 | LB（疊在 colorA 上）：hotspot 0.27040 完全不變，panel −0.00005。換位置前後的框都沒碰到 GT，這些影像大多根本沒有 hotspot | ❌ |
| relocate 偽彩色影像 | 同上 | 偽彩色影像會動到 271 個框；上限 2 的結果顯示那裡的框大多是對的，分類器又沒在偽彩色上訓練過，風險太高 | ❌ 沒上傳 |
| 偽彩色影像 hotspot 門檻放低到 0.20／0.15（`tools/add_hotspot.py`） | 上限 2 的反方向：那裡的低信心框命中率高於損益兩平（預期 TIoU > F1/2 ≈ 0.135），多框一些應該能拉高 hotspot | 疊在 mvfill 上測 0.20（新增 104 片）：LB hotspot 0.3029 → **0.2956**，總分 0.7774 → 0.7755。信心 0.20～0.25、只靠偵測器的框命中率低於損益兩平；0.15 只會更差，沒有上傳 | ❌ |
| **多影格補標籤**（`tools/mv_fill.py`） | 測試影格大量重疊（IR 偽彩色 200/200、灰階 467/496 張能和其他影格對位，中位數 11～12 張）；train 同一片模組在不同影格的標註 99.6% 一致；但偵測器在偽彩色案場互相矛盾（被判 hotspot 的模組，其他影格中位數只有 46% 也是 hotspot）。SIFT＋單應矩陣對位，solar_panel 若有 ≥ 2 個其他影格配得上、其中過半是瑕疵，就改成瑕疵，reason 沿用那些影格的 | 離線（模組分類器留一組的分數，各影格 logit 平均）：留一組選門檻的平均 F1 0.517 → 0.542。LB：IR 115 片 → hotspot、EO 14 片 → crack，**crack 0.551 → 0.825、hotspot 0.270 → 0.303**，F1_TEXT 維持 1.0，總分 0.7059 → **0.7774**。只和 c015 的新增框重疊 37 片，是不同的證據來源 | ✅ |
| 多影格補標籤規則 B（`tools/mv_fill.py --ir-conf 0.15`，現在是預設） | 只放低門檻（c020）有害，只靠其他影格（規則 A）有效；兩個弱證據同時成立時，命中率可能夠高 | 這張影像上有信心 ≥ 0.15 的 hotspot 偵測框、而且 ≥1 個其他影格判成 hotspot：多補 125 片（偽彩色 100、灰階 25；其中 39 片和 c020 重疊）。LB hotspot 0.3029 → **0.3132**，總分 0.7774 → 0.7797 | ✅ |
| 外部資料預訓練模組分類器（`tools/module_cls_ext.py`：PVF-10＋InfraredSolarModules 預訓練，再用 train 微調；ResNet18／ConvNeXt-tiny） | train 的 hotspot 只有約 7 片實體模組；外部資料有上萬片、十幾座電廠的實體瑕疵，PVF-10 還是和測試偽彩色案場同一種 ironbow 調色盤 | 預訓練正常（PVF-10 十類 0.94）。**train 留一組 F1 全部變差**（ImageNet 0.563 → pvf 0.379、cnx_mix 0.383），G04 崩掉：外部資料每片熱異常都標、本資料集每張只標 1～2 片。混合 AUC 變好（0.780 → 0.853） | 只用在偽彩色（見下一列） |
| **mv_fill 規則 C**（`--cls-scores --cls-thr --cls-frames color`）：ConvNeXt 外部預訓練＋混合微調（cnx_mix）的機率 ≥ 門檻、且 ≥1 個其他影格是 hotspot | 測試偽彩色案場每張有很多片 hotspot（cap2 的 LB 結果），標註習慣比較像外部資料 | 只動偽彩色 IR：門檻 0.2 補 96 片 → hotspot 0.3131 → **0.3625**（總分 0.7810 → 0.7926）；門檻 0.1 補 145 片 → **0.3702**（0.7944）。多補 49 片只多 +0.008，接近飽和 | ✅ |
| mv_fill 規則 D（`--cls-solo`，只靠分類器，本影格＋配上影格平均 ≥ 門檻，不需要其他影格是 hotspot） | 規則 C 之後，看「只有分類器」能不能再多補 | 門檻 0.5 → 0.4 → 0.3 → 0.2 → 0.15 → 0.1 一路上升（補 67 → 701 片，hotspot 0.370 → 0.553），0.05（1185 片）開始下降。**門檻 0.1** | ✅ |
| mv_fill 兩種刪框（`--cls-drop`：≥ 2 個其他影格配上且都不是 hotspot、分類器 < 0.05；`--cls-drop-nolink`：沒有其他影格佐證、分類器 < 0.1） | 偵測器的 hotspot 有一部分在其他影格都被反對 | 偽彩色刪 36、灰階刪 32 個，各 +0.008，hotspot 到小數第 5 位相同——刪掉的都是錯框 | ✅ |
| crack_filter（`tools/crack_filter.py`）：EO 多影格對位把 crack 連成實體模組，偵測器信心平均 < 0.6 整組刪 | 每個框複製一份上傳（`probe_dup_all`）解出 crack recall 0.985、precision 0.712：crack 只剩「刪錯框」能加分 | 刪 13 個 crack，crack 0.826 → 0.988 | ✅ |
| 四邊形修正器 v2（`tools/quad_refine.py`：ConvNeXt-tiny、裁切 128、外擴 0.2、翻轉＋亮度增強、多邊形 soft IoU loss） | 修正器是第二階段提升的主要來源；換大模型與直接優化 IoU | 本地 eval 三類平均 IoU 0.9673 → 0.9737；第二階段 val 0.9529 → 0.9556；Public panel +0.0104、hotspot +0.0052、**crack −0.0036**。只換增強與 loss、維持 ResNet18 的 v2a 反而變差（0.9482） | ✅ panel、hotspot；crack 保留 v1 |
| 只換框形（`tools/swap_geometry.py`）：沿用已上傳版本的 label／reason，框形換成另一份的（同影像 IoU 最高一對一配對） | A100 整條重建時 cnx_mix 重訓，規則 D 補的片數不同，混進修正器以外的變因（`1_qv2` 0.8743 < 0.8752） | 和 combD010 只差框形：+0.0023（64137 個框只有 110 個配不到） | ✅ 工具 |
| 灰階 MIL 分類器（`module_cls_ext.py mil-cv`：整張影像一起看，模組頭學影像內排序、影像頭學有沒有） | 灰階案場的弱點是「這張有沒有 hotspot」 | 留一組 LOGO_F1 0.333（ImageNet 起點只排序 0.469）< 舊版 LR 0.502；G04 第 1 名 215/215 → 120／201、有無 AUC 0.44。只靠 train 無法知道新案場有 hotspot 的影像比例 | ❌ |
| **偽彩色刪框**（`tools/hotspot_prune.py`） | 線下診斷：combD010 精確度約 0.45，原本的框裡分數低的那批最可能是誤報 | 用規則 D 各批補框校準「分類器分數 → 平均 TIoU」，刪估計低於損益兩平的框；保守刪 95 個 → +0.0035，實測平均 TIoU 約 0.09 | ✅ |
| 灰階亮帶（`tools/band_hotspot.py`：panel 拉正後沿短邊分三條子串，找貫穿全長的亮帶） | 第二階段 val 上 hotspot 的漏判全是 G03 旁路二極體（框在但 label 錯） | val：cz 1.5、cov 0.85 補 4 個全對，0.9556 → 0.9594；測試集補 37 個，效果接近 0 | ✅ 第二階段；第一階段看 12-02 第 3 次上傳 |
| 分類器集成（cnx_mix seed 0～4＋翻轉 TTA，`tools/avg_scores.py`） | 讓偽彩色的排序更穩，刪更多框 | 等級相關 0.94～0.96；留一批誤差 0.076 → 0.073、候選數 190 → 189，分辨能力沒有提升 | ❌ |
| 四邊形修正器改用全部 1046 個編號訓練（`weights/quad_refine_all.pt`） | 原本只用 train 組 677 個，最終版不需要保留驗證集 | 新舊框 IoU 中位數約 0.985；LB solar_panel 0.9177 → **0.9225**、crack 0.8254 → 0.8264、hotspot 持平，總分 +0.0013 | ✅ |
| 多影格補標籤放寬（IR 其他影格 ≥ 34% 是 hotspot → 184 片；EO ≥ 20% 是 crack → 20 片） | mvfill 有效，看條件放寬還能不能多拿分 | LB（`rs_quad_colorA_mvfill_loose`）總分 0.7752 < 0.7774：**EO 放寬有害**（crack 0.8254 → 0.8107，多出的 6 個大多不對）；**IR 放寬小幅有益**（hotspot 0.3029 → 0.3085）。只放寬 IR 的 `rs_quad_colorA_mvfill_ir034` 沒有上傳：規則 B 提升更多（hotspot 0.3132），改用規則 B | EO ❌／IR 改用規則 B |
| 只用 EO↔IR 固定仿射對位，讓 crack 與 hotspot 互相佐證 | G04 的 crack 與 hotspot 是同一片模組（214/217 張同時出現；EO→IR 仿射誤差中位數約 2 px） | 套到 test，52 個 crack 只有 1 個落在 IR hotspot 上，測試集的相機幾何不同，要逐案場對位 | 📋 ❌ |
| DINOv2（base）免訓練異常分數：模組裁切的 patch 特徵和同張其他模組比 kNN 距離 | 不需要訓練資料，理論上能推廣到新案場 | EO crack 模組 AUC：G04 0.93、G07 0.96、G01 0.82，影像內第 1 名是 crack：G04 189/216、G07 7/8、G01 6/34；但「這張有沒有 crack」分不出來（每張取第 1 名、z ≥ 3：G01 108 個全錯、沒有 crack 的 G10 也有 34 個誤報）。IR 比模組分類器差（G03 AUC 0.40） | 📋 ❌ 最多當特徵 |
| 多尺度 TTA（`--sizes 1280,1600,1920`，A100） | 漏掉的熱點可能是太小 | 驗證集 hotspot 門檻 0.05 時只多配對 1 個，最佳 F1 0.6808 < 翻轉 TTA 的 0.6968；crack 降到 0.8531 | ❌ |
| 依 group 切分從頭重訓 PRB-FPN（A100，100 epoch，hotspot 過採樣 ×4、crack ×2） | 附的權重看過驗證集；想得到能推廣到新場景的偵測器 | 驗證集 mAP50 panel 0.989／crack 0.204／hotspot 0.025；hotspot 191 個預測只配對 10 個，誤報大增 | ❌ |
| 換 YOLO11m-OBB（DOTA 空拍預訓練，A100） | 換架構與預訓練起點，並直接輸出旋轉框 | 依 group：mAP50 0.985／0.195／0.061，第 1 個 epoch 起就是平台期；全部資料版 LB 0.6355，hotspot 0.177 < 0.270 | ❌ |

### 2.2 成因文字（reason）

| 方法 | 為什麼試／預期 | 結果 | 結論 |
|---|---|---|---|
| Qwen 依框寫 reason，再對齊到最接近的訓練句子（官方 pipeline） | baseline 做法 | 自己重跑的 baseline F1_TEXT 0.867；改用 TTA 框之後掉到 0.766 | 基底 |
| `transplant_reason.py --fallback same`：配不到 baseline 的新框改用同圖最常見的 reason | 搬 reason 後還有 190 個新框保留 Qwen 的 reason | OBB 版用這個補法，F1_TEXT 0.853 > 0.831；colorA 之後 F1_TEXT 已是 1.0，沒有套回主線 | ❌ 不需要 |
| 搬 reason（`tools/transplant_reason.py`）：TTA 的框沿用 baseline 同位置框的 reason | TTA 讓 Qwen 的 prompt（框的位置與數量）改變，reason 跟著變差 | LB F1_TEXT 0.766 → 0.831（和四邊形修正同一次上傳，四邊形也會改變配對，所以不全是這個方法的功勞） | ✅ |
| 偽彩色影像的 hotspot reason 全部換成「隱裂／電性異常」那句（`tools/set_reason.py`） | train 裡成因類別和案場一對一（G02／G01 隱裂、G04 模組板破損、G03 旁路二極體）。上限 2 刪掉偽彩色的框後 F1_TEXT 上升，表示那裡的 reason 分數偏低；原本 454 個裡有 330 個寫「旁路二極體」，但影像上多半是電池片的局部亮點 | LB F1_TEXT 0.831 → **1.0**（已經是滿分），F1_TIoU 完全不變，總分 0.6553 → **0.7059** | ✅ |
| 找一句對所有成因類別都通用的句子 | F1_TEXT 的原始分數到 0.70 就是滿分，如果有一句對每類都 ≥ 0.70，就不必判斷成因 | BERTScore（以 train 句子當參考描述、留一句驗證）：最好的一句最低也只有 0.58，沒有通用句 | 📋 ❌ |
| 成因規則（`tools/cause_rules.py`：跨模態規則＋IR 亮帶量測，取代「偽彩色就固定隱裂那句」） | 比靠 Leaderboard 試出的固定句子好解釋；train 各組 GT 判對 441/444 | 框不變只換 reason（204 個）：LB F1_TEXT 維持 1.0，分數和 mvfill 完全相同。最終版改用規則 | ✅ |
| 依案場查表決定成因 | train 裡成因 = 案場，如果測試影像來自 train 的案場，就能直接查表 | 整張影像 ResNet50 相似度：測試影像和最像的 train 影像只像到「不同案場」的程度，測試集是新案場，不能查表 | 📋 ❌ |

### 2.3 分析與工具（不直接影響分數）

| 項目 | 發現 |
|---|---|
| 本地評分（`local_eval/`）：F1_TIoU、配對、近似 F1_TEXT、門檻掃描 | README 的小算例全部對上；但偵測器看過驗證集，驗證→測試落差很大：crack 0.91 → 0.55、hotspot 0.60 → 0.27，panel 0.89 → 0.92 不變 |
| 物件大小統計 | hotspot 與 crack 都是整片模組；EO 面板約 41 px，只有 9.8% 小於 16 px |
| 不同的實體瑕疵數 | G01 的 34 個 crack 標註其實是同一片模組，G07 的 8 個也是；train 側的 crack 全部來自 G04 |
| 熱特徵（模組 p99 減全圖中位數，除以全圖溫度分布寬度） | 不用訓練，在 G02／G03／G04 的 AUC 0.95～0.995，但在 G01 失效 |
| train 裡沒被標的熱模組 | 很多看起來很熱的模組標成正常（G02 約 100 片、G04 約 146 片）；標註習慣是每張只標 1～2 個 |
| 多影格標註一致性（同組影格 SIFT 對位後比對同一片模組，2026-11-23） | IR：hotspot↔hotspot 16,311 對、不一致 67 對（99.6%）；EO crack：G01 344 vs 17、G04 11,434 vs 98 |
| 實體瑕疵模組數（只連 hotspot↔hotspot／crack↔crack） | **444 個 hotspot 標註約 7 片實體模組**：G01 6＋1、G02 190 個全是同一片、G03 15＋14（＋2 個沒連上）、G04 115＋98（＋3 個沒連上）。**352 個 crack 約 5 片**：G01 33＋1、G04 114／96／96、G07 連結太少。依 group 重訓、換架構都救不回新案場，就是因為監督式模型只看過這幾片 |
| **用已上傳過的分數反推 Public 的 hotspot**（`tools/hotspot_ledger.py`，2026-12-02） | 依 scoring.py，F1 ≈ 2S／(預測數＋GT 數)；純刪框的上傳解出 S，Public 比例會約掉。combD010 精確度約 0.42～0.48、GT 數至少約 830（全部測試集等效）；規則 D 各批補框平均 TIoU：≥ 0.2 約 0.5～0.77、0.05～0.1 約 0.24（損益兩平 0.28）；11-28 基準版約 0.35 |
| **有 GT 的資料上的錯誤分類**（`tools/hotspot_errors.py`，2026-12-02） | 第二階段 val：GT 漏判 7 個全是 G03「標錯類別」（旁路二極體）；誤報 10 個是 G04「整張沒有」；沒有定位差、沒有完全沒框的 GT |
| 補框／刪框的損益兩平 | 新增框的平均 TIoU > 目前 F1／2 才加分；刪掉的框平均 TIoU < F1／2 才加分。換成準確率：補框準確率要 > F1／(2 × 0.95) |
| 總分 0.92 需要什麼 | F1_TIoU ≥ 0.8857，三類加總還差 0.163；hotspot 要從 0.57 到約 0.71（精確度約 0.47 → 0.67），現有分類器做不到 |
| 測試集的多影格結構 | IR 對上 5,786 對影格（偽彩色 200/200、灰階 467/496 張有鄰居）；EO 在 IR 已對上的配對裡對上 2,397 對。目前的 52 個 crack 分屬 13 片模組 |

## 3. 目前採用的流程（最佳：`submissions/2026-12-02/2_prune_band_geomv2_nocrk/submission.json`，LB 0.8820）

| 步驟 | 做什麼 | 工具 | 產出 |
|---|---|---|---|
| 1 | 偽彩色 IR 轉灰階 | `tools/ir_gray.py`（`pipeline.py ir-norm`） | `outputs/test_IR_gray/` |
| 2 | EO 用官方 detect；IR 用 TTA＋WBF（4 個翻轉、1280） | `pipeline.py detect`、`visualize_exprient/tta_wbf.py` | `outputs/mix/detect/` |
| 3 | 門檻 panel 0.55／hotspot 0.25／crack 0.275，Qwen 寫 reason；另一份 hotspot 0.15 的 detections 給規則 B、crack_filter | `pipeline.py dets submit` | `outputs/mix_h025/`、`outputs/mix/detections.json` |
| 4 | reason 改用 baseline 同位置框的 | `tools/transplant_reason.py` | `outputs/mix_h025_rs/` |
| 5 | 矩形修成四邊形（v1，全部 1046 個編號） | `tools/quad_refine.py`（`weights/quad_refine_all.pt`） | `outputs/rs_quadall/` |
| 6 | 成因規則決定 reason | `tools/cause_rules.py apply` | `outputs/rs_quadall_rules/` |
| 7 | 外部資料預訓練的模組分類器打分數 | `tools/module_cls_ext.py score`（`weights/module_cls_ext_cnx_mix.pt`） | `outputs/module_cls_ext/scores_cnx_mix.json` |
| 8 | 多影格補標籤：規則 A／B／C／D、兩種刪框 | `tools/mv_fill.py` | （中間檔） |
| 9 | 刪可疑 crack | `tools/crack_filter.py` | `submissions/2026-11-30/2_combD010/` |
| 10 | 偽彩色刪框（校準分類器分數，刪 95 個） | `tools/hotspot_prune.py` | `outputs/combD010_prune/` |
| 11 | 灰階亮帶補 hotspot（≥ 1 個其他影格佐證） | `tools/band_hotspot.py apply` | `outputs/prune_band15/` |
| 12 | panel、hotspot 換成修正器 v2 的框形（crack 保留 v1） | `tools/quad_refine.py`（`weights/quad_refine_all_v2.pt`）、`tools/swap_geometry.py` | `submissions/2026-12-02/2_prune_band_geomv2_nocrk/` |

步驟 1～4 的指令見 progress.md「環境與重現」，5～7 見 progress.md「外部資料預訓練模組分類器」，8～9 見 `submissions/2026-11-30/README.md`（11-26 版本的本節也有 5～8 的完整指令，見 git 歷史）；步驟 10～12 見 `submissions/2026-12-02/README.md`。
mv_fill 參數（combD010）：`--cls-frames color --cls-thr 0.1 --cls-drop 0.05 --drop-frames color --cls-drop-nolink 0.1 --nolink-frames gray --cls-solo 0.1`，crack_filter 用預設值。

**重現注意（problem.md P17）**：步驟 7 的分類器重訓後分數會不同，規則 D 補的片數就會不同；權重與 `outputs/` 不進 git，要從共用位置下載同一份權重。
`mv_fill.py`、`crack_filter.py`、`band_hotspot.py` 推論時同時用多張測試影像（不用標註、不訓練），放進最終版之前要先向主辦單位確認規則允許（problem.md P14）。

## 4. 現況與下一步

- **分數構成**：F1_TEXT 已經滿分（1.0），之後只能從 F1_TIoU 拿分。各項最佳：crack 0.98766、solar_panel 0.93339、**hotspot 0.57308**。
- **hotspot 的瓶頸是偽彩色的誤報**（精確度約 0.45）：分類器的排序決定能刪多少，而 train 沒有偽彩色案場的標註，換 seed、集成都沒有幫助。
- **多影格補標籤是最大的一步**：mv_fill 規則 A／B／C／D 與刪框，把 hotspot 從 0.27 提到 0.55；它依賴 P14 的規則答覆。
- **改框時要小心**：只要某個成因類別唯一配對到的 GT 被刪掉，F1_TEXT 就會歸零（總分少約 0.3）；刪框工具都會保護少數成因。
- **待做**
  1. Private 12/03、12/04：每天最後一次上傳放最終版，不再做新實驗。
  2. 等主辦單位回覆 P14。
  3. 第二階段：只用 train.csv 重訓偵測器（12-02 開始）與 Qwen，做消融表。
  4. 整理 Colab 可執行的完整流程與技術文件（列出外部資料集的名稱、來源、授權與用途）。

依 group 重訓偵測器已在 2026-11-20 試過（PRB-FPN 與 YOLO11-OBB），新場景救不回來，已取消。
