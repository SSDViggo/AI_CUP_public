# Colab 重現：第一階段最終提交

- `AI_CUP_final.ipynb`：在 Colab 打開，依序執行即可。
- `final_pipeline.sh`：完整流程本體（Colab、Linux、Windows Git Bash 都能跑），每一步的輸出已存在就跳過。
- `compare_submissions.py`：重跑的結果和當時上傳的檔案比對（是否逐位元相同、框數、label 差異、框形 IoU）。

## 程式碼與權重

筆記本直接 `git clone` 本 repo（https://github.com/SSDViggo/AI_CUP_public ），權重在 Git LFS（約 1.5 GB），不用另外準備。
請用 `git clone`（筆記本已寫好）：GitHub 頁面上的「Download ZIP」不含 Git LFS 權重，`.pt` 只會是約 130 bytes 的指標檔，執行時會出現 `invalid load key, 'v'`。

## 雲端硬碟要放的東西（`MyDrive/AI_CUP/`）

| 路徑 | 內容 |
|---|---|
| `data.zip` | 下面三列打包成一個檔（解壓後是 `data/...`）；Colab 從雲端硬碟逐檔複製幾千張影像很慢，建議用 zip |
| `data/train/`、`data/test/` | 競賽資料，底下直接是 `EO/`、`IR/` |
| `data/train_groups.csv` | 資料集補充檔裡的 |
| `data/make_submission.py`、`data/test_images.csv` | evaluation kit（author-kit_1012）的版本 |

## 權重

| 檔案 | 在哪 | 用途 | 怎麼來的 |
|---|---|---|---|
| `prb/runs/train/pv/weights/best.pt` | git（LFS） | 偵測器 | 官方 baseline 附的 |
| `weights/qwen_reason/` | git（LFS） | 成因文字 | 官方 baseline 附的 |
| `weights/quad_refine_all_v2.pt` | git（LFS） | 四邊形修正器 v2（panel、hotspot 框形） | `tools/quad_refine.py train --backbone convnext_tiny ... --ids all` |
| `weights/hotspot_gbdt.joblib` | git | 沒有用在最終提交（12-03 之後的實驗） | `tools/hotspot_cls.py` |
| `weights/quad_refine_all.pt` | git（LFS） | 四邊形修正器 v1 | `tools/quad_refine.py train --ids <全部 1046 個編號>` |
| `weights/module_cls_ext_cnx_mix.pt` | git（LFS） | 模組分類器（步驟 10、11：刪 95 個 hotspot、分段刪框、label 統一） | `module_cls_ext.py train --tag cnx_mix`，A100 訓練（problem.md P17；隊友 12-12 推上） |
| `weights/module_cls_ext_cnx_mix_4060.pt` | git（LFS） | 模組分類器（步驟 7、8：規則 C／D、兩種刪框） | `module_cls_ext.py train --tag cnx_mix --out weights/module_cls_ext_cnx_mix_4060.pt`（RTX 4060） |

兩份分類器設定相同，只差在訓練的 GPU；分數不同（P17），所以兩份都要。改用 A100 那份跑步驟 7、8 時，`combD010` 會差 384 個 label。
在 RTX 4060 上重訓是確定性的：12-12 重訓的分數和原本那份**完全相同**（最大差 0.0）。

模組分類器的預訓練用到外部資料（競賽規則允許，報告要列出）：
- PVF-10（Wang et al., *Applied Energy* 376:124187, 2024；github.com/wangbobby1026/PVF-Dataset；非商業研究免費、須引用）
- InfraredSolarModules（Raptor Maps, ICLR 2020 AI4Earth workshop；github.com/RaptorMaps/InfraredSolarModules；MIT）
- ImageNet 預訓練的 ResNet18／ConvNeXt-tiny（torchvision）

分類器權重已附上，重現時**不需要**下載外部資料；要從頭訓練分類器才需要（`tools/run_ext_cls.sh`）。

## 流程與對照

| 步驟 | 輸出（`outputs_final/`） | 對照檔（當時上傳的） | Public |
|---|---|---|---|
| 1～6 baseline → IR TTA 混合 → 搬 reason → 修正器 v1 → 成因規則 | `rs_quadall_rules` | — | — |
| 7～9 分類器 → mv_fill（規則 A／B／C／D、兩種刪框）→ 刪可疑 crack | `combD010` | `submissions/2026-11-30/2_combD010` | 0.8752297 |
| 10 刪 95 個 hotspot → 灰階亮帶 → 框形換成 v2（crack 保留 v1） | `final_1202` | `submissions/2026-12-02/2_prune_band_geomv2_nocrk` | 0.8819671 |
| 11 分段刪框（62 個）→ 模組 label 統一（−23／+13）→ 框形換成 v2 | `final_1203` | `submissions/2026-12-03/submission.json` | 0.8864763 |
| 12 12-04 最後一次提交（`submission_3.json`）＝ 步驟 11 重新上傳 | `final_1203` | `submissions/2026-12-03/submission.json` | 0.8864763；Private 0.8732526（28/368） |

**2026-12-12 在 RTX 4060 上從原始影像完整重跑（步驟 1～11）**：
- `combD010` 和當時上傳的 `2_combD010` **逐位元相同**（`rs_quadall_rules` 也相同）。
- `final_1202`、`final_1203` 和當時上傳的：框數、**每個框的 label 完全相同**；框形平均 IoU 0.9998
  （修正器 v2 在不同 GPU 上的小數誤差，不影響 label）。
- 步驟 10 用 `--n-drop 95` 固定刪框數：預設的「預期最佳 × 0.5」在 4060 上算出 94（189 × 0.5 四捨五入），
  A100 當時是 95；差的那 1 個框（test_613 #45，分數 0.051）剛好在邊界。

**最終提交（Private 計分）**：12-04 最後上傳的 `submission_3.json` 就是 12-03 22:39 上傳過的同一份（兩次 Public 都是 0.8864763），
也就是本流程步驟 11 的 `final_1203`。`hotspot_edits.py` 的 `newdet-add`／`selfdrop`／`calib-drop` 沒有用在最終提交；
12-03 23:46 另一次上傳 `submission_4.json`（0.8850493）分數較低，沒有採用。

**2026-12-14 在 Colab（Tesla T4、Python 3.13、torch 2.14.1+cu130）用 `AI_CUP_final.ipynb` 完整重跑**：
- 不是逐位元相同：`combD010` 多 2 個框、4 個 label 不同；`final_1203` 共 64,139 個框（上傳版 64,137），
  同位置配對 64,135 個、框形平均 IoU 0.9998，label 不同 3 個（hotspot 1,468 vs 1,467）。
- 差異在偵測階段就出現（不同 GPU 與套件版本的浮點誤差讓極少數框改變，約占全部框數的 0.005%）；同一張 RTX 4060 重跑則逐位元相同。
- Colab 安裝 `requirements.txt` 時會出現 pandas、huggingface-hub 的相依衝突警告（Colab 內建套件），不影響流程。

## 時間

| 步驟 | Colab T4（12-14 實測） | RTX 4060 |
|---|---|---|
| 1 baseline（偵測＋Qwen） | 約 5 分鐘 | 約 3 分鐘 |
| 2 IR TTA | 約 6 分鐘 | 約 5 分鐘 |
| 3 混合偵測＋Qwen 重寫 reason | 約 2 分鐘 | 約 3 分鐘 |
| 5 修正器 v1＋v2 | 約 6 分鐘 | 約 5 分鐘 |
| 7 分類器打分 | 約 3 分鐘 | 約 2～3 分鐘 |
| 8 多影格對位與補標籤（CPU） | 約 36 分鐘 | 約 15 分鐘 |
| 10 第二次打分＋刪框＋亮帶＋換框形 | 約 6 分鐘 | 約 3～4 分鐘 |
| 其餘 | 幾秒～2 分鐘 | 幾秒～1 分鐘 |
| **合計** | **66.5 分鐘（每張 2.87 秒），GPU 記憶體峰值 2,987 MiB** | 約 40 分鐘（每張約 1.7 秒） |

GPU 記憶體峰值是 notebook 第 4 步用 nvidia-smi 每 0.5 秒記錄的整張卡用量。
