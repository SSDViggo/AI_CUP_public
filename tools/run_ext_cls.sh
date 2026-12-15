#!/usr/bin/env bash
# 外部資料預訓練 module_cls：在 GPU 伺服器的專案根目錄執行。
#   nohup bash tools/run_ext_cls.sh > logs/ext_cls.log 2>&1 &
#   tail -n 50 logs/ext_cls.log
# 離線環境（不能連外網）：先上傳本機打包的 ext_bundle.tar.gz 並解壓，裡面已有
#   outputs/module_cls/train_cache.npz、outputs/module_cls_ext/ext_cache.npz、torch_home/（ImageNet 權重），不需要下載任何東西。
# 跑完把 outputs/module_cls_ext/*/ 和 weights/ext_pre_*.pt 帶回本機，看 summary 再決定 train 哪個 tag。
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/.."
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_home}  # torchvision 從 $TORCH_HOME/hub/checkpoints/ 找 ImageNet 權重
mkdir -p logs

# 0. 環境檢查（失敗就停，不浪費時間）
$PY - <<'EOF'
import cv2, numpy, scipy, torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cv2", cv2.__version__, "| numpy", numpy.__version__)
assert torch.cuda.is_available(), "看不到 GPU"
print("GPU", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
torch.ones(8, device="cuda").sum().item()  # RTX 5090（sm_120）需要 torch >= 2.7 且是 CUDA 12.8 版，太舊會在這裡報錯
EOF

# 1. 外部資料快取（離線時由 bundle 提供；連得上網路才會自動下載）
if [ ! -f outputs/module_cls_ext/ext_cache.npz ]; then
  mkdir -p data/external
  if [ ! -f data/external/ism.zip ]; then
    curl -fL -o data/external/ism.zip \
      https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip
  fi
  if [ ! -f data/external/pvf10.zip ]; then
    curl -fL -o data/external/pvf10.zip \
      https://media.githubusercontent.com/media/wangbobby1026/PVF-Dataset/master/PVF-10.zip
  fi
  echo "5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189  data/external/pvf10.zip" | sha256sum -c -
  [ -d data/external/ism/InfraredSolarModules ] || $PY -m zipfile -e data/external/ism.zip data/external/ism/
  [ -d data/external/pvf10/PVF-10 ] || $PY -m zipfile -e data/external/pvf10.zip data/external/pvf10/
  $PY -u tools/module_cls_ext.py prep
fi
[ -f outputs/module_cls/train_cache.npz ] || echo "沒有 outputs/module_cls/train_cache.npz，會從 data/train/IR 重建（需要 data/train 與 data/train_groups.csv）"

# 2. 預訓練（resnet18 和舊版 module_cls 相同，方便比較；最後一個是較大的 backbone）
[ -f weights/ext_pre_pvf.pt ]  || $PY -u tools/module_cls_ext.py pretrain --data pvf  --out weights/ext_pre_pvf.pt
[ -f weights/ext_pre_both.pt ] || $PY -u tools/module_cls_ext.py pretrain --data both --out weights/ext_pre_both.pt
[ -f weights/ext_pre_both_cnx.pt ] || $PY -u tools/module_cls_ext.py pretrain --data both --arch convnext_tiny \
  --bs 64 --out weights/ext_pre_both_cnx.pt

# 3. 留一組比較（每個 tag 5 個 fold；已跑完的 tag 跳過）
run_cv() { [ -f "outputs/module_cls_ext/$1/cv_metrics.json" ] || $PY -u tools/module_cls_ext.py cv --tag "$@"; }
run_cv imagenet --init imagenet                                    # 基準：等同舊版 module_cls
run_cv pvf      --init weights/ext_pre_pvf.pt
run_cv both     --init weights/ext_pre_both.pt
run_cv both_mix --init weights/ext_pre_both.pt --mix 0.5
run_cv cnx_mix  --init weights/ext_pre_both_cnx.pt --mix 0.5

# 4. 並排比較，並把要帶回本機的結果打包
$PY -u tools/module_cls_ext.py summary | tee outputs/module_cls_ext/summary.txt
tar czf ext_res.tar.gz outputs/module_cls_ext/*/ outputs/module_cls_ext/summary.txt weights/ext_pre_*.pt
echo "完成，結果在 ext_res.tar.gz。挑 LOGO_F1／AUC_pool 最好的 tag 後：$PY tools/module_cls_ext.py train --tag <tag>"
