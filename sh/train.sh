#单卡设置
# =========================
# Single GPU Training Script
# =========================

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# ---- 路径设置 ----
#output_dir="../output"  #
output_dir="../output"
weight_path="/home/www/code/RGBT/LATrack/pretrained_models/base_LATrack_r16_g8.bin"   #gola
#weight_path="/home/www/code/RGBT/GOLA-main/pretrained_models/base.bin"

timestamp=$(date +"%Y.%m.%d-%H.%M.%S")

mkdir -p "$output_dir"

echo "Start Single-GPU Training..."
echo "Output dir: $output_dir"
echo "Weight path: $weight_path"
echo "Time: $timestamp"

# =========================
#LATrack 单卡训练  全微调 dinov2_full_finetune
# =========================

# 部分微调
python ../main.py LATrack dinov2 \
  --disable_wandb \
  --weight_path "$weight_path" \
  --output_dir "$output_dir" \
  |& tee -a "$output_dir/train_stdout-$timestamp.log"




echo "Training Finished Successfully."