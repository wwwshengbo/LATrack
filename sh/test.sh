# =========================
# Single GPU Evaluation Script
# =========================

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export CUBLAS_WORKSPACE_CONFIG=:4096:8

output_dir="../output/test"    # 输出
weight_path="/home/www/code/RGBT/LATrack/output/LATrack-dinov2-2026.11.26-12.23.56-914602/checkpoint/epoch_2/model.bin"    # 权重使用



timestamp=$(date +"%Y.%m.%d-%H.%M.%S")

mkdir -p "$output_dir"

echo "Start Single-GPU Evaluation..."
echo "Weight: $weight_path"
echo "Output: $output_dir"
echo "Time: $timestamp"

# =========================
#  LATrack  单卡评估
# =========================

python ../main.py LATrack dinov2 \
  --eval \
  --mixin_config evaluation \
  --mixin_config eval_bs_8 \
  --weight_path "$weight_path" \
  --device cuda \
  --disable_wandb \
  --output_dir "$output_dir" \
  |& tee -a "$output_dir/eval_stdout-$timestamp.log"

echo "Evaluation Finished Successfully."