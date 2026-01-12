#!/bin/bash
# DiffuScene 训练脚本
# 
# 配置说明：
# - 使用与原始代码完全一致的配置
# - schedule_type: linear（重要！cosine会导致loss上升）
# - use_constraint_loss: false（constraint loss与MSE训练冲突）
# - loss_iou: true（温和的碰撞惩罚）

set -e

cd /home/ubuntu/myvdb/DiffuScene/scripts

# 激活环境
source /home/ubuntu/myvdb/miniconda3/etc/profile.d/conda.sh
conda activate diffuscene

# 配置文件
CONFIG="../config/uncond/diffusion_bedrooms_with_relationship_loss.yaml"
OUTPUT_DIR="../outputs/my_training"
EXPERIMENT_TAG="diffusion_bedrooms_optimized"

echo "=============================================="
echo "DiffuScene 训练"
echo "=============================================="
echo "配置文件: $CONFIG"
echo "输出目录: $OUTPUT_DIR"
echo "实验标签: $EXPERIMENT_TAG"
echo "=============================================="

# 显示关键配置
echo ""
echo "关键配置参数:"
grep -E "(schedule_type|use_constraint_loss|loss_iou)" $CONFIG | head -5
echo ""

# 开始训练
echo "开始训练..."
xvfb-run -a python train_diffusion.py $CONFIG $OUTPUT_DIR \
    --experiment_tag $EXPERIMENT_TAG \
    --with_wandb_logger

echo ""
echo "训练完成！"
