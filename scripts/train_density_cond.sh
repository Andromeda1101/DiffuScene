#!/bin/bash
# 训练带有密度条件的 DiffuScene 模型

cd /home/ubuntu/myvdb/DiffuScene/scripts

# 使用 xvfb 运行（无显示器环境）
xvfb-run -a python train_diffusion.py \
    ../config/uncond/diffusion_bedrooms_density_cond.yaml \
    ../outputs/density_cond \
    --experiment_tag density_condition \
    --with_wandb_logger
