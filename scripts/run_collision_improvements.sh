#!/bin/bash
# 碰撞改进快速启动脚本

set -e

echo "========================================"
echo "DiffuScene 碰撞检测改进方案"
echo "========================================"
echo ""

# 获取脚本参数
STRATEGY=${1:-"resolution"}  # resolution, high-weight, trained
NUM_SCENES=${2:-3}

cd /home/ubuntu/myvdb/DiffuScene

case "$STRATEGY" in
    "resolution")
        echo "执行方案: 碰撞后处理分离"
        echo "使用迭代推离算法分离碰撞的物体"
        echo ""
        
        python scripts/generate_improved.py \
            --resolve-collisions \
            --max-iterations 5 \
            --push-factor 0.1 \
            --num-scenes $NUM_SCENES \
            --output-dir outputs/baseline_with_resolution \
            --no-texture
        
        echo ""
        echo "✅ 完成! 结果保存在 outputs/baseline_with_resolution/"
        echo ""
        echo "比较基线:"
        echo "  基线碰撞对数: 65 (3 个场景)"
        echo "  当前碰撞对数: (检查输出日志)"
        echo ""
        ;;
        
    "high-weight")
        echo "执行方案: 提高碰撞权重重新训练"
        echo "⚠️  这将启动长时间的训练过程"
        echo ""
        echo "需要手动执行:"
        echo "  1. 修改配置文件 (或创建新的):"
        echo "     config/uncond/diffusion_bedrooms_instancond_lat32_high_weight.yaml"
        echo ""
        echo "  2. 在配置中设置更高的碰撞权重:"
        echo "     strict_collision_weight: 10.0"
        echo "     strict_penetration_weight: 5.0"
        echo ""
        echo "  3. 启动训练:"
        echo "     python -m torch.distributed.launch \\"
        echo "       --nproc_per_node 4 scripts/train.py \\"
        echo "       --config-file config/uncond/diffusion_bedrooms_instancond_lat32_high_weight.yaml"
        echo ""
        ;;
        
    "trained")
        echo "执行方案: 使用密度条件训练新模型"
        echo "⚠️  这将启动长时间的训练过程"
        echo ""
        echo "需要手动执行:"
        echo "  python -m torch.distributed.launch \\"
        echo "    --nproc_per_node 4 scripts/train.py \\"
        echo "    --config-file config/uncond/diffusion_bedrooms_density_cond.yaml"
        echo ""
        echo "密度条件参数:"
        echo "  - num_furniture: 标准化的家具数量 (0-1)"
        echo "  - space_utilization: 空间利用率 (0-1)"
        echo ""
        ;;
        
    *)
        echo "未知方案: $STRATEGY"
        echo ""
        echo "用法: bash $(basename $0) <strategy> [num_scenes]"
        echo ""
        echo "可用方案:"
        echo "  resolution  - 碰撞后处理分离 (推荐，快速)"
        echo "  high-weight - 提高权重重新训练 (中期)"
        echo "  trained     - 密度条件模型训练 (长期)"
        echo ""
        echo "示例:"
        echo "  bash $(basename $0) resolution 3"
        echo "  bash $(basename $0) high-weight 5"
        exit 1
        ;;
esac

echo "========================================"
echo "有关详细信息，请查看:"
echo "  outputs/IMPLEMENTATION_GUIDE.md"
echo "  outputs/collision_comparison.png"
echo "========================================"
