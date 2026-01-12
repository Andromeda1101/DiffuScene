#!/bin/bash
# 
# 快速启动脚本：使用PLY生成功能进行训练
# Usage: bash run/train_with_ply.sh [experiment_name] [config_file]
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT_NAME="${1:-bedroom_exp_with_ply}"
CONFIG_FILE="${2:-config/test_quick.yaml}"
CHECKPOINT_DIR="${PROJECT_ROOT}/output/checkpoints"
LOG_DIR="${PROJECT_ROOT}/output/logs"

echo -e "${BLUE}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║  DiffuScene 训练 + PLY生成                           ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════╝${NC}"
echo ""

# 验证环境
echo -e "${YELLOW}📋 环境检查...${NC}"

if [ ! -d "$PROJECT_ROOT" ]; then
    echo -e "${RED}✗ 项目目录不存在: $PROJECT_ROOT${NC}"
    exit 1
fi

if [ ! -f "$PROJECT_ROOT/$CONFIG_FILE" ]; then
    echo -e "${RED}✗ 配置文件不存在: $PROJECT_ROOT/$CONFIG_FILE${NC}"
    exit 1
fi

# 检查配置中是否启用了gen_ply
if grep -q "gen_ply.*true" "$PROJECT_ROOT/$CONFIG_FILE"; then
    echo -e "${GREEN}✓ gen_ply 已启用${NC}"
else
    echo -e "${YELLOW}⚠ 警告: gen_ply 未在配置中启用${NC}"
    echo -e "${YELLOW}  如需生成PLY，请在 $CONFIG_FILE 中添加: gen_ply: true${NC}"
fi

# 检查模型库
echo -e "${YELLOW}📦 检查3D模型库...${NC}"
MODEL_PKL="$PROJECT_ROOT/3d_front_processed/threed_future_model_bedroom.pkl"
if [ ! -f "$MODEL_PKL" ]; then
    echo -e "${YELLOW}⚠ 模型库不存在，需要生成...${NC}"
    cd "$PROJECT_ROOT/scripts"
    echo -e "${BLUE}  运行: python pickle_threed_fucture_dataset.py${NC}"
    python pickle_threed_fucture_dataset.py || true
    cd "$PROJECT_ROOT"
fi

if [ -f "$MODEL_PKL" ]; then
    SIZE=$(du -h "$MODEL_PKL" | cut -f1)
    echo -e "${GREEN}✓ 模型库已就绪 ($SIZE)${NC}"
else
    echo -e "${YELLOW}⚠ 模型库仍未找到，继续运行...${NC}"
fi

# 创建输出目录
echo -e "${YELLOW}📁 准备输出目录...${NC}"
mkdir -p "$CHECKPOINT_DIR"
mkdir -p "$LOG_DIR"
echo -e "${GREEN}✓ 输出目录: $CHECKPOINT_DIR/${NC}"

# 显示配置信息
echo ""
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${BLUE}训练配置：${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo "  📝 实验名称: $EXPERIMENT_NAME"
echo "  ⚙️ 配置文件: $CONFIG_FILE"
echo "  💾 检查点: $CHECKPOINT_DIR/$EXPERIMENT_NAME"
echo "  📊 日志: $LOG_DIR"
echo ""

# 显示validation配置
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${BLUE}Validation 配置：${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
grep -A 10 "^validation:" "$PROJECT_ROOT/$CONFIG_FILE" | sed 's/^/  /'
echo ""

# 显示开始信息
echo -e "${GREEN}🚀 开始训练...${NC}"
echo ""
echo "PLY文件将保存到:"
echo "  $CHECKPOINT_DIR/$EXPERIMENT_NAME/ply_output/"
echo ""
echo "训练进行中，每个validation周期会自动生成PLY文件..."
echo ""

# 运行训练
cd "$PROJECT_ROOT"
python scripts/train_diffusion.py \
    --experiment_name "$EXPERIMENT_NAME" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --log_dir "$LOG_DIR" \
    "$CONFIG_FILE"

# 显示完成信息
echo ""
echo -e "${BLUE}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  ✓ 训练完成！                                        ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════╝${NC}"
echo ""

echo "📊 查看生成的PLY文件:"
echo "  ls -lh $CHECKPOINT_DIR/$EXPERIMENT_NAME/ply_output/"
echo ""

echo "🔍 Python查看示例:"
echo "  import open3d as o3d"
echo "  mesh = o3d.io.read_triangle_mesh("
echo "      '$CHECKPOINT_DIR/$EXPERIMENT_NAME/ply_output/epoch_00000/generated_scene_epoch_00000.ply'"
echo "  )"
echo "  o3d.visualization.draw_geometries([mesh])"
echo ""

echo "📚 了解更多: 阅读 TRAINING_PLY_INTEGRATION.md"
