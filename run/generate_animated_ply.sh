#!/bin/bash

# 生成单个PLY动画文件（而不是多个独立文件）
# 所有时间步合并在一个PLY文件中

cd ./scripts

# Test 1: 生成单个动画PLY文件（网格格式）
# echo "=========================================="
# echo "Test 1: 单个动画PLY文件（网格）"
# echo "=========================================="
# xvfb-run -a python generate_diffusion.py \
#     ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
#     ../outputs/animated_ply_mesh \
#     ../3d_front_processed/threed_future_model_bedroom.pkl \
#     --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
#     --without_screen \
#     --n_sequences 2 \
#     --render_top2down \
#     --no_texture \
#     --without_floor \
#     --save_progressive_ply \
#     --ply_as_video \
#     --video_num_steps 20 \
#     --video_start_percent 0.5

# echo ""
# echo "Test 1 完成。单个PLY文件保存至: outputs/animated_ply_mesh/progressive_ply/"

# Test 2: 生成单个动画PLY文件（点云格式）
# echo ""
# echo "=========================================="
# echo "Test 2: 单个动画PLY文件（点云）"
# echo "=========================================="
# xvfb-run -a python generate_diffusion.py \
#     ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
#     ../outputs/animated_ply_pointcloud \
#     ../3d_front_processed/threed_future_model_bedroom.pkl \
#     --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
#     --without_screen \
#     --n_sequences 16 \
#     --render_top2down \
#     --no_texture \
#     --without_floor \
#     --save_progressive_ply \
#     --ply_as_video \
#     --ply_as_point_cloud \
#     --ply_num_points 80000 \
#     --video_num_steps 20 \
#     --video_start_percent 0.5 \
#     --path_to_3d_future_models_dir ../dataset/3D-FUTURE-model

# echo ""
# echo "Test 2 完成。单个PLY文件保存至: outputs/animated_ply_pointcloud/progressive_ply/"

# Test 3: 高质量单个PLY动画（网格，更多帧）
# echo ""
# echo "=========================================="
# echo "Test 3: 高质量单个PLY动画（30帧）"
# echo "=========================================="
xvfb-run -a python generate_diffusion.py \
    ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    ../pretrained/animated_ply_highquality \
    ../3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
    --without_screen \
    --n_sequences 2 \
    --render_top2down \
    --no_texture \
    --without_floor \
    --save_progressive_ply \
    --ply_as_video \
    --video_num_steps 30 \
    --video_start_percent 0.3 \
    --path_to_3d_future_models_dir ../dataset/3D-FUTURE-model

echo ""
echo "Test 3 完成。单个PLY文件保存至: outputs/animated_ply_highquality/progressive_ply/"

echo ""
echo "=========================================="
echo "所有测试完成！"
echo "=========================================="
echo ""
echo "生成的文件："
echo "  - 每个场景一个 .ply 文件（包含所有时间步）"
echo "  - 配套的 _timesteps.json 文件（包含时间步信息）"
echo ""
echo "查看方式："
echo "  1. Blender: File -> Import -> Stanford (.ply)"
echo "  2. CloudCompare: 打开PLY文件"
echo "  3. Python: "
echo "     python visualize_ply.py view outputs/animated_ply_mesh/progressive_ply/*.ply"
echo ""
echo "注意："
echo "  - 单个PLY文件包含所有时间步的几何体"
echo "  - 可以在3D软件中将其拆分为动画关键帧"
echo "  - 文件大小 = 原来所有文件之和"
