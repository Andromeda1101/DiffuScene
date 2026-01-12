#!/bin/bash

# 高质量末期生成过程视频/PLY序列
# 跳过前期噪声阶段，专注于末期优化过程，提高帧数获得更流畅的视频

cd ./scripts

# Test 1: 仅保存后50%的过程，20帧高质量视频
# echo "=========================================="
# echo "Test 1: 后50%过程，20帧视频（高质量）"
# echo "=========================================="
# xvfb-run -a python generate_diffusion.py \
#     ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
#     ../pretrained/highquality_video_50percent \
#     ../3d_front_processed/threed_future_model_bedroom.pkl \
#     --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
#     --without_screen \
#     --n_sequences 16 \
#     --render_top2down \
#     --no_texture \
#     --without_floor \
#     --save_progressive_video \
#     --video_num_steps 20 \
#     --video_start_percent 0.5 \
#     --video_fps 10

# echo ""
# echo "Test 1 完成。视频保存至: outputs/highquality_video_50percent/progressive_video/"

# Test 2: 仅保存后30%的过程，30帧超高质量
echo ""
echo "=========================================="
echo "Test 2: 后30%过程，30帧视频（超高质量）"
echo "=========================================="
xvfb-run -a python generate_diffusion.py \
    ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    ../pretrained/bedrooms_video \
    ../3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
    --without_screen \
    --n_sequences 10 \
    --render_top2down \
    --no_texture \
    --without_floor \
    --save_progressive_video \
    --video_num_steps 1 \
    --video_start_percent 0.9 \
    --video_fps 10 \
    --path_to_3d_future_models_dir ../dataset/3D-FUTURE-model

# echo ""
# echo "Test 2 完成。视频保存至: outputs/highquality_video_30percent/progressive_video/"

# Test 3: PLY格式，后40%过程，25帧
# echo ""
# echo "=========================================="
# echo "Test 3: 后40%过程，25帧PLY序列"
# echo "=========================================="
# xvfb-run -a python generate_diffusion.py \
#     ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
#     ../pretrained/highquality_ply_40percent \
#     ../3d_front_processed/threed_future_model_bedroom.pkl \
#     --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
#     --without_screen \
#     --n_sequences 16 \
#     --render_top2down \
#     --no_texture \
#     --without_floor \
#     --save_progressive_ply \
#     --ply_as_point_cloud \
#     --ply_num_points 80000 \
#     --video_num_steps 25 \
#     --video_start_percent 0.6 \
#     --path_to_3d_future_models_dir ../dataset/3D-FUTURE-model

# echo ""
# echo "Test 3 完成。PLY文件保存至: outputs/highquality_ply_40percent/progressive_ply/"

# Test 4: 同时生成视频和PLY，后50%，15帧
# echo ""
# echo "=========================================="
# echo "Test 4: 后50%过程，同时生成视频和PLY"
# echo "=========================================="
# xvfb-run -a python generate_diffusion.py \
#     ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
#     ../outputs/highquality_both_50percent \
#     ../3d_front_processed/threed_future_model_bedroom.pkl \
#     --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
#     --without_screen \
#     --n_sequences 2 \
#     --render_top2down \
#     --no_texture \
#     --without_floor \
#     --save_progressive_video \
#     --save_progressive_ply \
#     --video_num_steps 15 \
#     --video_start_percent 0.5 \
#     --video_fps 10

# echo ""
# echo "Test 4 完成。"
# echo "  视频: outputs/highquality_both_50percent/progressive_video/"
# echo "  PLY:  outputs/highquality_both_50percent/progressive_ply/"

echo ""
echo "=========================================="
echo "所有测试完成！"
echo "=========================================="
echo ""
echo "推荐设置："
echo "  - 快速预览: --video_start_percent 0.6 --video_num_steps 10"
echo "  - 标准质量: --video_start_percent 0.5 --video_num_steps 20"
echo "  - 高质量:   --video_start_percent 0.3 --video_num_steps 30"
echo "  - 超高质量: --video_start_percent 0.2 --video_num_steps 50"
