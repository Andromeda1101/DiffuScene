#!/bin/bash

# Test script for generating progressive PLY files
# This script demonstrates the new PLY generation feature

cd ../scripts

# Test 1: Generate progressive PLY as mesh files
echo "=========================================="
echo "Test 1: Generating progressive PLY (mesh)"
echo "=========================================="
xvfb-run -a python generate_diffusion.py \
    ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    ../outputs/test_progressive_ply \
    ../3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
    --without_screen \
    --n_sequences 2 \
    --render_top2down \
    --save_mesh \
    --no_texture \
    --without_floor \
    --save_progressive_ply \
    --video_num_steps 10

echo ""
echo "Test 1 completed. PLY meshes saved to outputs/test_progressive_ply/progressive_ply/"

# Test 2: Generate progressive PLY as point clouds
echo ""
echo "=========================================="
echo "Test 2: Generating progressive PLY (point cloud)"
echo "=========================================="
xvfb-run -a python generate_diffusion.py \
    ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    ../outputs/test_progressive_ply_pointcloud \
    ../3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
    --without_screen \
    --n_sequences 2 \
    --render_top2down \
    --save_mesh \
    --no_texture \
    --without_floor \
    --save_progressive_ply \
    --ply_as_point_cloud \
    --ply_num_points 50000 \
    --video_num_steps 10

echo ""
echo "Test 2 completed. PLY point clouds saved to outputs/test_progressive_ply_pointcloud/progressive_ply/"

# Test 3: Generate both video and PLY
echo ""
echo "=========================================="
echo "Test 3: Generating both video and PLY"
echo "=========================================="
xvfb-run -a python generate_diffusion.py \
    ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    ../outputs/test_progressive_both \
    ../3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file ../pretrained_diffusion/bedrooms_uncond/model_30000 \
    --without_screen \
    --n_sequences 2 \
    --render_top2down \
    --save_mesh \
    --no_texture \
    --without_floor \
    --save_progressive_video \
    --save_progressive_ply \
    --video_num_steps 10 \
    --video_fps 5

echo ""
echo "Test 3 completed."
echo "  Video saved to outputs/test_progressive_both/progressive_video/"
echo "  PLY files saved to outputs/test_progressive_both/progressive_ply/"

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo ""
echo "View PLY files with:"
echo "  - CloudCompare"
echo "  - MeshLab"
echo "  - Open3D viewer"
echo "  - Blender"
