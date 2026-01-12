#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用预训练的无条件模型生成场景并导出 PLY
这个脚本用于验证生成和导出流程
"""

import argparse
import os
import sys
import numpy as np
import torch
import yaml

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)
sys.path.insert(0, script_dir)

from scene_synthesis.datasets import get_raw_dataset, filter_function
from scene_synthesis.datasets.threed_front_dataset import dataset_encoding_factory
from scene_synthesis.networks import build_network
from scene_synthesis.utils import get_textured_objects
import utils as script_utils


def main():
    parser = argparse.ArgumentParser(description="Generate scenes and export PLY")
    parser.add_argument("--config", default="../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml", help="Path to config file")
    parser.add_argument("--weight_file", default="../pretrained_diffusion/bedrooms_uncond/model_30000", help="Path to model weights")
    parser.add_argument("--output_dir", default="../outputs/density_test", help="Output directory")
    parser.add_argument("--num_scenes", type=int, default=3, help="Number of scenes to generate")
    parser.add_argument("--no_texture", action="store_true", help="Generate without textures")
    args = parser.parse_args()
    
    # 更改到 scripts 目录确保相对路径正确
    os.chdir(script_dir)
    
    # 加载配置
    print(f"Loading config from {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 修正配置中的路径
    for key in ["dataset_directory", "annotation_file", "path_to_invalid_scene_ids", "path_to_invalid_bbox_jids"]:
        if key in config["data"]:
            path = config["data"][key]
            if not path.startswith("/"):
                config["data"][key] = os.path.join(project_root, path)
    
    # 修正 diffusion_kwargs 中的 train_stats_file 路径
    if "diffusion_kwargs" in config["network"] and "train_stats_file" in config["network"]["diffusion_kwargs"]:
        path = config["network"]["diffusion_kwargs"]["train_stats_file"]
        if not path.startswith("/"):
            config["network"]["diffusion_kwargs"]["train_stats_file"] = os.path.join(project_root, path)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据集（用于获取房间布局和类别标签）
    print("Loading dataset...")
    filter_fn = filter_function(config["data"], config["validation"].get("splits", ["test"]))
    raw_dataset = get_raw_dataset(config["data"], filter_fn, split=["test"])
    print(f"Raw dataset size: {len(raw_dataset)}")
    
    # 创建编码数据集（用于后处理）
    dataset = dataset_encoding_factory(
        config["data"]["encoding_type"],
        raw_dataset,
        augmentations=None,
        box_ordering=None
    )
    classes = np.array(dataset.class_labels)
    print(f"Class labels: {classes}")
    
    # 构建网络
    print("Building network...")
    network, _, _ = build_network(
        input_dims=config["network"]["point_dim"],
        n_classes=len(classes),
        config=config,
        weight_file=args.weight_file,
        device=device
    )
    network = network.to(device)
    network.eval()
    print("Network loaded successfully")
    
    # 加载 3D 模型库
    print("Loading 3D furniture models...")
    from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
    path_to_3d_models = os.path.join(project_root, "3d_front_processed/threed_future_model_bedroom.pkl")
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(path_to_3d_models)
    
    # 修正模型路径
    model_base_dir = os.path.join(project_root, "dataset/3D-FUTURE-model")
    for obj in objects_dataset.objects:
        obj.path_to_models = model_base_dir
    print(f"Loaded {len(objects_dataset)} 3D models")
    
    # 生成场景
    print(f"\n=== Generating {args.num_scenes} scenes ===")
    
    for i in range(args.num_scenes):
        print(f"\n--- Scene {i+1}/{args.num_scenes} ---")
        
        # 获取房间布局
        scene_idx = i % len(raw_dataset)
        scene = raw_dataset[scene_idx]
        
        # 准备房间 mask
        room_mask = torch.from_numpy(scene.room_mask[:, :, 0:1].transpose(2, 0, 1))
        room_mask = room_mask[None, :, :, :].float().to(device)
        
        # 生成布局
        with torch.no_grad():
            bbox_params = network.generate_layout(
                room_mask=room_mask,
                num_points=config["network"]["sample_num_points"],
                point_dim=config["network"]["point_dim"],
                device=device,
                clip_denoised=True,
                batch_seeds=torch.arange(i, i+1),
                keep_empty=True,  # 保留所有生成的家具（不按 objectness 过滤）
            )
        
        # 后处理
        boxes = dataset.post_process(bbox_params)
        
        # 转换为 numpy
        for k in boxes.keys():
            if isinstance(boxes[k], torch.Tensor):
                boxes[k] = boxes[k].cpu().numpy()
        
        # 确保 sizes 为正
        if "sizes" in boxes:
            boxes["sizes"] = np.abs(boxes["sizes"])
        
        # 构造 bbox_params_t - 需要保持 batch 维度 [1, N, features]
        bbox_params_t = np.concatenate([
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ], axis=-1)
        
        # 如果没有 batch 维度，添加它
        if len(bbox_params_t.shape) == 2:
            bbox_params_t = bbox_params_t[np.newaxis, ...]
        
        num_furniture = bbox_params_t.shape[1]
        print(f"  Generated {num_furniture} furniture items")
        
        # 获取渲染对象
        try:
            _, trimesh_meshes, _ = get_textured_objects(
                bbox_params_t, objects_dataset, classes,
                diffusion=True, no_texture=args.no_texture
            )
            
            # 生成地板
            _, tr_floor = script_utils.get_floor_plan_white(scene)
            
            # 合并网格
            all_meshes = list(trimesh_meshes) if trimesh_meshes else []
            all_meshes.append(tr_floor)
            
            if all_meshes:
                merged = script_utils.merge_meshes(all_meshes)
                
                # 保存 PLY - Open3D mesh 使用 write_triangle_mesh
                import open3d as o3d
                ply_path = os.path.join(args.output_dir, f"scene_{i:03d}.ply")
                o3d.io.write_triangle_mesh(ply_path, merged)
                
                vertices = np.asarray(merged.vertices)
                faces = np.asarray(merged.triangles)
                print(f"  ✓ PLY saved: {ply_path}")
                print(f"    Vertices: {len(vertices)}, Faces: {len(faces)}")
                print(f"    BBox: X[{vertices[:,0].min():.2f},{vertices[:,0].max():.2f}] "
                      f"Y[{vertices[:,1].min():.2f},{vertices[:,1].max():.2f}] "
                      f"Z[{vertices[:,2].min():.2f},{vertices[:,2].max():.2f}]")
            else:
                print(f"  ✗ No meshes to export")
                
        except Exception as e:
            print(f"  ✗ Error generating meshes: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n=== Generation Complete ===")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
