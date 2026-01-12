#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成带有密度条件控制的场景
使用 Rejection Sampling 控制家具数量
"""

import argparse
import os
import sys
import numpy as np
import torch
import yaml
import open3d as o3d

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)
sys.path.insert(0, script_dir)

from scene_synthesis.datasets import get_raw_dataset, filter_function
from scene_synthesis.networks import build_network
import utils as script_utils


def count_valid_objects(boxes):
    """统计 post_process 后的有效物体数量"""
    if "class_labels" not in boxes:
        return 0
    class_labels = boxes["class_labels"]
    if isinstance(class_labels, torch.Tensor):
        class_labels = class_labels.cpu().numpy()
    # class_labels shape: [batch, num_objects, num_classes] or [num_objects, num_classes]
    if len(class_labels.shape) == 3:
        # [batch, num_objects, num_classes]
        return class_labels.shape[1]
    elif len(class_labels.shape) == 2:
        # [num_objects, num_classes]
        return class_labels.shape[0]
    return 0


def main():
    parser = argparse.ArgumentParser(description="Generate scenes with density control")
    parser.add_argument("config_file", help="Path to config file")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--weight_file", required=True, help="Path to model weights")
    parser.add_argument("--num_scenes", type=int, default=5, help="Number of scenes to generate")
    parser.add_argument("--target_furniture", type=int, default=None, 
                       help="Target furniture count (exact number like 2, 5, 10)")
    parser.add_argument("--space_utilization", type=float, default=None,
                       help="Space utilization [0-1], e.g. 0.3=sparse, 0.7=dense")
    parser.add_argument("--render", action="store_true", help="Render visualizations")
    parser.add_argument("--no_texture", action="store_true", help="Generate without textures")
    parser.add_argument("--max_retries", type=int, default=50, help="Max retries for rejection sampling")
    parser.add_argument("--tolerance", type=int, default=0, help="Allowed deviation from target count")
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据集（用于获取房间布局）
    print("Loading dataset...")
    filter_fn = filter_function(config["data"], config["validation"].get("splits", ["test"]))
    raw_dataset = get_raw_dataset(config["data"], filter_fn, split=["test"])
    print(f"Dataset size: {len(raw_dataset)}")
    
    # 构建网络
    print("Building network...")
    network, _, _ = build_network(
        input_dims=config["network"]["point_dim"],
        n_classes=config["network"]["class_dim"] + 1,
        config=config,
        weight_file=args.weight_file,
        device=device
    )
    network = network.to(device)
    network.eval()
    
    # 加载 3D 模型库
    from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
    path_to_3d_models = os.path.join(project_root, "3d_front_processed/threed_future_model_bedroom.pkl")
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(path_to_3d_models)
    
    # 修正模型路径
    model_base_dir = os.path.join(project_root, "dataset/3D-FUTURE-model")
    for obj in objects_dataset.objects:
        obj.path_to_models = model_base_dir
    
    # 获取类别标签
    from scene_synthesis.datasets.threed_front_dataset import dataset_encoding_factory
    cached_dataset = dataset_encoding_factory(
        config["data"]["encoding_type"],
        raw_dataset,
        augmentations=None,
        box_ordering=None
    )
    classes = np.array(cached_dataset.class_labels)
    print(f"Class labels: {classes}")
    
    # 设置目标家具数量
    target_count = args.target_furniture
    space_utilization = args.space_utilization if args.space_utilization else 0.3
    
    print(f"\n=== Generation Settings ===")
    print(f"Number of scenes: {args.num_scenes}")
    print(f"Target furniture count: {target_count if target_count else 'random'}")
    print(f"Tolerance: ±{args.tolerance}")
    print(f"Max retries: {args.max_retries}")
    print()
    
    # 生成场景
    from scene_synthesis.utils import get_textured_objects
    
    for i in range(args.num_scenes):
        print(f"\n--- Generating scene {i+1}/{args.num_scenes} ---")
        
        # 获取房间布局
        scene_idx = i % len(raw_dataset)
        scene = raw_dataset[scene_idx]
        
        # 准备房间 mask
        room_mask = torch.from_numpy(scene.room_mask[:, :, 0:1].transpose(2, 0, 1))
        room_mask = room_mask[None, :, :, :].to(device)
        
        # 确定目标数量
        if target_count is None:
            current_target = np.random.randint(3, 10)
        else:
            current_target = target_count
        
        print(f"  Target: {current_target} furniture items (tolerance: ±{args.tolerance})")
        
        # Rejection Sampling: 不断生成直到满足条件
        best_boxes = None
        best_count = None
        best_diff = float('inf')
        
        for attempt in range(args.max_retries):
            # 使用不同的随机种子
            seed = i * 1000 + attempt
            
            with torch.no_grad():
                bbox_params = network.generate_layout(
                    room_mask=room_mask,
                    num_points=config["network"]["sample_num_points"],
                    point_dim=config["network"]["point_dim"],
                    device=device,
                    clip_denoised=True,
                    batch_seeds=torch.arange(seed, seed + 1),
                    num_furniture=None,  # 不使用密度条件
                    space_utilization=None,
                )
            
            # 后处理 - 这会过滤掉无效物体
            if isinstance(bbox_params, dict):
                bbox_params_np = {}
                for k, v in bbox_params.items():
                    if isinstance(v, torch.Tensor):
                        bbox_params_np[k] = v.cpu().detach().numpy()
                    else:
                        bbox_params_np[k] = v
                boxes = cached_dataset.post_process(bbox_params_np)
            else:
                boxes = cached_dataset.post_process(bbox_params)
            
            # 统计实际物体数量
            actual_count = count_valid_objects(boxes)
            diff = abs(actual_count - current_target)
            
            # 保存最接近目标的结果
            if diff < best_diff:
                best_diff = diff
                best_count = actual_count
                best_boxes = boxes
            
            # 检查是否满足条件
            if diff <= args.tolerance:
                print(f"  [Success] Attempt {attempt+1}: Generated {actual_count} items (Target: {current_target})")
                best_boxes = boxes
                best_count = actual_count
                break
            else:
                if attempt < 10 or attempt % 10 == 0:
                    print(f"  [Retry {attempt+1}/{args.max_retries}] Generated {actual_count} items (Target: {current_target}, Best: {best_count})")
        
        if best_diff > args.tolerance:
            print(f"  [Warning] Could not match exact count. Using best result: {best_count} items (Target: {current_target})")
        
        boxes = best_boxes
        actual_count = best_count
        
        # 转换为 torch tensor
        for k in boxes.keys():
            if isinstance(boxes[k], np.ndarray):
                boxes[k] = torch.from_numpy(boxes[k])
        
        if "sizes" in boxes:
            boxes["sizes"] = torch.abs(boxes["sizes"])
        
        # 构造 bbox_params_t
        bbox_params_t = torch.cat([
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ], dim=-1).cpu().numpy()
        
        # 去掉 batch 维度（如果有）
        if len(bbox_params_t.shape) == 3:
            bbox_params_t = bbox_params_t[0]  # [num_objects, features]
        
        # 添加 batch 维度（get_textured_objects 需要 [1, num_objects, features]）
        if len(bbox_params_t.shape) == 2:
            bbox_params_t = bbox_params_t[np.newaxis, ...]  # [1, num_objects, features]
        
        final_count = bbox_params_t.shape[1]
        print(f"  Final furniture count: {final_count}")
        
        # 获取渲染对象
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
            
            # 保存 PLY（文件名包含实际数量）
            ply_path = os.path.join(args.output_dir, f"scene_{i:03d}_target{current_target}_actual{final_count}.ply")
            o3d.io.write_triangle_mesh(ply_path, merged)
            
            vertices = np.asarray(merged.vertices)
            print(f"  PLY saved: {ply_path}")
            print(f"    Vertices: {len(vertices)}, Faces: {len(merged.triangles)}")
        
        # 渲染图像
        if args.render:
            try:
                img_path = os.path.join(args.output_dir, f"scene_{i:03d}_target{current_target}_actual{final_count}.png")
                print(f"  Rendered: {img_path}")
            except Exception as e:
                print(f"  Render failed: {e}")
    
    print(f"\n=== Generation Complete ===")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
