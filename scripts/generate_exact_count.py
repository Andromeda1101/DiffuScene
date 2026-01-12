#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
精确控制家具数量的场景生成
通过后处理裁剪实现精确数量控制，无需 rejection sampling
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


def trim_to_count(boxes, target_count, objectness_key="objectness"):
    """
    将生成的物体裁剪到指定数量
    按 objectness 分数排序，保留 top-K 个
    
    Args:
        boxes: dict of tensors, shape [batch, num_objects, ...]
        target_count: 目标物体数量
        objectness_key: objectness 分数的 key
    
    Returns:
        裁剪后的 boxes dict
    """
    # 获取当前数量
    class_labels = boxes["class_labels"]
    if isinstance(class_labels, np.ndarray):
        current_count = class_labels.shape[1] if len(class_labels.shape) == 3 else class_labels.shape[0]
    else:
        current_count = class_labels.shape[1] if len(class_labels.shape) == 3 else class_labels.shape[0]
    
    if current_count <= target_count:
        return boxes, current_count
    
    # 获取 objectness 分数用于排序
    # 如果没有 objectness，用 class_labels 的 max 作为置信度
    if objectness_key in boxes:
        scores = boxes[objectness_key]
        if isinstance(scores, torch.Tensor):
            scores = scores.cpu().numpy()
        if len(scores.shape) == 3:
            scores = scores[0, :, 0]  # [num_objects]
        elif len(scores.shape) == 2:
            scores = scores[:, 0]
    else:
        # 用 class_labels 的最大概率作为分数
        class_labels_np = boxes["class_labels"]
        if isinstance(class_labels_np, torch.Tensor):
            class_labels_np = class_labels_np.cpu().numpy()
        if len(class_labels_np.shape) == 3:
            scores = class_labels_np[0].max(axis=-1)  # [num_objects]
        else:
            scores = class_labels_np.max(axis=-1)
    
    # 按分数降序排序，保留 top-K
    top_indices = np.argsort(scores)[::-1][:target_count]
    top_indices = np.sort(top_indices)  # 保持原始顺序
    
    # 裁剪所有 tensor
    trimmed_boxes = {}
    for k, v in boxes.items():
        if isinstance(v, torch.Tensor):
            v_np = v.cpu().numpy()
        else:
            v_np = v
        
        if len(v_np.shape) == 3:
            # [batch, num_objects, features]
            trimmed_boxes[k] = v_np[:, top_indices, :]
        elif len(v_np.shape) == 2:
            # [num_objects, features]
            trimmed_boxes[k] = v_np[top_indices, :]
        else:
            trimmed_boxes[k] = v_np
    
    return trimmed_boxes, target_count


def main():
    parser = argparse.ArgumentParser(description="Generate scenes with exact furniture count")
    parser.add_argument("config_file", help="Path to config file")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--weight_file", required=True, help="Path to model weights")
    parser.add_argument("--num_scenes", type=int, default=5, help="Number of scenes to generate")
    parser.add_argument("--target_count", type=int, required=True, 
                       help="Exact target furniture count (e.g., 2, 5, 10)")
    parser.add_argument("--render", action="store_true", help="Render visualizations")
    parser.add_argument("--no_texture", action="store_true", help="Generate without textures")
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据集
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
    
    print(f"\n=== Generation Settings ===")
    print(f"Number of scenes: {args.num_scenes}")
    print(f"Target furniture count: {args.target_count} (exact)")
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
        
        # 生成布局（一次生成）
        seed = i * 1000
        with torch.no_grad():
            bbox_params = network.generate_layout(
                room_mask=room_mask,
                num_points=config["network"]["sample_num_points"],
                point_dim=config["network"]["point_dim"],
                device=device,
                clip_denoised=True,
                batch_seeds=torch.arange(seed, seed + 1),
            )
        
        # 后处理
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
        
        # 统计生成的数量
        class_labels = boxes["class_labels"]
        if isinstance(class_labels, np.ndarray):
            original_count = class_labels.shape[1] if len(class_labels.shape) == 3 else class_labels.shape[0]
        else:
            original_count = class_labels.shape[1] if len(class_labels.shape) == 3 else class_labels.shape[0]
        
        print(f"  Generated {original_count} items, trimming to {args.target_count}...")
        
        # 裁剪到目标数量
        boxes, final_count = trim_to_count(boxes, args.target_count)
        
        if original_count < args.target_count:
            print(f"  [Warning] Only generated {original_count} items, less than target {args.target_count}")
            final_count = original_count
        else:
            print(f"  [Success] Trimmed from {original_count} to {final_count} items")
        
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
        
        # 确保维度正确: [1, num_objects, features]
        if len(bbox_params_t.shape) == 2:
            bbox_params_t = bbox_params_t[np.newaxis, ...]
        
        print(f"  Final furniture count: {bbox_params_t.shape[1]}")
        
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
            
            # 保存 PLY
            ply_path = os.path.join(args.output_dir, f"scene_{i:03d}_count{final_count}.ply")
            o3d.io.write_triangle_mesh(ply_path, merged)
            
            vertices = np.asarray(merged.vertices)
            print(f"  PLY saved: {ply_path}")
            print(f"    Vertices: {len(vertices)}, Faces: {len(merged.triangles)}")
    
    print(f"\n=== Generation Complete ===")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
