#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 PLY 时添加碰撞箱可视化，并计算碰撞损失
分析穿模现象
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
from scene_synthesis.datasets.threed_front_dataset import dataset_encoding_factory
from scene_synthesis.networks import build_network
from scene_synthesis.networks.constraint_loss import StrictConstraintLoss
from scene_synthesis.utils import get_textured_objects
import utils as script_utils


def create_bbox_wireframe(center, size, angle=0.0, color=[1, 0, 0]):
    """
    创建碰撞箱的空心框
    center: [x, y, z]
    size: [width, height, depth] (full dimensions)
    angle: 绕 Y 轴的旋转角度（弧度）
    color: [R, G, B]
    """
    # 半尺寸
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    
    # 旋转前的顶点（相对于中心）
    vertices_local = np.array([
        [-hx, -hy, -hz],  # 0
        [hx, -hy, -hz],   # 1
        [hx, hy, -hz],    # 2
        [-hx, hy, -hz],   # 3
        [-hx, -hy, hz],   # 4
        [hx, -hy, hz],    # 5
        [hx, hy, hz],     # 6
        [-hx, hy, hz],    # 7
    ])
    
    # 应用旋转（绕Y轴）
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rot_matrix = np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a]
    ])
    vertices_rotated = vertices_local @ rot_matrix.T
    
    # 应用平移
    vertices = vertices_rotated + center
    
    # 边线连接
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 竖边
    ]
    
    # 创建 Open3D LineSet
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)
    line_set.lines = o3d.utility.Vector2iVector(edges)
    line_set.colors = o3d.utility.Vector3dVector(np.tile(color, (len(edges), 1)))
    
    return line_set


def compute_collision_loss_from_bbox_params(bbox_params_t, classes, margin=0.0):
    """
    从 bbox_params_t 计算碰撞损失
    bbox_params_t: [B, N, features] 其中 features = [class_labels(C-2), trans(3), size(3), angle(1或2)]
    classes: 类别标签数组
    返回: 碰撞对的列表及其损失
    """
    # 处理维度
    if len(bbox_params_t.shape) == 2:
        bbox_params_t = bbox_params_t[np.newaxis, ...]  # [1, N, features]
    
    B, N = bbox_params_t.shape[0], bbox_params_t.shape[1]
    C = len(classes)  # 总类别数（包括 start/end）
    C_bbox = C - 2    # bbox_params 中的特征数（不包括 start/end）
    
    # 提取数据
    trans_indices = C_bbox
    size_indices = C_bbox + 3
    angle_indices = C_bbox + 6
    
    translations = torch.from_numpy(bbox_params_t[:, :, trans_indices:trans_indices+3]).float()
    sizes = torch.from_numpy(bbox_params_t[:, :, size_indices:size_indices+3]).float()
    
    # 处理角度
    if bbox_params_t.shape[2] > angle_indices + 2:
        angles = torch.from_numpy(bbox_params_t[:, :, angle_indices:angle_indices+2]).float()
    else:
        # 如果只有一个角度值，转换为 cos/sin 形式
        angles_raw = torch.from_numpy(bbox_params_t[:, :, angle_indices:angle_indices+1]).float()
        cos_a = torch.cos(angles_raw)
        sin_a = torch.sin(angles_raw)
        angles = torch.cat([cos_a, sin_a], dim=-1)
    
    # 去除 start/end tokens
    valid_mask = torch.ones(B, N)
    for i in range(N):
        class_idx = bbox_params_t[0, i, :C_bbox].argmax(-1)
        if classes[class_idx] in ["start", "end"]:
            valid_mask[0, i] = 0
    
    # 创建损失函数
    constraint_loss_fn = StrictConstraintLoss(
        bed_indices=[8, 15],  # double_bed, single_bed 的索引
        margin=margin,
        collision_weight=1.0,
        penetration_weight=1.0,
        bed_shrink=0.0
    )
    
    # 转换为张量
    translations = translations.float()
    sizes = sizes.abs().float()
    angles = angles.float()
    valid_mask = valid_mask.float()
    
    # 计算损失
    total_loss, loss_dict = constraint_loss_fn(translations, sizes, angles, valid_mask=valid_mask)
    
    # 计算所有碰撞对
    collision_pairs = []
    B, N = translations.shape[0], translations.shape[1]
    
    for b in range(B):
        for i in range(N):
            if valid_mask[b, i] < 0.5:
                continue
            for j in range(i + 1, N):
                if valid_mask[b, j] < 0.5:
                    continue
                
                # 简单 AABB 碰撞检测（不考虑旋转）
                trans_i = translations[b, i].numpy()
                size_i = sizes[b, i].numpy()
                trans_j = translations[b, j].numpy()
                size_j = sizes[b, j].numpy()
                
                # 检查是否碰撞
                collision = True
                penetration_depth = float('inf')
                for axis in range(3):
                    min_i = trans_i[axis] - size_i[axis] / 2
                    max_i = trans_i[axis] + size_i[axis] / 2
                    min_j = trans_j[axis] - size_j[axis] / 2
                    max_j = trans_j[axis] + size_j[axis] / 2
                    
                    gap = max(min_i, min_j) - min(max_i, max_j)
                    if gap > margin:
                        collision = False
                        break
                    
                    overlap = min(max_i, max_j) - max(min_i, min_j)
                    penetration_depth = min(penetration_depth, overlap)
                
                if collision:
                    class_i = classes[bbox_params_t[b, i, :C_bbox].argmax(-1)]
                    class_j = classes[bbox_params_t[b, j, :C_bbox].argmax(-1)]
                    collision_pairs.append({
                        'i': i,
                        'j': j,
                        'class_i': class_i,
                        'class_j': class_j,
                        'penetration': penetration_depth
                    })
    
    return {
        'total_loss': total_loss.item(),
        'collision_loss': loss_dict['collision'].item(),
        'penetration_loss': loss_dict['penetration'].item(),
        'collision_pairs': collision_pairs,
        'num_collisions': len(collision_pairs)
    }


def main():
    parser = argparse.ArgumentParser(description="Generate scenes with collision box visualization and analysis")
    parser.add_argument("--config", default="../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml", help="Path to config file")
    parser.add_argument("--weight_file", default="../pretrained_diffusion/bedrooms_uncond/model_30000", help="Path to model weights")
    parser.add_argument("--output_dir", default="../outputs/collision_analysis", help="Output directory")
    parser.add_argument("--num_scenes", type=int, default=3, help="Number of scenes to generate")
    parser.add_argument("--no_texture", action="store_true", help="Generate without textures")
    args = parser.parse_args()
    
    # 更改到 scripts 目录
    os.chdir(script_dir)
    
    # 加载配置
    print(f"Loading config from {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 修正路径
    for key in ["dataset_directory", "annotation_file", "path_to_invalid_scene_ids", "path_to_invalid_bbox_jids"]:
        if key in config["data"]:
            path = config["data"][key]
            if not path.startswith("/"):
                config["data"][key] = os.path.join(project_root, path)
    if "diffusion_kwargs" in config["network"] and "train_stats_file" in config["network"]["diffusion_kwargs"]:
        path = config["network"]["diffusion_kwargs"]["train_stats_file"]
        if not path.startswith("/"):
            config["network"]["diffusion_kwargs"]["train_stats_file"] = os.path.join(project_root, path)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据集
    print("Loading dataset...")
    filter_fn = filter_function(config["data"], config["validation"].get("splits", ["test"]))
    raw_dataset = get_raw_dataset(config["data"], filter_fn, split=["test"])
    print(f"Raw dataset size: {len(raw_dataset)}")
    
    # 创建编码数据集
    dataset = dataset_encoding_factory(
        config["data"]["encoding_type"],
        raw_dataset,
        augmentations=None,
        box_ordering=None
    )
    classes = np.array(dataset.class_labels)
    print(f"Class labels: {classes[:5]}...")
    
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
    print(f"\n=== Generating {args.num_scenes} scenes with collision analysis ===")
    
    collision_stats = {
        'total_scenes': 0,
        'scenes_with_collision': 0,
        'total_collision_pairs': 0,
        'avg_penetration': 0,
        'scene_details': []
    }
    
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
                keep_empty=True,
            )
        
        # 后处理
        boxes = dataset.post_process(bbox_params)
        
        # 转换为 numpy
        for k in boxes.keys():
            if isinstance(boxes[k], torch.Tensor):
                boxes[k] = boxes[k].cpu().numpy()
        
        if "sizes" in boxes:
            boxes["sizes"] = np.abs(boxes["sizes"])
        
        # 构造 bbox_params_t [1, N, features]
        bbox_params_t = np.concatenate([
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ], axis=-1)
        
        if len(bbox_params_t.shape) == 2:
            bbox_params_t = bbox_params_t[np.newaxis, ...]
        
        num_furniture = bbox_params_t.shape[1]
        print(f"  Generated {num_furniture} furniture items")
        
        # 计算碰撞损失
        print("  Analyzing collisions...")
        collision_analysis = compute_collision_loss_from_bbox_params(bbox_params_t, classes, margin=0.0)
        
        print(f"  Collision Loss: {collision_analysis['collision_loss']:.6f}")
        print(f"  Penetration Loss: {collision_analysis['penetration_loss']:.6f}")
        print(f"  Total Loss: {collision_analysis['total_loss']:.6f}")
        print(f"  Number of collision pairs: {collision_analysis['num_collisions']}")
        
        if collision_analysis['num_collisions'] > 0:
            print("  Collision details:")
            penetrations = []
            for pair in collision_analysis['collision_pairs']:
                print(f"    - {pair['class_i']} ({pair['i']}) <-> {pair['class_j']} ({pair['j']}): "
                      f"penetration = {pair['penetration']:.4f}")
                penetrations.append(pair['penetration'])
            print(f"  Average penetration: {np.mean(penetrations):.4f}, "
                  f"Max: {np.max(penetrations):.4f}")
        
        # 获取渲染对象
        try:
            _, trimesh_meshes, _ = get_textured_objects(
                bbox_params_t, objects_dataset, classes,
                diffusion=True, no_texture=args.no_texture
            )
            
            # 生成地板
            _, tr_floor = script_utils.get_floor_plan_white(scene)
            
            # 合并网格
            all_meshes = [tr_floor]
            all_meshes.extend(trimesh_meshes if trimesh_meshes else [])
            
            # 添加碰撞箱
            collision_boxes = []
            C = len(classes)
            C_bbox = C - 2
            
            trans_indices = C_bbox
            size_indices = C_bbox + 3
            angle_indices = C_bbox + 6
            
            for obj_idx in range(num_furniture):
                class_idx = bbox_params_t[0, obj_idx, :C_bbox].argmax(-1)
                class_name = classes[class_idx]
                
                # 跳过 start/end
                if class_name in ["start", "end"]:
                    continue
                
                center = bbox_params_t[0, obj_idx, trans_indices:trans_indices+3]
                size = bbox_params_t[0, obj_idx, size_indices:size_indices+3]
                
                # 角度
                if bbox_params_t.shape[2] > angle_indices + 1:
                    angle_data = bbox_params_t[0, obj_idx, angle_indices:angle_indices+2]
                    angle = np.arctan2(angle_data[1], angle_data[0])
                else:
                    angle = bbox_params_t[0, obj_idx, angle_indices]
                
                # 确定颜色：碰撞用红色，无碰撞用绿色
                is_colliding = any(p['i'] == obj_idx or p['j'] == obj_idx 
                                  for p in collision_analysis['collision_pairs'])
                color = [1, 0, 0] if is_colliding else [0, 1, 0]
                
                bbox_mesh = create_bbox_wireframe(center, size, angle, color)
                collision_boxes.append(bbox_mesh)
            
            # 合并所有网格
            merged = script_utils.merge_meshes(all_meshes)
            
            # 保存 PLY 文件
            ply_path = os.path.join(args.output_dir, f"scene_{i:03d}_furniture.ply")
            o3d.io.write_triangle_mesh(ply_path, merged)
            print(f"  ✓ Furniture PLY: {ply_path}")
            
            # 保存碰撞箱（单独文件）
            if collision_boxes:
                combined_lines = o3d.geometry.LineSet()
                all_points = []
                all_lines = []
                point_offset = 0
                
                for line_set in collision_boxes:
                    current_points = np.asarray(line_set.points)
                    current_lines = np.asarray(line_set.lines) + point_offset
                    
                    all_points.append(current_points)
                    all_lines.append(current_lines)
                    point_offset += len(current_points)
                
                combined_lines.points = o3d.utility.Vector3dVector(np.vstack(all_points))
                combined_lines.lines = o3d.utility.Vector2iVector(np.vstack(all_lines))
                
                # 创建颜色数组
                colors = []
                for line_set in collision_boxes:
                    colors.extend(np.asarray(line_set.colors))
                combined_lines.colors = o3d.utility.Vector3dVector(colors)
                
                bbox_ply = os.path.join(args.output_dir, f"scene_{i:03d}_collision_boxes.ply")
                o3d.io.write_line_set(bbox_ply, combined_lines)
                print(f"  ✓ Collision boxes: {bbox_ply}")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
        
        # 统计
        collision_stats['total_scenes'] += 1
        if collision_analysis['num_collisions'] > 0:
            collision_stats['scenes_with_collision'] += 1
            collision_stats['total_collision_pairs'] += collision_analysis['num_collisions']
        collision_stats['scene_details'].append(collision_analysis)
    
    # 打印总结
    print("\n" + "=" * 60)
    print("COLLISION ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"Total scenes: {collision_stats['total_scenes']}")
    print(f"Scenes with collision: {collision_stats['scenes_with_collision']} "
          f"({100*collision_stats['scenes_with_collision']/collision_stats['total_scenes']:.1f}%)")
    print(f"Total collision pairs: {collision_stats['total_collision_pairs']}")
    if collision_stats['total_collision_pairs'] > 0:
        avg_penetration = np.mean([p['penetration'] 
                                  for scene in collision_stats['scene_details'] 
                                  for p in scene['collision_pairs']])
        print(f"Average penetration depth: {avg_penetration:.4f}")
    
    print(f"\nOutput directory: {args.output_dir}")


if __name__ == "__main__":
    main()
