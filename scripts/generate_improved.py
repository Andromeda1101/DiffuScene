#!/usr/bin/env python
"""
改进的基线生成脚本：支持碰撞检测、可视化和碰撞分离
"""

import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path

# Add path
sys.path.insert(0, '/home/ubuntu/myvdb/DiffuScene')

from scene_synthesis.datasets import get_dataset
from scene_synthesis.networks import build_network
from scene_synthesis.losses import StrictConstraintLoss
import open3d as o3d
from utils_vis import get_textured_objects, render_to_file
import matplotlib.pyplot as plt


def compute_collision_loss_from_bbox_params(bbox_params_t, classes, margin=0.0):
    """
    计算碰撞损失（使用 StrictConstraintLoss）
    
    Args:
        bbox_params_t: 张量 [N, 7] (tx, ty, tz, size_x, size_y, size_z, angle)
        classes: 类别列表
        margin: 碰撞检测的边距
    
    Returns:
        dict: 包含碰撞对、穿透深度等信息
    """
    device = bbox_params_t.device
    constraint_loss_fn = StrictConstraintLoss(
        objects_config=None,
        class_index={c: i for i, c in enumerate(set(classes))},
        weights=[1.0] * len(set(classes))
    )
    
    # 确保输入格式正确
    with torch.no_grad():
        loss_dict = constraint_loss_fn(
            bbox_params_t.unsqueeze(0),  # [1, N, 7]
            torch.tensor([classes], device=device, dtype=torch.long).unsqueeze(0)
        )
    
    return loss_dict


def resolve_collisions(bbox_params, classes, max_iterations=5, push_factor=0.1, margin=0.01):
    """
    使用迭代推离算法分离碰撞的物体
    
    Args:
        bbox_params: [N, 7] 张量
        classes: 类别列表
        max_iterations: 最大迭代次数
        push_factor: 推离因子（每次推离的距离倍数）
        margin: 碰撞检测边距
    
    Returns:
        tuple: (分离后的 bbox_params, 分离统计)
    """
    device = bbox_params.device
    bbox_params = bbox_params.clone()
    N = bbox_params.shape[0]
    
    stats = {
        'initial_collisions': 0,
        'final_collisions': 0,
        'iterations': 0,
        'objects_moved': 0,
        'total_movement': 0.0
    }
    
    # 计算初始碰撞
    def get_collisions():
        collisions = []
        for i in range(N):
            for j in range(i + 1, N):
                # 提取参数
                pos_i = bbox_params[i, :3]
                size_i = bbox_params[i, 3:6]
                pos_j = bbox_params[j, :3]
                size_j = bbox_params[j, 3:6]
                
                # AABB 碰撞检测
                dist = torch.abs(pos_i - pos_j)
                min_dist = (size_i + size_j) / 2 + margin
                
                if torch.all(dist < min_dist):
                    collisions.append((i, j, pos_i, pos_j, dist, min_dist))
        
        return collisions
    
    collisions = get_collisions()
    stats['initial_collisions'] = len(collisions)
    
    # 迭代分离
    for iteration in range(max_iterations):
        if not collisions:
            break
        
        moved_objects = set()
        
        for i, j, pos_i, pos_j, dist, min_dist in collisions:
            # 计算分离向量
            delta = pos_i - pos_j
            delta_norm = torch.norm(delta) + 1e-6
            
            # 需要的分离距离
            needed_separation = min_dist - dist
            push_direction = delta / delta_norm
            
            # 分离两个物体
            push_amount = needed_separation * push_factor / 2
            bbox_params[i, :3] += push_direction * push_amount
            bbox_params[j, :3] -= push_direction * push_amount
            
            moved_objects.add(i)
            moved_objects.add(j)
            stats['total_movement'] += (push_amount * 2).item()
        
        stats['objects_moved'] = len(moved_objects)
        stats['iterations'] += 1
        
        # 重新计算碰撞
        collisions = get_collisions()
    
    stats['final_collisions'] = len(collisions)
    
    return bbox_params, stats


def create_bbox_wireframe(center, size, angle=0.0, color=None):
    """
    创建碰撞箱的线框可视化
    
    Args:
        center: [3] 中心位置
        size: [3] 尺寸
        angle: 绕 Y 轴旋转角度（弧度）
        color: [3] RGB 颜色 (0-1)
    
    Returns:
        o3d.geometry.LineSet: 线框几何体
    """
    if color is None:
        color = [1.0, 0.0, 0.0]
    
    # 创建单位立方体顶点 (-0.5 到 0.5)
    vertices = np.array([
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ], dtype=np.float32)
    
    # 缩放
    vertices = vertices * size.cpu().numpy()
    
    # 旋转 (绕 Y 轴)
    if angle != 0.0:
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        rot_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        vertices = vertices @ rot_matrix.T
    
    # 平移
    vertices = vertices + center.cpu().numpy()
    
    # 定义 12 条边 (立方体有 12 条边)
    edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7],  # 竖边
    ])
    
    # 创建 LineSet
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)
    line_set.lines = o3d.utility.Vector2iVector(edges)
    
    # 设置颜色
    colors = np.tile(np.array(color), (len(edges), 1))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    
    return line_set


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    print(f"Loading model from {args.model_path}")
    config_file = os.path.join(
        args.model_path,
        f'model_config.yaml'
    )
    
    # 获取配置和数据集
    import yaml
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # 构建网络
    network = build_network(
        config['network_type'],
        config.get('network_kwargs', {})
    )
    
    # 加载权重
    model_path = os.path.join(args.model_path, f'model_{args.model_epoch:d}')
    checkpoint = torch.load(f"{model_path}.pt", map_location=device)
    network.load_state_dict(checkpoint)
    network = network.to(device)
    network.eval()
    
    print(f"Model loaded from {model_path}")
    
    # 生成场景
    num_scenes = args.num_scenes
    
    collision_stats_all = []
    resolution_stats_all = []
    
    for scene_idx in range(num_scenes):
        print(f"\n{'='*60}")
        print(f"Generating scene {scene_idx}...")
        print(f"{'='*60}")
        
        with torch.no_grad():
            # 生成布局
            samples = network.sample(
                num_samples=1,
                num_furniture=None,
                space_utilization=None
            )
        
        # 提取 bbox_params
        bbox_params = samples['bbox_params_t'].squeeze(0)  # [N, 7]
        classes = samples['class_labels']
        
        print(f"Generated {len(bbox_params)} objects")
        
        # 计算碰撞损失
        print("Computing collision loss...")
        collision_loss_dict = compute_collision_loss_from_bbox_params(
            bbox_params, classes
        )
        
        collision_stats = {
            'scene_idx': scene_idx,
            'num_objects': len(bbox_params),
            'collision_loss': collision_loss_dict['collision_loss'].item(),
            'penetration_loss': collision_loss_dict['penetration_loss'].item(),
            'total_loss': collision_loss_dict['total_loss'].item(),
        }
        
        if 'collision_pairs' in collision_loss_dict:
            collision_pairs = collision_loss_dict['collision_pairs']
            collision_stats['num_collisions'] = len(collision_pairs)
            collision_stats['collision_pairs'] = collision_pairs
        else:
            collision_stats['num_collisions'] = 0
            collision_stats['collision_pairs'] = []
        
        print(f"Collision loss: {collision_stats['collision_loss']:.4f}")
        print(f"Penetration loss: {collision_stats['penetration_loss']:.4f}")
        print(f"Total collision loss: {collision_stats['total_loss']:.4f}")
        print(f"Collision pairs: {collision_stats['num_collisions']}")
        
        collision_stats_all.append(collision_stats)
        
        # 碰撞分离
        if args.resolve_collisions and collision_stats['num_collisions'] > 0:
            print(f"\nResolving {collision_stats['num_collisions']} collisions...")
            bbox_params_resolved, resolution_stats = resolve_collisions(
                bbox_params, classes,
                max_iterations=args.max_iterations,
                push_factor=args.push_factor
            )
            
            print(f"Resolution stats:")
            print(f"  Initial collisions: {resolution_stats['initial_collisions']}")
            print(f"  Final collisions: {resolution_stats['final_collisions']}")
            print(f"  Iterations: {resolution_stats['iterations']}")
            print(f"  Objects moved: {resolution_stats['objects_moved']}")
            print(f"  Total movement: {resolution_stats['total_movement']:.4f}")
            
            resolution_stats['scene_idx'] = scene_idx
            resolution_stats_all.append(resolution_stats)
            
            # 验证分离结果
            collision_loss_dict_after = compute_collision_loss_from_bbox_params(
                bbox_params_resolved, classes
            )
            print(f"After resolution - Total loss: {collision_loss_dict_after['total_loss'].item():.4f}")
            
            bbox_params = bbox_params_resolved
        
        # 生成 PLY 文件
        print("\nGenerating PLY files...")
        
        # 获取 3D 模型
        objects_dict = get_textured_objects(
            None, bbox_params, classes,
            keep_empty=True,
            no_texture=args.no_texture
        )
        
        # 合并网格
        meshes_to_merge = []
        for obj_mesh in objects_dict.values():
            if obj_mesh is not None:
                meshes_to_merge.append(obj_mesh)
        
        # 添加地板
        room_layout = samples.get('room_layout', torch.tensor([[0, 0], [10, 10]]))
        floor_mesh = create_floor_mesh(room_layout)
        if floor_mesh is not None:
            meshes_to_merge.append(floor_mesh)
        
        # 合并
        if meshes_to_merge:
            combined_mesh = o3d.geometry.TriangleMesh()
            for mesh in meshes_to_merge:
                combined_mesh += mesh
        
        furniture_ply = output_dir / f"scene_{scene_idx:03d}_furniture.ply"
        o3d.io.write_triangle_mesh(str(furniture_ply), combined_mesh)
        print(f"Saved furniture PLY: {furniture_ply}")
        
        # 创建碰撞箱可视化
        print("Creating collision box visualization...")
        
        line_sets = []
        for i, (bbox, cls) in enumerate(zip(bbox_params, classes)):
            # 检查是否有碰撞
            has_collision = False
            for pair in collision_stats.get('collision_pairs', []):
                if pair.get('i') == i or pair.get('j') == i:
                    has_collision = True
                    break
            
            color = [1.0, 0.0, 0.0] if has_collision else [0.0, 1.0, 0.0]
            
            line_set = create_bbox_wireframe(
                bbox[:3],           # 位置
                bbox[3:6],           # 尺寸
                bbox[6].item(),      # 旋转角度
                color=color
            )
            line_sets.append(line_set)
        
        # 合并所有线框
        combined_lines = o3d.geometry.LineSet()
        for ls in line_sets:
            combined_lines += ls
        
        collision_boxes_ply = output_dir / f"scene_{scene_idx:03d}_collision_boxes.ply"
        o3d.io.write_triangle_mesh(str(collision_boxes_ply), combined_lines)
        print(f"Saved collision boxes PLY: {collision_boxes_ply}")
        
        # 可选：生成渲染图像
        if args.render:
            render_path = output_dir / f"scene_{scene_idx:03d}_render.png"
            print(f"Rendering to {render_path}...")
            try:
                render_to_file(
                    combined_mesh,
                    output_path=str(render_path),
                    viewpoint=[0, 45, 45]
                )
                print(f"Saved render: {render_path}")
            except Exception as e:
                print(f"Rendering failed: {e}")
    
    # 总结统计
    print(f"\n{'='*60}")
    print("Summary Statistics")
    print(f"{'='*60}")
    
    total_scenes = len(collision_stats_all)
    scenes_with_collision = sum(1 for s in collision_stats_all if s['num_collisions'] > 0)
    total_collisions = sum(s['num_collisions'] for s in collision_stats_all)
    avg_collision_loss = np.mean([s['collision_loss'] for s in collision_stats_all])
    
    print(f"Total scenes: {total_scenes}")
    print(f"Scenes with collision: {scenes_with_collision} ({100*scenes_with_collision/total_scenes:.1f}%)")
    print(f"Total collision pairs: {total_collisions}")
    print(f"Average collision loss: {avg_collision_loss:.4f}")
    
    if resolution_stats_all:
        print(f"\nCollision Resolution Stats:")
        for stats in resolution_stats_all:
            print(f"  Scene {stats['scene_idx']}: {stats['initial_collisions']} -> {stats['final_collisions']} collisions")
    
    # 保存统计结果
    results_file = output_dir / "generation_report.txt"
    with open(results_file, 'w') as f:
        f.write(f"Generation Report\n")
        f.write(f"{'='*60}\n")
        f.write(f"Total scenes: {total_scenes}\n")
        f.write(f"Scenes with collision: {scenes_with_collision} ({100*scenes_with_collision/total_scenes:.1f}%)\n")
        f.write(f"Total collision pairs: {total_collisions}\n")
        f.write(f"Average collision loss: {avg_collision_loss:.4f}\n")
        f.write(f"\n")
        
        for stats in collision_stats_all:
            f.write(f"Scene {stats['scene_idx']}:\n")
            f.write(f"  Objects: {stats['num_objects']}\n")
            f.write(f"  Collision pairs: {stats['num_collisions']}\n")
            f.write(f"  Collision loss: {stats['collision_loss']:.4f}\n")
            f.write(f"  Penetration loss: {stats['penetration_loss']:.4f}\n")
            f.write(f"  Total loss: {stats['total_loss']:.4f}\n")
            if resolution_stats_all and any(s['scene_idx'] == stats['scene_idx'] for s in resolution_stats_all):
                res = next(s for s in resolution_stats_all if s['scene_idx'] == stats['scene_idx'])
                f.write(f"  Resolution:\n")
                f.write(f"    Initial collisions: {res['initial_collisions']}\n")
                f.write(f"    Final collisions: {res['final_collisions']}\n")
            f.write(f"\n")
    
    print(f"\nReport saved to {results_file}")


def create_floor_mesh(room_layout):
    """创建地板网格"""
    try:
        min_x, min_y = room_layout[0]
        max_x, max_y = room_layout[1]
        
        vertices = np.array([
            [min_x, -0.01, min_y],
            [max_x, -0.01, min_y],
            [max_x, -0.01, max_y],
            [min_x, -0.01, max_y],
        ])
        
        triangles = np.array([
            [0, 1, 2],
            [0, 2, 3],
        ])
        
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.compute_vertex_normals()
        
        return mesh
    except Exception as e:
        print(f"Floor mesh creation failed: {e}")
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate scenes with collision analysis')
    parser.add_argument('--model-path', default='/home/ubuntu/myvdb/DiffuScene/run/diffusion_bedrooms_instancond_lat32_v/model_30000',
                       help='Path to model')
    parser.add_argument('--model-epoch', type=int, default=30000, help='Model epoch')
    parser.add_argument('--output-dir', default='/home/ubuntu/myvdb/DiffuScene/outputs/baseline_improved',
                       help='Output directory')
    parser.add_argument('--num-scenes', type=int, default=3, help='Number of scenes to generate')
    parser.add_argument('--no-texture', action='store_true', help='Disable texture rendering')
    parser.add_argument('--render', action='store_true', help='Generate renders')
    parser.add_argument('--resolve-collisions', action='store_true', help='Resolve collisions')
    parser.add_argument('--max-iterations', type=int, default=5, help='Max iterations for collision resolution')
    parser.add_argument('--push-factor', type=float, default=0.1, help='Push factor for collision resolution')
    
    args = parser.parse_args()
    main(args)
