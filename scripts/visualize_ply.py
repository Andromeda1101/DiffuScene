#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
PLY文件可视化和分析工具

这个脚本提供了多种方式来查看和分析生成的PLY序列文件。
"""

import os
import sys
import argparse
import glob
import numpy as np

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("Warning: Open3D not installed. Install with: pip install open3d")


def visualize_single_ply(ply_path, use_point_cloud=False):
    """可视化单个PLY文件"""
    if not HAS_OPEN3D:
        print("Error: Open3D is required for visualization.")
        return
    
    print(f"Loading: {ply_path}")
    
    try:
        if use_point_cloud:
            # 作为点云加载
            geom = o3d.io.read_point_cloud(ply_path)
            print(f"  Points: {len(geom.points)}")
        else:
            # 作为网格加载
            geom = o3d.io.read_triangle_mesh(ply_path)
            print(f"  Vertices: {len(geom.vertices)}, Triangles: {len(geom.triangles)}")
            
            # 如果网格没有顶点颜色，添加默认颜色
            if not geom.has_vertex_colors():
                geom.paint_uniform_color([0.7, 0.7, 0.7])
            
            # 计算法线以获得更好的渲染效果
            geom.compute_vertex_normals()
        
        # 可视化
        o3d.visualization.draw_geometries(
            [geom],
            window_name=f"PLY Viewer - {os.path.basename(ply_path)}",
            width=1024,
            height=768
        )
        
    except Exception as e:
        print(f"Error loading PLY file: {e}")


def visualize_ply_sequence(ply_dir, delay=500, use_point_cloud=False):
    """可视化PLY序列（动画播放）"""
    if not HAS_OPEN3D:
        print("Error: Open3D is required for visualization.")
        return
    
    # 查找所有PLY文件并排序
    ply_files = sorted(glob.glob(os.path.join(ply_dir, "*.ply")))
    
    if not ply_files:
        print(f"No PLY files found in {ply_dir}")
        return
    
    print(f"Found {len(ply_files)} PLY files")
    print("Press 'Q' to quit, Space to pause/resume")
    
    # 创建可视化器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="PLY Sequence Viewer", width=1024, height=768)
    
    # 加载第一个文件
    if use_point_cloud:
        geom = o3d.io.read_point_cloud(ply_files[0])
    else:
        geom = o3d.io.read_triangle_mesh(ply_files[0])
        if not geom.has_vertex_colors():
            geom.paint_uniform_color([0.7, 0.7, 0.7])
        geom.compute_vertex_normals()
    
    vis.add_geometry(geom)
    
    # 设置相机
    view_control = vis.get_view_control()
    view_control.set_zoom(0.8)
    
    # 动画循环
    idx = 0
    paused = False
    
    while True:
        if not paused:
            # 加载当前帧
            current_file = ply_files[idx]
            
            if use_point_cloud:
                new_geom = o3d.io.read_point_cloud(current_file)
            else:
                new_geom = o3d.io.read_triangle_mesh(current_file)
                if not new_geom.has_vertex_colors():
                    new_geom.paint_uniform_color([0.7, 0.7, 0.7])
                new_geom.compute_vertex_normals()
            
            # 更新几何体
            geom.vertices = new_geom.vertices
            if hasattr(geom, 'triangles'):
                geom.triangles = new_geom.triangles
            if hasattr(new_geom, 'vertex_colors') and new_geom.has_vertex_colors():
                geom.vertex_colors = new_geom.vertex_colors
            if hasattr(new_geom, 'vertex_normals') and new_geom.has_vertex_normals():
                geom.vertex_normals = new_geom.vertex_normals
            
            vis.update_geometry(geom)
            
            print(f"\rFrame {idx+1}/{len(ply_files)}: {os.path.basename(current_file)}", end='', flush=True)
            
            idx = (idx + 1) % len(ply_files)
        
        # 更新窗口
        if not vis.poll_events():
            break
        vis.update_renderer()
        
        # 延迟
        import time
        time.sleep(delay / 1000.0)
    
    vis.destroy_window()
    print("\nVisualization closed.")


def analyze_ply_sequence(ply_dir):
    """分析PLY序列的统计信息"""
    ply_files = sorted(glob.glob(os.path.join(ply_dir, "*.ply")))
    
    if not ply_files:
        print(f"No PLY files found in {ply_dir}")
        return
    
    print(f"Analyzing {len(ply_files)} PLY files...\n")
    print(f"{'File':<50} {'Type':<12} {'Vertices':<12} {'Triangles':<12} {'Size (MB)':<12}")
    print("=" * 100)
    
    total_size = 0
    
    for ply_file in ply_files:
        filename = os.path.basename(ply_file)
        file_size = os.path.getsize(ply_file) / (1024 * 1024)  # MB
        total_size += file_size
        
        try:
            # 尝试作为网格读取
            mesh = o3d.io.read_triangle_mesh(ply_file)
            num_vertices = len(mesh.vertices)
            num_triangles = len(mesh.triangles)
            
            if num_triangles > 0:
                geom_type = "Mesh"
            else:
                geom_type = "Point Cloud"
                num_triangles = "N/A"
            
            print(f"{filename:<50} {geom_type:<12} {num_vertices:<12} {str(num_triangles):<12} {file_size:<12.2f}")
            
        except Exception as e:
            print(f"{filename:<50} {'Error':<12} {str(e)}")
    
    print("=" * 100)
    print(f"Total size: {total_size:.2f} MB")
    print(f"Average size per file: {total_size/len(ply_files):.2f} MB")


def convert_ply_to_point_cloud(input_ply, output_ply, num_points=50000):
    """将PLY网格转换为点云"""
    if not HAS_OPEN3D:
        print("Error: Open3D is required for conversion.")
        return
    
    print(f"Converting {input_ply} to point cloud with {num_points} points...")
    
    try:
        # 读取网格
        mesh = o3d.io.read_triangle_mesh(input_ply)
        
        # 采样点云
        pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        
        # 保存点云
        o3d.io.write_point_cloud(output_ply, pcd)
        
        print(f"Point cloud saved to: {output_ply}")
        
        # 显示文件大小对比
        input_size = os.path.getsize(input_ply) / (1024 * 1024)
        output_size = os.path.getsize(output_ply) / (1024 * 1024)
        print(f"Size reduction: {input_size:.2f} MB -> {output_size:.2f} MB ({output_size/input_size*100:.1f}%)")
        
    except Exception as e:
        print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="PLY文件可视化和分析工具")
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # 查看单个PLY文件
    view_parser = subparsers.add_parser('view', help='View a single PLY file')
    view_parser.add_argument('ply_file', help='Path to PLY file')
    view_parser.add_argument('--point-cloud', action='store_true', help='Load as point cloud')
    
    # 查看PLY序列
    sequence_parser = subparsers.add_parser('sequence', help='View PLY sequence as animation')
    sequence_parser.add_argument('ply_dir', help='Directory containing PLY files')
    sequence_parser.add_argument('--delay', type=int, default=500, help='Delay between frames (ms)')
    sequence_parser.add_argument('--point-cloud', action='store_true', help='Load as point cloud')
    
    # 分析PLY序列
    analyze_parser = subparsers.add_parser('analyze', help='Analyze PLY sequence statistics')
    analyze_parser.add_argument('ply_dir', help='Directory containing PLY files')
    
    # 转换为点云
    convert_parser = subparsers.add_parser('convert', help='Convert mesh to point cloud')
    convert_parser.add_argument('input_ply', help='Input PLY mesh file')
    convert_parser.add_argument('output_ply', help='Output PLY point cloud file')
    convert_parser.add_argument('--num-points', type=int, default=50000, help='Number of points to sample')
    
    args = parser.parse_args()
    
    if args.command == 'view':
        visualize_single_ply(args.ply_file, args.point_cloud)
    elif args.command == 'sequence':
        visualize_ply_sequence(args.ply_dir, args.delay, args.point_cloud)
    elif args.command == 'analyze':
        analyze_ply_sequence(args.ply_dir)
    elif args.command == 'convert':
        convert_ply_to_point_cloud(args.input_ply, args.output_ply, args.num_points)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
