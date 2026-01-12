"""
生成碰撞检测对比的俯视图

需要实际的3D对象数据库和渲染引擎，所以这个脚本直接使用generate_diffusion.py的逻辑
"""

import os
import sys
import torch
import numpy as np
import argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scene_synthesis.datasets import get_encoded_dataset
from scene_synthesis.networks import build_network
from training_utils import load_config
from scene_synthesis.utils import get_textured_objects_based_on_objfeats, get_textured_objects
from utils import render as render_top2down, floor_plan_from_scene


def main():
    parser = argparse.ArgumentParser(description="生成无碰撞vs有碰撞的俯视图对比")
    parser.add_argument("config_file", help="配置文件路径")
    parser.add_argument("objects_dataset_file", help="对象数据库pickle文件")
    parser.add_argument("weight_file", help="预训练模型权重")
    parser.add_argument("--output_dir", default="../outputs/collision_comparison", help="输出目录")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("无碰撞 vs 有碰撞 对比渲染")
    print("=" * 70)
    
    # 加载配置
    config = load_config(args.config_file)
    device = torch.device(args.device)
    
    print(f"\n加载配置: {args.config_file}")
    
    # 加载数据集（只用于获取对象数据库和classes）
    print(f"加载对象数据库: {args.objects_dataset_file}")
    import pickle
    with open(args.objects_dataset_file, 'rb') as f:
        objects_dataset = pickle.load(f)
    
    # 获取classes
    classes = objects_dataset.classes
    print(f"  对象类别数: {len(classes)}")
    
    # 加载训练好的模型
    print(f"加载模型: {args.weight_file}")
    network, _, _ = build_network(64, len(classes), config, args.weight_file, device=device)
    network.eval()
    network.to(device)
    
    print("\n生成样本...")
    
    # 创建dummy room_layout
    room_layout = torch.ones(1, 64, 64).to(device)
    
    # 生成场景（使用模型）
    with torch.no_grad():
        print("  - 生成新场景...")
        boxes = network.generate_layout(
            room_mask=room_layout,
            num_points=config["network"]["sample_num_points"],
            point_dim=config["network"]["point_dim"],
            clip_denoised=True
        )
        
        # 后处理
        boxes = network.room_layout_dataset.post_process(boxes)
        
        # 转换为batch格式用于渲染
        bbox_params_batch = {k: torch.from_numpy(v).float().to(device) if isinstance(v, np.ndarray) else v 
                            for k, v in boxes.items()}
        
        print("  - 渲染俯视图...")
        
        # 渲染
        renderables, _, _ = get_textured_objects(
            bbox_params_batch, objects_dataset, classes,
            diffusion=True, no_texture=False
        )
        
        # 添加地板
        floor_plan = floor_plan_from_scene({"scene_id": "test"}, room_layout[0])
        renderables += floor_plan
        
        # 准备scene_top2down
        scene_top2down = {
            "scene_id": "test",
            "room_layout": room_layout
        }
        
        # 渲染并保存
        output_path = str(output_dir / "generated_scene.png")
        render_top2down(
            scene_top2down,
            renderables,
            color=None,
            mode="shading",
            frame_path=output_path,
        )
        print(f"  ✅ 俯视图已保存: {output_path}")
    
    print("\n" + "=" * 70)
    print("完成！你现在可以查看生成的俯视图:")
    print(f"  {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
