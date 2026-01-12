import sys; from unittest.mock import MagicMock; import numpy as np; sys.modules['wandb'] = MagicMock(); sys.modules['open3d'] = MagicMock(); sys.modules['pyvista'] = MagicMock(); sys.modules['ipywidgets'] = MagicMock(); sns = MagicMock(); sns.color_palette.side_effect = lambda *args, **kwargs: np.array([[0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8], [0.8, 0.8, 0.2]] * 25); sys.modules['seaborn'] = sns
#!/usr/bin/env python3
"""
生成无碰撞 vs 有碰撞的俯视图对比 - 导出 PLY
"""

import matplotlib
matplotlib.use('Agg')
import os
import sys
import torch
import numpy as np
import trimesh
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scene_synthesis.networks.constraint_loss import StrictConstraintLoss
from scene_synthesis.utils import get_textured_objects
from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
from training_utils import load_config
from utils import render as render_top2down

from simple_3dviz import Scene
from pyrr import Matrix44

def create_no_collision_bbox_params(num_objects=6, num_classes=23):
    bbox_list = []
    # Using HALF-EXTENTS (Radius) to match dataset convention
    # Bed: 1.8m wide -> 0.9m half-width
    object_configs = [
        (8, (0.9, 0.2, 1.0)),  (18, (0.6, 0.35, 0.3)), 
        (4, (0.25, 0.4, 0.25)), (4, (0.25, 0.4, 0.25)),  
        (12, (0.2, 0.2, 0.2)), (20, (0.6, 0.9, 0.3))  
    ]
    # SPREAD OUT more to ensure no collision
    positions = [
        [-2.0, 0, -2.0], [2.0, 0, -2.0], 
        [-2.0, 0, 2.0],  [2.0, 0, 2.0],
        [0, 0, -1.0],    [0, 0, 1.5]
    ]
    for i in range(min(num_objects, len(object_configs))):
        label_idx, base_size = object_configs[i]
        x, y, z = positions[i]
        one_hot = np.zeros(num_classes, dtype=np.float32)
        one_hot[label_idx] = 1.0
        angle = 0
        row = np.concatenate([one_hot, [x, y, z], base_size, [np.cos(angle), np.sin(angle)]])
        bbox_list.append(row)
    return np.array(bbox_list, dtype=np.float32)[np.newaxis, :, :]

def create_collision_bbox_params(num_objects=6, num_classes=23):
    bbox_list = []
    # Mix of large and small objects overlapping at center
    # Using HALF-EXTENTS
    object_configs = [(8, (1.0, 0.2, 1.0)), (18, (0.6, 0.4, 0.3)), (4, (0.3, 0.4, 0.3)), (12, (0.2, 0.2, 0.2))]
    for i in range(len(object_configs)):
        label_idx, base_size = object_configs[i]
        # Force overlap
        x, y, z = 0, 0, 0 
        one_hot = np.zeros(num_classes, dtype=np.float32)
        one_hot[label_idx] = 1.0
        row = np.concatenate([one_hot, [x, y, z], base_size, [1, 0]])
        bbox_list.append(row)
    return np.array(bbox_list, dtype=np.float32)[np.newaxis, :, :]

def run():
    path_to_3d_models = "../3d_front_processed/threed_future_model_bedroom.pkl"
    config_file = "../config/uncond/diffusion_bedrooms_with_relationship_loss.yaml"
    
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(path_to_3d_models)
    model_base_dir = os.path.abspath("../dataset/3D-FUTURE-model")
    for obj in objects_dataset.objects: obj.path_to_models = model_base_dir
    
    classes = np.array(['armchair', 'bookshelf', 'cabinet', 'ceiling_lamp', 'chair', 'children_cabinet', 'coffee_table', 'desk', 'double_bed', 'dressing_chair', 'dressing_table', 'kids_bed', 'nightstand', 'pendant_lamp', 'shelf', 'single_bed', 'sofa', 'stool', 'table', 'tv_stand', 'wardrobe', 'start', 'end'])
    
    constraint_loss = StrictConstraintLoss(boundary_weight=10.0, collision_weight=20.0, penetration_weight=15.0, margin=0.05)
    output_dir = Path("../outputs/collision_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    scene_top2down = Scene(size=(512, 512), background=[1, 1, 1, 1])
    scene_top2down.up_vector = (0, 0, -1)
    scene_top2down.camera_target = (0, 0, 0)
    scene_top2down.camera_position = (0, 6, 0)
    scene_top2down.light = (0, 6, 0)
    scene_top2down.camera_matrix = Matrix44.orthogonal_projection(left=-3.5, right=3.5, bottom=-3.5, top=3.5, near=0.1, far=10)
    
    for mode in ["no_collision", "with_collision"]:
        print(f"\nProcessing {mode}...")
        if mode == "no_collision":
            bbox = create_no_collision_bbox_params(num_classes=len(classes))
        else:
            bbox = create_collision_bbox_params(num_classes=len(classes))
            
        # Loss
        scale = 0.3
        t = torch.from_numpy(bbox[0, :, 23:26]).unsqueeze(0).float()
        s = torch.from_numpy(bbox[0, :, 26:29]).unsqueeze(0).float()
        a = torch.atan2(torch.from_numpy(bbox[0, :, 30]), torch.from_numpy(bbox[0, :, 29])).unsqueeze(0).unsqueeze(-1).float()
        loss, l_dict = constraint_loss(t * scale, s * scale, a)
        print(f"  Loss Results for {mode}:")
        print(f"    - Total: {loss.item():.4f}")
        print(f"    - Boundary: {l_dict['boundary'].item():.4f}")
        print(f"    - Collision: {l_dict['collision'].item():.4f}")
        
        # Render
        render_bbox = np.zeros((1, bbox.shape[1], len(classes) + 7))
        render_bbox[0, :, :23] = bbox[0, :, :23]
        render_bbox[0, :, 23:29] = bbox[0, :, 23:29]
        render_bbox[0, :, 29] = a[0, :, 0].numpy()
        
        renderables, meshes, _ = get_textured_objects(render_bbox, objects_dataset, classes, diffusion=True, no_texture=True, render_bboxes=True)
        render_top2down(scene_top2down, renderables, color=None, mode="shading", frame_path=str(output_dir / f"{mode}.png"))
        
        # PLY
        full_mesh = trimesh.util.concatenate(meshes)
        full_mesh.export(str(output_dir / f"{mode}.ply"))
        print(f"  ✓ Saved {mode}.png and {mode}.ply")

if __name__ == "__main__":
    run()
