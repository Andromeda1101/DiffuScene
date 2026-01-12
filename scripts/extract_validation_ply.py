"""
Extract validation result and generate PLY file.
This script takes generated images from validation and extracts one result to generate PLY 3D model.
"""

import argparse
import os
import sys
import numpy as np
from pathlib import Path
from glob import glob

# Add parent directory to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

import torch
from training_utils import load_config
from utils import floor_plan_from_scene, export_scene, merge_meshes
from scene_synthesis.datasets import filter_function, get_dataset_raw_and_encoded
from scene_synthesis.datasets.threed_front import ThreedFront
from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
from scene_synthesis.networks import build_network
from scene_synthesis.utils import get_textured_objects, get_textured_objects_based_on_objfeats
import open3d as o3d


def extract_validation_result_as_ply(
    config_file,
    pickled_dataset,
    models_dir,
    output_path,
    weight_file=None,
    scene_idx=0,
    sample_idx=0,
    use_objfeats=False,
    no_texture=False,
    without_floor=False,
):
    """
    Extract a validation result and save as PLY file.
    
    Args:
        config_file: Path to config YAML file
        pickled_dataset: Path to pickled 3D models
        models_dir: Path to 3D-FUTURE model directory
        output_path: Output PLY file path
        weight_file: Path to pretrained model weights
        scene_idx: Scene index to extract (default: 0)
        sample_idx: Sample index within scene (default: 0)
        use_objfeats: Use object features for retrieval
        no_texture: Don't use textures
        without_floor: Don't include floor
    """
    
    print(f"\n{'='*70}")
    print("VALIDATION RESULT PLY EXTRACTION")
    print(f"{'='*70}")
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Convert to absolute paths
    config_file = os.path.abspath(config_file)
    pickled_dataset = os.path.abspath(pickled_dataset)
    models_dir = os.path.abspath(models_dir)
    output_path = os.path.abspath(output_path)
    if weight_file:
        weight_file = os.path.abspath(weight_file)
    
    # Load config
    config = load_config(config_file)
    print(f"✓ Loaded config from {config_file}")
    
    # Load 3D models dataset
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(pickled_dataset)
    
    # Fix paths
    base_dir = os.path.abspath(models_dir) if not os.path.isabs(models_dir) else models_dir
    for obj in objects_dataset.objects:
        obj.path_to_models = base_dir
    print(f"✓ Loaded {len(objects_dataset)} 3D models")
    
    # Load validation dataset
    raw_dataset, dataset = get_dataset_raw_and_encoded(
        config["data"],
        filter_fn=filter_function(config["data"], split=config["validation"].get("splits", ["test"])),
        split=config["validation"].get("splits", ["test"])
    )
    print(f"✓ Loaded {len(dataset)} validation scenes")
    print(f"✓ Found {dataset.n_object_types} object types")
    
    # Load network if weight file provided
    if weight_file and os.path.exists(weight_file):
        network, _, _ = build_network(
            dataset.feature_size, dataset.n_classes,
            config, weight_file, device=device
        )
        network.eval()
        print(f"✓ Loaded pretrained network from {weight_file}")
    else:
        print("(No pretrained network loaded)")
    
    # Get scene data
    if scene_idx >= len(dataset):
        print(f"Error: scene_idx {scene_idx} out of range (max: {len(dataset)-1})")
        return False
    
    scene_data = dataset[scene_idx]
    raw_scene = raw_dataset[scene_idx]
    
    print(f"\n{'─'*70}")
    print(f"Scene: {raw_scene.scene_id}")
    print(f"Object count: {scene_data['class_labels'].shape[0]}")
    print(f"{'─'*70}")
    
    # Get floor plan
    floor_plan, tr_floor, room_mask = floor_plan_from_scene(
        raw_scene,
        config["data"].get("path_to_floor_plan_textures", "../resources/floor_textures/"),
        no_texture=no_texture
    )
    print(f"✓ Loaded floor plan")
    
    # Extract bounding boxes from scene data
    bbox_params = {
        "class_labels": scene_data["class_labels"][np.newaxis, :, :],
        "translations": scene_data["translations"][np.newaxis, :, :],
        "sizes": scene_data["sizes"][np.newaxis, :, :],
        "angles": scene_data["angles"][np.newaxis, :, :],
    }
    
    # Add object features if available
    if use_objfeats and "objfeats_32" in scene_data:
        bbox_params["objfeats"] = scene_data["objfeats_32"][np.newaxis, :, :]
    elif use_objfeats and "objfeats" in scene_data:
        bbox_params["objfeats"] = scene_data["objfeats"][np.newaxis, :, :]
    
    # Convert to array for get_textured_objects
    bbox_params_array = np.concatenate([
        bbox_params["class_labels"],
        bbox_params["translations"],
        bbox_params["sizes"],
        bbox_params["angles"],
    ], axis=-1)
    
    # Get renderables and meshes
    classes = np.array(dataset.class_labels)
    
    try:
        if use_objfeats and "objfeats" in bbox_params:
            renderables, trimesh_meshes, model_jids = get_textured_objects_based_on_objfeats(
                bbox_params_array,
                objects_dataset,
                classes,
                diffusion=True,
                no_texture=no_texture,
                query_objfeats=bbox_params["objfeats"]
            )
        else:
            renderables, trimesh_meshes, model_jids = get_textured_objects(
                bbox_params_array,
                objects_dataset,
                classes,
                diffusion=True,
                no_texture=no_texture,
            )
        
        print(f"✓ Generated {len(renderables)} renderables")
        
    except Exception as e:
        print(f"✗ Error generating renderables: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Add floor if needed
    if not without_floor:
        trimesh_meshes += tr_floor
        print(f"✓ Added floor to scene")
    
    # Merge all meshes
    print(f"\nMerging {len(trimesh_meshes)} meshes...")
    try:
        merged_mesh = merge_meshes(trimesh_meshes)
        print(f"✓ Merged mesh created")
        print(f"  Vertices: {np.asarray(merged_mesh.vertices).shape[0]}")
        print(f"  Triangles: {np.asarray(merged_mesh.triangles).shape[0]}")
    except Exception as e:
        print(f"✗ Error merging meshes: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Create output directory
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"✓ Created output directory: {output_dir}")
    
    # Save PLY file
    try:
        o3d.io.write_triangle_mesh(output_path, merged_mesh)
        print(f"\n✅ Successfully saved PLY to: {output_path}")
        
        # Print file info
        file_size = os.path.getsize(output_path)
        print(f"   File size: {file_size / 1024 / 1024:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"✗ Error saving PLY file: {e}")
        import traceback
        traceback.print_exc()
        return False


def main(argv):
    parser = argparse.ArgumentParser(
        description="Extract validation result and generate PLY file"
    )
    parser.add_argument(
        "config_file",
        help="Path to config YAML file"
    )
    parser.add_argument(
        "pickled_dataset",
        help="Path to pickled 3D models"
    )
    parser.add_argument(
        "output_path",
        help="Output PLY file path"
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="../dataset/3D-FUTURE-model",
        help="Path to 3D-FUTURE model directory"
    )
    parser.add_argument(
        "--weight_file",
        type=str,
        default=None,
        help="Path to pretrained model weights (optional)"
    )
    parser.add_argument(
        "--scene_idx",
        type=int,
        default=0,
        help="Scene index to extract (default: 0)"
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Sample index within scene (default: 0)"
    )
    parser.add_argument(
        "--use_objfeats",
        action="store_true",
        help="Use object features for retrieval"
    )
    parser.add_argument(
        "--no_texture",
        action="store_true",
        help="Don't use textures"
    )
    parser.add_argument(
        "--without_floor",
        action="store_true",
        help="Don't include floor in PLY"
    )
    
    args = parser.parse_args(argv)
    
    # Change to script directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Extract and save PLY
    success = extract_validation_result_as_ply(
        args.config_file,
        args.pickled_dataset,
        args.models_dir,
        args.output_path,
        weight_file=args.weight_file,
        scene_idx=args.scene_idx,
        sample_idx=args.sample_idx,
        use_objfeats=args.use_objfeats,
        no_texture=args.no_texture,
        without_floor=args.without_floor,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = main(sys.argv[1:])
    sys.exit(exit_code)
