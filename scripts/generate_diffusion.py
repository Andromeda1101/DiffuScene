# 
# Copyright (C) 2021 NVIDIA Corporation.  All rights reserved.
# Licensed under the NVIDIA Source Code License.
# See LICENSE at https://github.com/nv-tlabs/ATISS.
# Authors: Despoina Paschalidou, Amlan Kar, Maria Shugrina, Karsten Kreis,
#          Andreas Geiger, Sanja Fidler
# 

"""Script used for generating scenes using a previously trained model."""
import argparse
import os
import logging
import os
import sys

import numpy as np
import torch

from training_utils import load_config
from utils import floor_plan_from_scene, export_scene, get_textured_objects_in_scene

from scene_synthesis.datasets import filter_function, get_dataset_raw_and_encoded
from scene_synthesis.datasets.threed_front import ThreedFront
from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
from scene_synthesis.networks import build_network
from scene_synthesis.utils import get_textured_objects, get_textured_objects_based_on_objfeats
from scene_synthesis.stats_logger import AverageAggregator

from simple_3dviz import Scene
#from simple_3dviz.window import show
from simple_3dviz.behaviours.keyboard import SnapshotOnKey, SortTriangles
from simple_3dviz.behaviours.misc import LightToCamera
from simple_3dviz.behaviours.movements import CameraTrajectory
from simple_3dviz.behaviours.trajectory import Circle
from simple_3dviz.behaviours.io import SaveFrames, SaveGif
from simple_3dviz.utils import render
import matplotlib.pyplot as plt
from pyrr import Matrix44
from utils import render as render_top2down
from utils import merge_meshes
import trimesh
import open3d as o3d
from utils import merge_meshes, computer_intersection, computer_symmetry
from utils import save_object_info_json, create_video_from_frames
from utils import save_progressive_data_json
from utils import save_ply_mesh, save_ply_point_cloud, create_ply_sequence_from_meshes, create_animated_ply_from_meshes
import json
from post_processing import apply_post_processing

def categorical_kl(p, q):
    return (p * (np.log(p + 1e-6) - np.log(q + 1e-6))).sum()

def main(argv):
    parser = argparse.ArgumentParser(
        description="Generate scenes using a previously trained model"
    )

    parser.add_argument(
        "config_file",
        help="Path to the file that contains the experiment configuration"
    )
    parser.add_argument(
        "output_directory",
        default="/tmp/",
        help="Path to the output directory"
    )
    parser.add_argument(
        "path_to_pickled_3d_futute_models",
        help="Path to the 3D-FUTURE model meshes"
    )
    parser.add_argument(
        "--path_to_3d_future_models_dir",
        default="../dataset/3D-FUTURE-model",
        help="Directory containing 3D-FUTURE models (overrides paths stored in pickled dataset)"
    )
    parser.add_argument(
        "--path_to_floor_plan_textures",
        default="../demo/floor_plan_texture_images",
        help="Path to floor texture images"
    )
    parser.add_argument(
        "--weight_file",
        default=None,
        help="Path to a pretrained model"
    )
    parser.add_argument(
        "--n_sequences",
        default=10,
        type=int,
        help="The number of sequences to be generated"
    )
    parser.add_argument(
        "--background",
        type=lambda x: list(map(float, x.split(","))),
        default="1,1,1,1",
        help="Set the background of the scene"
    )
    parser.add_argument(
        "--up_vector",
        type=lambda x: tuple(map(float, x.split(","))),
        default="0,1,0",
        help="Up vector of the scene"
    )
    parser.add_argument(
        "--camera_position",
        type=lambda x: tuple(map(float, x.split(","))),
        default="-0.10923499,1.9325259,-7.19009",
        help="Camer position in the scene"
    )
    parser.add_argument(
        "--camera_target",
        type=lambda x: tuple(map(float, x.split(","))),
        default="0,0,0",
        help="Set the target for the camera"
    )
    parser.add_argument(
        "--window_size",
        type=lambda x: tuple(map(int, x.split(","))),
        default="512,512",
        help="Define the size of the scene and the window"
    )
    parser.add_argument(
        "--with_rotating_camera",
        action="store_true",
        help="Use a camera rotating around the object"
    )
    parser.add_argument(
        "--save_frames",
        help="Path to save the visualization frames to"
    )
    parser.add_argument(
        "--n_frames",
        type=int,
        default=360,
        help="Number of frames to be rendered"
    )
    parser.add_argument(
        "--without_screen",
        action="store_true",
        help="Perform no screen rendering"
    )
    parser.add_argument(
        "--scene_id",
        default=None,
        help="The scene id to be used for conditioning"
    )
    parser.add_argument(
        "--render_top2down",
        action="store_true",
        help="Perform top2down orthographic rendering"
    )
    parser.add_argument(
        "--without_floor",
        action="store_true",
        help="if remove the floor plane"
    )
    parser.add_argument(
        "--no_texture",
        action="store_true",
        help="if remove the texture"
    )
    parser.add_argument(
        "--save_mesh",
        action="store_true",
        help="if save mesh"
    )
    parser.add_argument(
        "--mesh_format",
        type=str,
        default=".ply",
        help="mesh format "
    )
    parser.add_argument(
        "--clip_denoised",
        action="store_true",
        help="if clip_denoised"
    )
    #
    parser.add_argument(
        "--retrive_objfeats",
        action="store_true",
        help="if retrive most similar objectfeats"
    )
    parser.add_argument(
        "--fix_order",
        action="store_true",
        help="if use fix order"
    )
    parser.add_argument(
        "--compute_intersec",
        action="store_true",
        help="if remove the texture"
    )
    parser.add_argument(
        "--save_progressive_video",
        action="store_true",
        help="Save progressive video showing object layout changes during optimization"
    )
    parser.add_argument(
        "--video_num_steps",
        type=int,
        default=10,
        help="Number of intermediate steps to sample for progressive video"
    )
    parser.add_argument(
        "--video_start_percent",
        type=float,
        default=0.0,
        help="Start saving frames from this percentage of the diffusion process (0.0-1.0). E.g., 0.5 means skip first half."
    )
    parser.add_argument(
        "--video_fps",
        type=int,
        default=5,
        help="Frames per second for the output video"
    )
    parser.add_argument(
        "--save_progressive_ply",
        action="store_true",
        help="Save progressive PLY files showing 3D mesh changes during generation"
    )
    parser.add_argument(
        "--ply_as_point_cloud",
        action="store_true",
        help="Save PLY as point cloud instead of mesh (smaller file size)"
    )
    parser.add_argument(
        "--ply_num_points",
        type=int,
        default=50000,
        help="Number of points to sample when saving PLY as point cloud"
    )
    parser.add_argument(
        "--ply_as_video",
        action="store_true",
        help="Save all timesteps in a single PLY file (animated PLY) instead of separate files"
    )

    
    args = parser.parse_args(argv)

    # Disable trimesh's logger
    logging.getLogger("trimesh").setLevel(logging.ERROR)

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print("Running code on", device)

    # Check if output directory exists and if it doesn't create it
    if not os.path.exists(args.output_directory):
        os.makedirs(args.output_directory)

    config = load_config(args.config_file)

    ########## make it for evaluation
    if 'text' in config["data"]["encoding_type"]:
        if 'textfix' not in config["data"]["encoding_type"]:
            config["data"]["encoding_type"] = config["data"]["encoding_type"].replace('text', 'textfix')

    if "no_prm" not in config["data"]["encoding_type"]:
        print('NO PERM AUG in test')
        config["data"]["encoding_type"] = config["data"]["encoding_type"] + "_no_prm"
    print('encoding type :', config["data"]["encoding_type"])
    ####### 

    raw_dataset, train_dataset = get_dataset_raw_and_encoded(
        config["data"],
        filter_fn=filter_function(
            config["data"],
            split=config["training"].get("splits", ["train", "val"])
        ),
        split=config["training"].get("splits", ["train", "val"])
    )

    # Build the dataset of 3D models
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(
        args.path_to_pickled_3d_futute_models
    )
    # Override any hardcoded model base paths from pickled data
    if hasattr(objects_dataset, "objects"):
        # Resolve to absolute path for robustness
        base_dir = args.path_to_3d_future_models_dir
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), base_dir)) if not os.path.isabs(base_dir) else base_dir
        for oi in objects_dataset.objects:
            setattr(oi, "path_to_models", base_dir)
    print("Loaded {} 3D-FUTURE models".format(len(objects_dataset)))

    raw_dataset, dataset = get_dataset_raw_and_encoded(
        config["data"],
        filter_fn=filter_function(
            config["data"],
            split=config["validation"].get("splits", ["test"])
        ),
        split=config["validation"].get("splits", ["test"])
    )
    print("Loaded {} scenes with {} object types:".format(
        len(dataset), dataset.n_object_types)
    )
    network, _, _ = build_network(
        dataset.feature_size, dataset.n_classes,
        config, args.weight_file, device=device
    )
    network.eval()

    # Create the scene and the behaviour list for simple-3dviz
    # scene = Scene(size=args.window_size)
    # scene.up_vector = args.up_vector
    # scene.camera_target = args.camera_target
    # scene.camera_position = args.camera_position
    # scene.light = args.camera_position

    # Create the scene and the behaviour list for simple-3dviz top-down orthographic rendering, the arguments are same as preprocess_data.py
    if args.render_top2down:
        if args.without_floor:
            scene_top2down = Scene(size=(256, 256), background=[1,1,1,1])
        else:
            scene_top2down = Scene(size=(256, 256), background=[0,0,0,1])
        scene_top2down.up_vector = (0,0,-1)
        scene_top2down.camera_target = (0, 0, 0)
        scene_top2down.camera_position = (0,4,0)
        scene_top2down.light = (0,4,0)
        scene_top2down.camera_matrix = Matrix44.orthogonal_projection(
            left=-3.1, right=3.1,
            bottom=-3.1, top=3.1,
            near=0.1, far=6
        )

    print('init scene top2donw')
    given_scene_id = None
    if args.scene_id:
        for i, di in enumerate(raw_dataset):
            if str(di.scene_id) == args.scene_id:
                given_scene_id = i


    if args.compute_intersec:
        num_objects_counter = []
        total_num_symmetry, total_num_pairs = 0, 0
        NUM_OBJ = AverageAggregator()
        NUM_PAIRS = AverageAggregator()
        BOX_IOU = AverageAggregator()
        BOX_INSEC = AverageAggregator()
        OVERLAP_RATIO = AverageAggregator()

        num_objects_counter_onlysize = []
        total_num_symmetry_onlysize, total_num_pairs_onlysize  = 0, 0
        NUM_OBJ_ONLYSIZE = AverageAggregator()
        NUM_PAIRS_ONLYSIZE = AverageAggregator()
        BOX_IOU_ONLYSIZE = AverageAggregator()
        BOX_INSEC_ONLYSIZE= AverageAggregator()
        OVERLAP_RATIO_ONLYSIZE = AverageAggregator()
        

    classes = np.array(dataset.class_labels)
    print('class labels:', classes, len(classes))
    
    # Create directories for progressive video if needed
    if args.save_progressive_video:
        progressive_dir = os.path.join(args.output_directory, "progressive_video")
        frames_dir = os.path.join(progressive_dir, "frames")
        data_dir = os.path.join(progressive_dir, "data")
        videos_dir = os.path.join(progressive_dir, "videos")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(videos_dir, exist_ok=True)
        print(f"Progressive video mode enabled. Saving to: {progressive_dir}")
    
    # Create directories for progressive PLY if needed
    if args.save_progressive_ply:
        progressive_ply_dir = os.path.join(args.output_directory, "progressive_ply")
        ply_dir = os.path.join(progressive_ply_dir, "ply_files")
        data_dir = os.path.join(progressive_ply_dir, "data")
        os.makedirs(ply_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)
        print(f"Progressive PLY mode enabled. Saving to: {progressive_ply_dir}")
        if args.ply_as_point_cloud:
            print(f"  Saving as point cloud with {args.ply_num_points} points per frame")
        else:
            print(f"  Saving as mesh")

    
    for i in range(args.n_sequences):
        if args.fix_order:
            if i < len(dataset):
                scene_idx = given_scene_id or i
            else:
                scene_idx = given_scene_id or (i % len(dataset))
        else:
            scene_idx = given_scene_id or np.random.choice(len(dataset))
            
        current_scene = raw_dataset[scene_idx]
        samples = dataset[scene_idx]
        print("{} / {}: Using the {} floor plan of scene {}".format(
            i, args.n_sequences, scene_idx, current_scene.scene_id)
        )
        # Get a floor plan
        floor_plan, tr_floor, room_mask = floor_plan_from_scene(
            current_scene, args.path_to_floor_plan_textures, no_texture=args.no_texture
        )
        
        # Choose between progressive generation (for video/PLY) or single generation
        if args.save_progressive_video or args.save_progressive_ply:
            # Use progressive generation to get intermediate steps
            boxes_traj = network.generate_layout_progressive(
                room_mask=room_mask.to(device),
                num_points=config["network"]["sample_num_points"],
                point_dim=config["network"]["point_dim"],
                text=samples['description'] if 'description' in samples.keys() else None,
                device=device,
                clip_denoised=args.clip_denoised,
                batch_seeds=torch.arange(i, i+1),
                num_step=args.video_num_steps,
                ret_traj=True,
                start_percent=args.video_start_percent
            )
            if args.video_start_percent > 0:
                print(f"Generated {len(boxes_traj)} intermediate steps (skipped first {args.video_start_percent*100:.0f}% of diffusion process)")
            else:
                print(f"Generated {len(boxes_traj)} intermediate steps for progressive generation")
            
            # Store frame paths and data for this sequence
            frame_paths = []
            bbox_params_list = []
            model_jids_list = []
            timesteps_list = []
            trimesh_meshes_list = []  # Store meshes for PLY saving
            
            # Process each timestep in the trajectory
            for step_idx, (timestep, bbox_params) in enumerate(sorted(boxes_traj.items())):
                # Convert bbox_params from torch dict to numpy for post_process
                if isinstance(bbox_params, dict):
                    bbox_params_np = {}
                    for k, v in bbox_params.items():
                        if isinstance(v, torch.Tensor):
                            bbox_params_np[k] = v.cpu().detach().numpy()
                        else:
                            bbox_params_np[k] = v
                    boxes = dataset.post_process(bbox_params_np)
                elif isinstance(bbox_params, torch.Tensor):
                    bbox_params_np = bbox_params.cpu().detach().numpy()
                    boxes = dataset.post_process(bbox_params_np)
                else:
                    boxes = dataset.post_process(bbox_params)
                
                # Convert numpy arrays back to torch tensors for concatenation
                for k in boxes.keys():
                    if isinstance(boxes[k], np.ndarray):
                        boxes[k] = torch.from_numpy(boxes[k])
                
                # Note: apply_post_processing is NOT needed here because dataset.post_process()
                # already handles descaling. The room bounds clipping is for normalized space.
                
                # ===== 新增：强制确保大小为正数 (防止负数) =====
                if "sizes" in boxes:
                    sizes = boxes["sizes"]
                    # 检查是否有负数
                    has_negative = (sizes < 0).any().item() if isinstance(sizes, torch.Tensor) else (sizes < 0).any()
                    if has_negative:
                        print(f"[WARNING] Negative sizes detected at step {timestep}! Clipping to positive...")
                        negative_count = (sizes < 0).sum().item() if isinstance(sizes, torch.Tensor) else (sizes < 0).sum()
                        print(f"  Negative count: {negative_count}")
                        print(f"  Size range before: [{sizes.min():.4f}, {sizes.max():.4f}]")
                        # 裁剪到最小的正值 (0.01 表示约3cm)
                        boxes["sizes"] = torch.clamp(sizes, min=0.01) if isinstance(sizes, torch.Tensor) else np.clip(sizes, a_min=0.01, a_max=None)
                        print(f"  Size range after: [{boxes['sizes'].min():.4f}, {boxes['sizes'].max():.4f}]")
                
                bbox_params_t = torch.cat([
                    boxes["class_labels"],
                    boxes["translations"],
                    boxes["sizes"],
                    boxes["angles"]
                ], dim=-1).cpu().numpy()
                
                # Get textured objects for this timestep
                if args.retrive_objfeats:
                    objfeats = boxes["objfeats"].cpu().numpy()
                    renderables_step, trimesh_meshes_step, model_jids_step = get_textured_objects_based_on_objfeats(
                        bbox_params_t, objects_dataset, classes, diffusion=True, 
                        no_texture=args.no_texture, query_objfeats=objfeats
                    )
                else:
                    renderables_step, trimesh_meshes_step, model_jids_step = get_textured_objects(
                        bbox_params_t, objects_dataset, classes, diffusion=True, no_texture=args.no_texture
                    )
                
                # Store data for batch saving
                bbox_params_list.append(bbox_params_t)
                model_jids_list.append(model_jids_step)
                timesteps_list.append(timestep)
                
                # Store meshes for PLY saving (before adding floor)
                if args.save_progressive_ply:
                    # Include floor in PLY if requested
                    if not args.without_floor:
                        trimesh_meshes_list.append(trimesh_meshes_step + tr_floor)
                    else:
                        trimesh_meshes_list.append(trimesh_meshes_step)
                
                if not args.without_floor:
                    renderables_step += floor_plan
                
                # Render and save frame for video
                if args.save_progressive_video and args.render_top2down:
                    frame_filename = "{}_scene{:03d}_step{:04d}.png".format(
                        current_scene.scene_id, i, step_idx
                    )
                    frame_path = os.path.join(frames_dir, frame_filename)
                    render_top2down(
                        scene_top2down,
                        renderables_step,
                        color=None,
                        mode="shading",
                        frame_path=frame_path,
                    )
                    frame_paths.append(frame_path)
                    
                    print(f"  Step {step_idx}/{len(boxes_traj)-1} (t={timestep}): "
                          f"{bbox_params_t.shape[0] if len(bbox_params_t.shape) == 2 else bbox_params_t.shape[1]} objects")
            
            # Save all timesteps data in a single JSON file
            if args.save_progressive_video:
                data_filename = "{}_scene{:03d}_progressive_data.json".format(current_scene.scene_id, i)
                data_path = os.path.join(data_dir, data_filename)
                additional_config = {
                    "video_num_steps": args.video_num_steps,
                    "retrive_objfeats": args.retrive_objfeats,
                    "no_texture": args.no_texture,
                    "clip_denoised": args.clip_denoised
                }
                save_progressive_data_json(
                    bbox_params_list, model_jids_list, timesteps_list,
                    current_scene.scene_id, i, data_path, additional_config
                )
            
                # Create video from frames
                video_filename = "{}_scene{:03d}_progressive.mp4".format(current_scene.scene_id, i)
                video_path = os.path.join(videos_dir, video_filename)
                create_video_from_frames(frame_paths, video_path, fps=args.video_fps)
            
            # Save PLY sequence if requested
            if args.save_progressive_ply:
                data_filename = "{}_scene{:03d}_progressive_data.json".format(current_scene.scene_id, i)
                data_path = os.path.join(data_dir, data_filename)
                additional_config = {
                    "video_num_steps": args.video_num_steps,
                    "retrive_objfeats": args.retrive_objfeats,
                    "no_texture": args.no_texture,
                    "clip_denoised": args.clip_denoised
                }
                save_progressive_data_json(
                    bbox_params_list, model_jids_list, timesteps_list,
                    current_scene.scene_id, i, data_path, additional_config
                )
                if args.ply_as_video:
                    # 保存为单个动画PLY文件
                    print(f"\nSaving animated PLY for scene {i}...")
                    ply_filename = "{}_scene{:03d}_animated.ply".format(current_scene.scene_id, i)
                    ply_path = os.path.join(ply_dir, ply_filename)
                    success = create_animated_ply_from_meshes(
                        trimesh_meshes_list,
                        ply_path,
                        save_as_point_cloud=args.ply_as_point_cloud,
                        num_points=args.ply_num_points,
                        add_timestep_info=True
                    )
                    if success:
                        print(f"Saved animated PLY with {len(trimesh_meshes_list)} timesteps")
                else:
                    # 保存为独立的PLY文件序列
                    print(f"\nSaving PLY sequence for scene {i}...")
                    ply_paths = create_ply_sequence_from_meshes(
                        trimesh_meshes_list,
                        ply_dir,
                        current_scene.scene_id,
                        i,
                        save_as_point_cloud=args.ply_as_point_cloud,
                        num_points=args.ply_num_points
                    )
                    print(f"Saved {len(ply_paths)} PLY files")

            
            # Use the final timestep for further processing
            bbox_params = boxes_traj[max(boxes_traj.keys())]
        else:
            # Normal single generation
            bbox_params = network.generate_layout(
                    room_mask=room_mask.to(device),
                    num_points=config["network"]["sample_num_points"],
                    point_dim=config["network"]["point_dim"],
                    #text=torch.from_numpy(samples['desc_emb'])[None, :].to(device) if 'desc_emb' in samples.keys() else None, # glove embedding
                    text=samples['description'] if 'description' in samples.keys() else None,  # bert 
                    device=device,
                    clip_denoised=args.clip_denoised,
                    batch_seeds=torch.arange(i, i+1),
            )

        # Convert bbox_params from torch tensor to numpy if needed
        if isinstance(bbox_params, dict):
            # bbox_params is a dict from delete_empty_from_network_samples - still in normalized space
            # Convert torch tensors to numpy for post_process
            bbox_params_np = {}
            for k, v in bbox_params.items():
                if isinstance(v, torch.Tensor):
                    bbox_params_np[k] = v.cpu().detach().numpy()
                else:
                    bbox_params_np[k] = v
            print(f"[DEBUG] Before post_process: sizes range: [{bbox_params_np['sizes'].min():.4f}, {bbox_params_np['sizes'].max():.4f}]")
            boxes = dataset.post_process(bbox_params_np)
            print(f"[DEBUG] After post_process: sizes range: [{boxes['sizes'].min():.4f}, {boxes['sizes'].max():.4f}]")
        elif isinstance(bbox_params, torch.Tensor):
            bbox_params_np = bbox_params.cpu().detach().numpy()
            boxes = dataset.post_process(bbox_params_np)
        else:
            boxes = dataset.post_process(bbox_params)
        
        # Convert numpy arrays back to torch tensors for concatenation
        for k in boxes.keys():
            if isinstance(boxes[k], np.ndarray):
                boxes[k] = torch.from_numpy(boxes[k])
        
        # Note: apply_post_processing is NOT needed here because dataset.post_process()
        # already handles descaling. The room bounds clipping is for normalized space.
        
        # ===== 新增：强制确保大小为正数 (防止负数) =====
        if "sizes" in boxes:
            sizes = boxes["sizes"]
            print(f"[DEBUG] sizes shape: {sizes.shape}, dtype: {sizes.dtype}")
            print(f"[DEBUG] sizes all values: {sizes[0, :, :]}")
            # 检查是否有负数
            has_negative = (sizes < 0).any().item() if isinstance(sizes, torch.Tensor) else (sizes < 0).any()
            print(f"[DEBUG] has_negative: {has_negative}")
            if has_negative:
                print(f"[WARNING] Negative sizes detected! Clipping to positive...")
                negative_count = (sizes < 0).sum().item() if isinstance(sizes, torch.Tensor) else (sizes < 0).sum()
                print(f"  Negative count: {negative_count}")
                print(f"  Size range before: [{sizes.min():.4f}, {sizes.max():.4f}]")
                # 裁剪到最小的正值 (0.01 表示约3cm)
                boxes["sizes"] = torch.clamp(sizes, min=0.01) if isinstance(sizes, torch.Tensor) else np.clip(sizes, a_min=0.01, a_max=None)
                print(f"  Size range after: [{boxes['sizes'].min():.4f}, {boxes['sizes'].max():.4f}]")
            else:
                # Ensure positive even if no negative found
                boxes["sizes"] = torch.abs(sizes) if isinstance(sizes, torch.Tensor) else np.abs(sizes)
        
        bbox_params_t = torch.cat([
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ], dim=-1).cpu().numpy()
        print('Generated bbox:', bbox_params_t.shape)
        # NOTE: class_labels in bbox_params has shape [B, N, C-2] where C is total number of classes
        # This is because the network excludes 'start' and 'end' tokens
        # But 'classes' array includes all C classes
        # So for indexing: sizes are at [C-2+3:C-2+6] = [C+1:C+4], NOT [C+3:C+6]
        C = len(classes)  # Total classes including start/end
        C_without_start_end = C - 2
        sizes_start = C_without_start_end + 3
        sizes_end = C_without_start_end + 6
        print(f"[DEBUG] class_labels dimension (C-2): {C_without_start_end}, total classes C: {C}")
        print(f"[DEBUG] Sizes are at columns [{sizes_start}:{sizes_end}]")
        print(f"[DEBUG] bbox_params_t sizes range: [{bbox_params_t[0, :, sizes_start:sizes_end].min():.4f}, {bbox_params_t[0, :, sizes_start:sizes_end].max():.4f}]")


        if args.retrive_objfeats:
            objfeats = boxes["objfeats"].cpu().numpy()
            print('shape retrieval based on obj latent feats')

            renderables, trimesh_meshes, model_jids = get_textured_objects_based_on_objfeats(
                bbox_params_t, objects_dataset, classes, diffusion=True, no_texture=args.no_texture, query_objfeats=objfeats, 
            )
            renderables_onlysize, trimesh_meshes_onlysize, model_jids_onlysize = get_textured_objects(
                bbox_params_t, objects_dataset, classes, diffusion=True, no_texture=args.no_texture
            )
        else:
            renderables, trimesh_meshes, model_jids = get_textured_objects(
                bbox_params_t, objects_dataset, classes, diffusion=True, no_texture=args.no_texture
            )


        if not args.without_floor:
            renderables += floor_plan
            trimesh_meshes += tr_floor

        if args.render_top2down:
            path_to_image = "{}/{}_{}_{:03d}.png".format(
                args.output_directory,
                current_scene.scene_id,
                scene_idx,
                i
            )
            render_top2down(
                scene_top2down,
                renderables,
                color=None,
                mode="shading",
                frame_path=path_to_image,
            )
            
            if args.retrive_objfeats:
                # save results of only retrieving sizes
                path_to_image_onlysize = "{}/{}".format(
                    args.output_directory,
                    "retrive_only_size",
                )
                if not os.path.exists(path_to_image_onlysize):
                    os.mkdir(path_to_image_onlysize)
                path_to_image_onlysize = "{}/{}/{}_{}_{:03d}.png".format(
                    args.output_directory,
                    "retrive_only_size",
                    current_scene.scene_id,
                    scene_idx,
                    i
                )
                render_top2down(
                    scene_top2down,
                    renderables_onlysize,
                    color=None,
                    mode="shading",
                    frame_path=path_to_image_onlysize,
                )

            
            if args.compute_intersec:
                num_objects, num_pairs, avg_iou, avg_insec, overlap_ratio = computer_intersection(trimesh_meshes)
                num_objects_counter.append(num_objects)
                NUM_OBJ.value = num_objects
                NUM_PAIRS.value = num_pairs
                BOX_IOU.value = avg_iou
                BOX_INSEC.value = avg_insec
                OVERLAP_RATIO.value = overlap_ratio
                num_symmetries = computer_symmetry(trimesh_meshes, boxes["class_labels"][0, :, :].cpu().numpy(), model_jids)
                total_num_symmetry += num_symmetries
                total_num_pairs += num_pairs
                string = "num scenes: {:d} - num objects avg: {:f} - std: {:f} - num pairs: {:f} - box iou: {:f} - box intersec: {:f} - overlap ratio: {:f} - total num symmetries: {:d} - total num pairs: {:d} retrive objfeats  "\
                    .format(i+1, NUM_OBJ.value, np.array(num_objects_counter).std(), NUM_PAIRS.value, BOX_IOU.value, BOX_INSEC.value, OVERLAP_RATIO.value, total_num_symmetry, total_num_pairs)
                print( string )
                with open( os.path.join(args.output_directory, "iou_states.txt"), 'a') as f:
                    f.write(string+"\n")
                f.close()

                if args.retrive_objfeats:
                    num_objects, num_pairs, avg_iou, avg_insec, overlap_ratio = computer_intersection(trimesh_meshes_onlysize)
                    num_objects_counter_onlysize.append(num_objects)
                    NUM_OBJ_ONLYSIZE.value = num_objects
                    NUM_PAIRS_ONLYSIZE.value = num_pairs
                    BOX_IOU_ONLYSIZE.value = avg_iou
                    BOX_INSEC_ONLYSIZE.value = avg_insec
                    OVERLAP_RATIO_ONLYSIZE.value = overlap_ratio

                    num_symmetries = computer_symmetry(trimesh_meshes_onlysize, boxes["class_labels"][0, :, :].cpu().numpy(), model_jids_onlysize)
                    total_num_symmetry_onlysize += num_symmetries
                    total_num_pairs_onlysize += num_pairs
                    string = "num scenes: {:d} - num objects avg: {:f} - std: {:f} - num pairs: {:f} - box iou: {:f} - box intersec: {:f} - overlap ratio: {:f} - total num symmetries: {:d} - total num pairs: {:d} retrive only size"\
                    .format(i+1, NUM_OBJ_ONLYSIZE.value, np.array(num_objects_counter_onlysize).std(), NUM_PAIRS_ONLYSIZE.value, BOX_IOU_ONLYSIZE.value, BOX_INSEC_ONLYSIZE.value, OVERLAP_RATIO_ONLYSIZE.value, total_num_symmetry_onlysize, total_num_pairs_onlysize)
                    print( string )
                    with open( os.path.join(args.output_directory, "iou_states.txt"), 'a') as f:
                        f.write(string+"\n")
                    f.close()

        if args.save_mesh:
            if trimesh_meshes is not None:
                # Create a trimesh scene and export it
                path_to_objs = os.path.join(
                    args.output_directory,
                    "scene_mesh",
                )
                if not os.path.exists(path_to_objs):
                    os.mkdir(path_to_objs)
                filename = "{}_{}_{:03d}".format(current_scene.scene_id, scene_idx, i)
                path_to_scene = os.path.join(path_to_objs, filename+args.mesh_format)
                whole_scene_mesh = merge_meshes( trimesh_meshes )
                o3d.io.write_triangle_mesh(path_to_scene, whole_scene_mesh)

            if args.retrive_objfeats:
                if trimesh_meshes_onlysize is not None:
                    # Create a trimesh scene and export it
                    path_to_objs_retrive_onlysize = os.path.join(
                        args.output_directory,
                        "scene_mesh_retrive_onlysize",
                    )
                    if not os.path.exists(path_to_objs_retrive_onlysize):
                        os.mkdir(path_to_objs_retrive_onlysize)

                    filename = "{}_{}_{:03d}".format(current_scene.scene_id, scene_idx, i)
                    path_to_scene_onlysize = os.path.join(path_to_objs_retrive_onlysize, filename+args.mesh_format)
                    whole_scene_mesh_onlysize = merge_meshes( trimesh_meshes_onlysize )
                    o3d.io.write_triangle_mesh(path_to_scene_onlysize, whole_scene_mesh_onlysize)


        if "description" in samples.keys():
            path_to_texts = os.path.join(
                args.output_directory,
                "{}_{}_{:03d}_text.txt".format(current_scene.scene_id, scene_idx, i)
            )
            print('the length of samples[description]: {:d}'.format( len(samples['description']) ) )
            print('text description {}'.format( samples['description']) )
            open(path_to_texts, 'w').write( ''.join(samples['description']) )


if __name__ == "__main__":
    main(sys.argv[1:])