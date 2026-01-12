# 
# Copyright (C) 2021 NVIDIA Corporation.  All rights reserved.
# Licensed under the NVIDIA Source Code License.
# See LICENSE at https://github.com/nv-tlabs/ATISS.
# Authors: Despoina Paschalidou, Amlan Kar, Maria Shugrina, Karsten Kreis,
#          Andreas Geiger, Sanja Fidler
# 

"""Script used to train a ATISS."""
import argparse
import logging
import os
import sys

import numpy as np

import torch
from torch.utils.data import DataLoader

from training_utils import id_generator, save_experiment_params, load_config, yield_forever, load_checkpoints, save_checkpoints

from scene_synthesis.datasets import get_encoded_dataset, filter_function
from scene_synthesis.networks import build_network, optimizer_factory, schedule_factory, adjust_learning_rate
from scene_synthesis.stats_logger import StatsLogger, WandB


def main(argv):
    parser = argparse.ArgumentParser(
        description="Train a generative model on bounding boxes"
    )

    parser.add_argument(
        "config_file",
        help="Path to the file that contains the experiment configuration"
    )
    parser.add_argument(
        "output_directory",
        help="Path to the output directory"
    )
    parser.add_argument(
        "--weight_file",
        default=None,
        help=("The path to a previously trained model to continue"
              " the training from")
    )
    parser.add_argument(
        "--continue_from_epoch",
        default=0,
        type=int,
        help="Continue training from epoch (default=0)"
    )
    parser.add_argument(
        "--n_processes",
        type=int,
        default=0,
        help="The number of processed spawned by the batch provider"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=27,
        help="Seed for the PRNG"
    )
    parser.add_argument(
        "--experiment_tag",
        default=None,
        help="Tag that refers to the current experiment"
    )
    parser.add_argument(
        "--with_wandb_logger",
        action="store_true",
        help="Use wandB for logging the training progress"
    )

    args = parser.parse_args(argv)

    # Disable trimesh's logger
    logging.getLogger("trimesh").setLevel(logging.ERROR)

    # Set the random seed
    np.random.seed(args.seed)
    torch.manual_seed(np.random.randint(np.iinfo(np.int32).max))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(np.random.randint(np.iinfo(np.int32).max))

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print("Running code on", device)

    # Check if output directory exists and if it doesn't create it
    if not os.path.exists(args.output_directory):
        os.makedirs(args.output_directory)

    # Create an experiment directory using the experiment_tag
    if args.experiment_tag is None:
        experiment_tag = id_generator(9)
    else:
        experiment_tag = args.experiment_tag

    experiment_directory = os.path.join(
        args.output_directory,
        experiment_tag
    )
    if not os.path.exists(experiment_directory):
        os.makedirs(experiment_directory)

    # Save the parameters of this run to a file
    save_experiment_params(args, experiment_tag, experiment_directory)
    print("Save experiment statistics in {}".format(experiment_directory))

    # Parse the config file
    config = load_config(args.config_file)

    # ===== 新增：自动修正相对路径 =====
    # 如果在项目根目录运行，配置文件中的 ../ 会导致找不到文件
    for key in ["dataset_directory", "annotation_file", "path_to_invalid_scene_ids", "path_to_invalid_bbox_jids"]:
        if key in config["data"] and isinstance(config["data"][key], str) and config["data"][key].startswith("../"):
            local_path = config["data"][key].replace("../", "./")
            if os.path.exists(local_path):
                config["data"][key] = local_path
    
    if "diffusion_kwargs" in config["network"] and "train_stats_file" in config["network"]["diffusion_kwargs"]:
        path = config["network"]["diffusion_kwargs"]["train_stats_file"]
        if path.startswith("../"):
            local_path = path.replace("../", "./")
            if os.path.exists(local_path):
                config["network"]["diffusion_kwargs"]["train_stats_file"] = local_path
    # ================================

    train_dataset = get_encoded_dataset(
        config["data"],
        filter_function(
            config["data"],
            split=config["training"].get("splits", ["train", "val"])
        ),
        path_to_bounds=None,
        augmentations=config["data"].get("augmentations", None),
        split=config["training"].get("splits", ["train", "val"])
    )
    # Compute the bounds for this experiment, save them to a file in the
    # experiment directory and pass them to the validation dataset
    path_to_bounds = os.path.join(experiment_directory, "bounds.npz")
    np.savez(
        path_to_bounds,
        sizes=train_dataset.bounds["sizes"],
        translations=train_dataset.bounds["translations"],
        angles=train_dataset.bounds["angles"],
        #add objfeats
        objfeats=train_dataset.bounds["objfeats"],
    )
    print("Saved the dataset bounds in {}".format(path_to_bounds))

    validation_dataset = get_encoded_dataset(
        config["data"],
        filter_function(
            config["data"],
            split=config["validation"].get("splits", ["test"])
        ),
        path_to_bounds=path_to_bounds,
        augmentations=None,
        split=config["validation"].get("splits", ["test"])
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"].get("batch_size", 128),
        num_workers=args.n_processes,
        collate_fn=train_dataset.collate_fn,
        shuffle=True
    )
    print("Loaded {} training scenes with {} object types".format(
        len(train_dataset), train_dataset.n_object_types)
    )
    print("Training set has {} bounds".format(train_dataset.bounds))

    val_loader = DataLoader(
        validation_dataset,
        batch_size=config["validation"].get("batch_size", 1),
        num_workers=args.n_processes,
        collate_fn=validation_dataset.collate_fn,
        shuffle=False
    )
    print("Loaded {} validation scenes with {} object types".format(
        len(validation_dataset), validation_dataset.n_object_types)
    )
    print("Validation set has {} bounds".format(validation_dataset.bounds))

    # Make sure that the train_dataset and the validation_dataset have the same
    # number of object categories
    assert train_dataset.object_types == validation_dataset.object_types

    # Build the network architecture to be used for training
    network, train_on_batch, validate_on_batch = build_network(
        train_dataset.feature_size, train_dataset.n_classes,
        config, args.weight_file, device=device
    )
    n_all_params = int(sum([np.prod(p.size()) for p in network.parameters()]))
    n_trainable_params = int(sum([np.prod(p.size()) for p in filter(lambda p: p.requires_grad, network.parameters())]))
    print(f"Number of parameters in {network.__class__.__name__}:  {n_trainable_params} / {n_all_params}")

    # Build an optimizer object to compute the gradients of the parameters
    optimizer = optimizer_factory(config["training"], filter(lambda p: p.requires_grad, network.parameters()) ) 
    # optimizer = optimizer_factory(config["training"], network.parameters() )

    # Load the checkpoints if they exist in the experiment directory
    load_checkpoints(network, optimizer, experiment_directory, args, device)
    # Load the learning rate scheduler 
    lr_scheduler = schedule_factory(config["training"])

    # Initialize the logger
    logger_instance = WandB.instance() if args.with_wandb_logger else StatsLogger.instance()
    if args.with_wandb_logger:
        logger_instance.init(
            config,
            model=network,
            project=config["logger"].get(
                "project", "DiffuScene-Training"
            ),
            name=experiment_tag,
            watch=True,
            log_frequency=10,
            log_gradients=config["logger"].get("log_gradients", False),
            tags=config["logger"].get("tags", ["diffusion"])
        )

    # Log the stats to a file
    StatsLogger.instance().add_output_file(open(
        os.path.join(experiment_directory, "stats.txt"),
        "w"
    ))

    epochs = config["training"].get("epochs", 150)
    steps_per_epoch = config["training"].get("steps_per_epoch", 500)
    save_every = config["training"].get("save_frequency", 10)
    val_every = config["validation"].get("frequency", 100)

    # Do the training
    for i in range(args.continue_from_epoch, epochs):
        # adjust learning rate
        adjust_learning_rate(lr_scheduler, optimizer, i)
        
        # Log learning rate
        current_lr = optimizer.param_groups[0]['lr']
        if args.with_wandb_logger:
            WandB.instance().log_custom_metrics({
                "learning_rate": current_lr,
                "epoch": i + 1
            })

        network.train()
        #for b, sample in zip(range(steps_per_epoch), yield_forever(train_loader)):
        for b, sample in enumerate(train_loader):
            # Move everything to device
            for k, v in sample.items():
                if not isinstance(v, list):
                    sample[k] = v.to(device)
            batch_loss = train_on_batch(network, optimizer, sample, config)
            StatsLogger.instance().print_progress(i+1, b+1, batch_loss)

        if (i % save_every) == 0:
            save_checkpoints(
                i,
                network,
                optimizer,
                experiment_directory,
            )
        StatsLogger.instance().clear()

        if i % val_every == 0:
            print("====> Validation Epoch ====>")
            network.eval()
            for b, sample in enumerate(val_loader):
                # Move everything to device
                for k, v in sample.items():
                    if not isinstance(v, list):
                        sample[k] = v.to(device)
                batch_loss = validate_on_batch(network, sample, config)
                StatsLogger.instance().print_progress(-1, b+1, batch_loss)
            StatsLogger.instance().clear()
            
            # ===== 新增：验证时生成可视化 =====
            if config["validation"].get("gen_visualization", False):
                print("====> Generating visualization ====>")
                try:
                    generate_validation_visualization(
                        network, train_dataset, config, 
                        experiment_directory, epoch=i, device=device
                    )
                except Exception as e:
                    print(f"Warning: Visualization generation failed: {e}")
            
            # ===== 新增：验证时生成PLY =====
            if config["validation"].get("gen_ply", True):
                print("====> Generating PLY from validation ====>")
                try:
                    generate_validation_ply(
                        network, train_dataset, config, 
                        experiment_directory, epoch=i, device=device
                    )
                except Exception as e:
                    print(f"Warning: PLY generation failed: {e}")
            
            print("====> Validation Epoch ====>")
    
    # Finish wandb run
    if args.with_wandb_logger:
        WandB.instance().finish()


def generate_validation_visualization(network, dataset, config, output_dir, epoch, device):
    """
    在验证时生成场景可视化 - 与 generate_diffusion.py 一致的逻辑
    """
    from simple_3dviz import Scene
    from pyrr import Matrix44
    from scene_synthesis.utils import get_textured_objects
    from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
    import utils
    
    vis_dir = os.path.join(output_dir, f"visualizations/epoch_{epoch:05d}")
    os.makedirs(vis_dir, exist_ok=True)
    
    # 加载 3D 模型库
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path_to_3d_models = os.path.join(project_root, "3d_front_processed/threed_future_model_bedroom.pkl")
    if not os.path.exists(path_to_3d_models):
        print(f"Warning: 3D model pkl not found at {path_to_3d_models}")
        return
    objects_dataset = ThreedFutureDataset.from_pickled_dataset(path_to_3d_models)
    
    # 修正模型路径
    model_base_dir = os.path.join(project_root, "dataset/3D-FUTURE-model")
    for obj in objects_dataset.objects:
        obj.path_to_models = model_base_dir

    # 获取类别标签 (包含start/end)
    classes = np.array(dataset.class_labels)
    
    # 渲染设置 - 与 generate_diffusion.py 一致
    scene_top2down = Scene(size=(256, 256), background=[0, 0, 0, 1])
    scene_top2down.up_vector = (0, 0, -1)
    scene_top2down.camera_target = (0, 0, 0)
    scene_top2down.camera_position = (0, 4, 0)
    scene_top2down.light = (0, 4, 0)
    scene_top2down.camera_matrix = Matrix44.orthogonal_projection(
        left=-3.1, right=3.1, bottom=-3.1, top=3.1, near=0.1, far=6
    )
    
    num_sequences = config["validation"].get("vis_num_sequences", 3)
    
    network.eval()
    with torch.no_grad():
        for j in range(num_sequences):
            try:
                # 获取一个房间布局作为条件
                sample = dataset[j % len(dataset)]
                room_layout = sample["room_layout"]
                if isinstance(room_layout, np.ndarray):
                    room_layout = torch.from_numpy(room_layout)
                room_mask = room_layout[None, :, :].to(device)
                
                # 使用 generate_layout (与 generate_diffusion.py 一致)
                bbox_params = network.generate_layout(
                    room_mask=room_mask,
                    num_points=config["network"]["sample_num_points"],
                    point_dim=config["network"]["point_dim"],
                    device=device,
                    clip_denoised=True,
                    batch_seeds=torch.arange(j, j+1),
                )
                
                # bbox_params 是 dict，来自 delete_empty_from_network_samples
                # 需要 post_process 进行 descale
                if isinstance(bbox_params, dict):
                    bbox_params_np = {}
                    for k, v in bbox_params.items():
                        if isinstance(v, torch.Tensor):
                            bbox_params_np[k] = v.cpu().detach().numpy()
                        else:
                            bbox_params_np[k] = v
                    boxes = dataset.post_process(bbox_params_np)
                else:
                    boxes = dataset.post_process(bbox_params)
                
                # 转换为 torch tensor
                for k in boxes.keys():
                    if isinstance(boxes[k], np.ndarray):
                        boxes[k] = torch.from_numpy(boxes[k])
                
                # 确保 sizes 为正数
                if "sizes" in boxes:
                    boxes["sizes"] = torch.abs(boxes["sizes"])
                
                # 构造 bbox_params_t: [class_labels(C-2), translations(3), sizes(3), angles(1)]
                bbox_params_t = torch.cat([
                    boxes["class_labels"],
                    boxes["translations"],
                    boxes["sizes"],
                    boxes["angles"]
                ], dim=-1).cpu().numpy()
                
                # 获取渲染对象
                renderables, trimesh_meshes, model_jids = get_textured_objects(
                    bbox_params_t, objects_dataset, classes, 
                    diffusion=True, no_texture=False
                )
                
                # 渲染并保存
                path_to_image = os.path.join(vis_dir, f"scene_{j:03d}.png")
                utils.render(
                    scene_top2down, renderables, 
                    color=None, mode="shading", frame_path=path_to_image
                )
                print(f"  Generated: {path_to_image}")
                
            except Exception as e:
                print(f"  Failed to render scene {j}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"Visualization saved to {vis_dir}")


def generate_validation_ply(network, dataset, config, output_dir, epoch, device):
    """
    在validation阶段生成PLY文件 - 与 generate_diffusion.py 一致的逻辑
    包含地板生成
    """
    import open3d as o3d
    from scene_synthesis.utils import get_textured_objects
    from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
    from scene_synthesis.datasets import get_raw_dataset, filter_function
    import utils
    import trimesh
    
    # 创建输出目录
    ply_dir = os.path.join(output_dir, f"ply_output/epoch_{epoch:05d}")
    os.makedirs(ply_dir, exist_ok=True)
    
    # 加载 3D 模型库
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path_to_3d_models = os.path.join(project_root, "3d_front_processed/threed_future_model_bedroom.pkl")
    if not os.path.exists(path_to_3d_models):
        print(f"Warning: 3D model pkl not found at {path_to_3d_models}")
        return
    
    try:
        objects_dataset = ThreedFutureDataset.from_pickled_dataset(path_to_3d_models)
    except Exception as e:
        print(f"Warning: Failed to load 3D models: {e}")
        return
    
    # 修正模型路径
    model_base_dir = os.path.join(project_root, "dataset/3D-FUTURE-model")
    for obj in objects_dataset.objects:
        obj.path_to_models = model_base_dir

    # 获取类别标签 (包含start/end)
    classes = np.array(dataset.class_labels)
    
    # 加载原始数据集以获取地板信息
    raw_dataset = None
    try:
        filter_fn = filter_function(config["data"], config["validation"].get("splits", ["test"]))
        raw_dataset = get_raw_dataset(config["data"], filter_fn, split=config["validation"].get("splits", ["test"]))
    except Exception as e:
        print(f"  Warning: Could not load raw dataset for floor: {e}")
    
    # 只生成 1 个场景（加速）
    num_sequences = config["validation"].get("ply_num_sequences", 1)
    
    network.eval()
    with torch.no_grad():
        for j in range(num_sequences):
            try:
                # 获取一个房间布局作为条件
                sample = dataset[j % len(dataset)]
                room_layout = sample["room_layout"]
                if isinstance(room_layout, np.ndarray):
                    room_layout = torch.from_numpy(room_layout)
                room_mask = room_layout[None, :, :].to(device)
                
                # 使用 generate_layout (与 generate_diffusion.py 一致)
                bbox_params = network.generate_layout(
                    room_mask=room_mask,
                    num_points=config["network"]["sample_num_points"],
                    point_dim=config["network"]["point_dim"],
                    device=device,
                    clip_denoised=True,
                    batch_seeds=torch.arange(j, j+1),
                )
                
                # bbox_params 是 dict，来自 delete_empty_from_network_samples
                # 需要 post_process 进行 descale
                if isinstance(bbox_params, dict):
                    bbox_params_np = {}
                    for k, v in bbox_params.items():
                        if isinstance(v, torch.Tensor):
                            bbox_params_np[k] = v.cpu().detach().numpy()
                        else:
                            bbox_params_np[k] = v
                    boxes = dataset.post_process(bbox_params_np)
                else:
                    boxes = dataset.post_process(bbox_params)
                
                # 转换为 torch tensor
                for k in boxes.keys():
                    if isinstance(boxes[k], np.ndarray):
                        boxes[k] = torch.from_numpy(boxes[k])
                
                # 确保 sizes 为正数
                if "sizes" in boxes:
                    boxes["sizes"] = torch.abs(boxes["sizes"])
                
                # 构造 bbox_params_t: [class_labels(C-2), translations(3), sizes(3), angles(1)]
                bbox_params_t = torch.cat([
                    boxes["class_labels"],
                    boxes["translations"],
                    boxes["sizes"],
                    boxes["angles"]
                ], dim=-1).cpu().numpy()
                
                # 获取渲染对象
                _, trimesh_meshes, _ = get_textured_objects(
                    bbox_params_t, objects_dataset, classes, 
                    diffusion=True, no_texture=True
                )
                
                # 生成地板
                floor_mesh = None
                if raw_dataset is not None and len(raw_dataset) > 0:
                    try:
                        scene_idx = j % len(raw_dataset)
                        current_scene = raw_dataset[scene_idx]
                        _, tr_floor = utils.get_floor_plan_white(current_scene)
                        floor_mesh = tr_floor
                    except Exception as e:
                        print(f"  Warning: Failed to generate floor: {e}")
                
                # 合并网格并保存 PLY (包含地板)
                all_meshes = list(trimesh_meshes) if trimesh_meshes else []
                if floor_mesh is not None:
                    all_meshes.append(floor_mesh)
                
                if all_meshes:
                    merged = utils.merge_meshes(all_meshes)
                    ply_path = os.path.join(ply_dir, f"scene_{j:03d}.ply")
                    
                    # 使用 open3d 保存 (trimesh 对象不支持 export)
                    import open3d as o3d
                    import trimesh as tm
                    try:
                        # 尝试直接保存 trimesh 对象
                        merged.export(ply_path, file_type='ply')
                    except (AttributeError, TypeError):
                        # 如果是 open3d 对象或者 export 失败，使用 open3d 保存
                        try:
                            o3d.io.write_triangle_mesh(ply_path, merged)
                        except Exception as e:
                            # 最后的方案：使用 trimesh 的内部方法
                            if isinstance(merged, tm.Trimesh):
                                merged.export(ply_path)
                            else:
                                raise
                    
                    vertices = merged.vertices
                    print(f"  PLY saved: {ply_path}")
                    print(f"    Vertices: {len(vertices)}, Faces: {len(merged.faces)}")
                    print(f"    BBox: X[{vertices[:,0].min():.2f},{vertices[:,0].max():.2f}] "
                          f"Y[{vertices[:,1].min():.2f},{vertices[:,1].max():.2f}] "
                          f"Z[{vertices[:,2].min():.2f},{vertices[:,2].max():.2f}]")
                else:
                    print(f"  Warning: No meshes for scene {j}")
                    
            except Exception as e:
                print(f"  Failed to generate PLY for scene {j}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"PLY files saved to {ply_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
