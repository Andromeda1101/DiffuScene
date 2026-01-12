"""
Interactive text-based scene generation script.
Provides a clean command-line interface for continuous scene generation from text descriptions.
"""

import argparse
import os
import logging
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from training_utils import load_config
from utils import floor_plan_from_scene, export_scene

from scene_synthesis.datasets import filter_function, get_dataset_raw_and_encoded
from scene_synthesis.datasets.threed_front import ThreedFront
from scene_synthesis.datasets.threed_future_dataset import ThreedFutureDataset
from scene_synthesis.networks import build_network
from scene_synthesis.utils import get_textured_objects, get_textured_objects_based_on_objfeats

from simple_3dviz import Scene
from pyrr import Matrix44
from utils import render as render_top2down
from utils import merge_meshes
import open3d as o3d


class InteractiveSceneGenerator:
    """Interactive scene generator with text input."""
    
    def __init__(self, args, config, device):
        self.args = args
        self.config = config
        self.device = device
        self.total_generations = 0
        self.session_start_time = datetime.now()
        
        # Load datasets
        self._load_datasets()
        
        # Build network
        self._build_network()
        
        # Setup rendering
        if args.render_top2down:
            self._setup_rendering()
    
    def _load_datasets(self):
        """Load required datasets."""
        print("Loading datasets...")
        
        # Load raw and encoded dataset
        self.raw_dataset, self.train_dataset = get_dataset_raw_and_encoded(
            self.config["data"],
            filter_fn=filter_function(
                self.config["data"],
                split=self.config["training"].get("splits", ["train", "val"])
            ),
            split=self.config["training"].get("splits", ["train", "val"])
        )
        
        # Load 3D models
        self.objects_dataset = ThreedFutureDataset.from_pickled_dataset(
            self.args.path_to_pickled_3d_futute_models
        )
        
        # Override model base paths
        if hasattr(self.objects_dataset, "objects"):
            base_dir = self.args.path_to_3d_future_models_dir
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), base_dir)) \
                if not os.path.isabs(base_dir) else base_dir
            for oi in self.objects_dataset.objects:
                setattr(oi, "path_to_models", base_dir)
        
        print(f"✓ Loaded {len(self.objects_dataset)} 3D-FUTURE models")
        
        # Load test dataset
        self.raw_dataset, self.dataset = get_dataset_raw_and_encoded(
            self.config["data"],
            filter_fn=filter_function(
                self.config["data"],
                split=self.config["validation"].get("splits", ["test"])
            ),
            split=self.config["validation"].get("splits", ["test"])
        )
        
        print(f"✓ Loaded {len(self.dataset)} scenes with {self.dataset.n_object_types} object types")
        
        self.classes = np.array(self.dataset.class_labels)
    
    def _build_network(self):
        """Build and load the neural network."""
        print("Building network...")
        
        self.network, _, _ = build_network(
            self.dataset.feature_size,
            self.dataset.n_classes,
            self.config,
            self.args.weight_file,
            device=self.device
        )
        self.network.eval()
        
        print("✓ Network loaded and ready")
    
    def _setup_rendering(self):
        """Setup rendering scene."""
        if self.args.without_floor:
            self.scene_top2down = Scene(size=(256, 256), background=[1,1,1,1])
        else:
            self.scene_top2down = Scene(size=(256, 256), background=[0,0,0,1])
        
        self.scene_top2down.up_vector = (0, 0, -1)
        self.scene_top2down.camera_target = (0, 0, 0)
        self.scene_top2down.camera_position = (0, 4, 0)
        self.scene_top2down.light = (0, 4, 0)
        self.scene_top2down.camera_matrix = Matrix44.orthogonal_projection(
            left=-3.1, right=3.1,
            bottom=-3.1, top=3.1,
            near=0.1, far=6
        )
    
    def get_text_input(self):
        """Get text input from user."""
        print("\n" + "="*80)
        print("Enter Scene Description")
        print("="*80)
        print("Type your scene description (or 'quit'/'exit'/'q' to stop):")
        print("Example: 'A cozy bedroom with a large bed and nightstands'")
        print("-"*80)
        
        text = input("> ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            return None
        
        if not text:
            print("⚠ Warning: Empty input. Please enter a description.")
            return self.get_text_input()
        
        return text
    
    def generate_scene(self, text_description, output_dir, seq_idx):
        """Generate a single scene from text description."""
        
        # Select random scene for floor plan or use specified one
        if self.args.scene_id:
            scene_idx = None
            for i, di in enumerate(self.raw_dataset):
                if str(di.scene_id) == self.args.scene_id:
                    scene_idx = i
                    break
            if scene_idx is None:
                scene_idx = np.random.choice(len(self.dataset))
        else:
            scene_idx = np.random.choice(len(self.dataset))
        
        current_scene = self.raw_dataset[scene_idx]
        
        # Get floor plan
        floor_plan, tr_floor, room_mask = floor_plan_from_scene(
            current_scene,
            self.args.path_to_floor_plan_textures,
            no_texture=self.args.no_texture
        )
        
        # Generate layout
        bbox_params = self.network.generate_layout(
            room_mask=room_mask.to(self.device),
            num_points=self.config["network"]["sample_num_points"],
            point_dim=self.config["network"]["point_dim"],
            text=text_description,
            device=self.device,
            clip_denoised=self.args.clip_denoised,
            batch_seeds=torch.arange(self.total_generations, self.total_generations + 1),
        )
        
        # Post-process
        boxes = self.dataset.post_process(bbox_params)
        bbox_params_t = torch.cat([
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ], dim=-1).cpu().numpy()
        
        # Get textured objects
        if self.args.retrive_objfeats:
            objfeats = boxes["objfeats"].cpu().numpy()
            renderables, trimesh_meshes, model_jids = get_textured_objects_based_on_objfeats(
                bbox_params_t, self.objects_dataset, self.classes, diffusion=True,
                no_texture=self.args.no_texture, query_objfeats=objfeats
            )
        else:
            renderables, trimesh_meshes, model_jids = get_textured_objects(
                bbox_params_t, self.objects_dataset, self.classes, diffusion=True,
                no_texture=self.args.no_texture
            )
        
        if not self.args.without_floor:
            renderables += floor_plan
            trimesh_meshes += tr_floor
        
        # Save outputs
        image_filename = None
        mesh_filename = None
        
        # Render image
        if self.args.render_top2down:
            image_filename = f"seq_{seq_idx:03d}_{current_scene.scene_id}.png"
            path_to_image = os.path.join(output_dir, image_filename)
            render_top2down(
                self.scene_top2down,
                renderables,
                color=None,
                mode="shading",
                frame_path=path_to_image,
            )
        
        # Save mesh
        if self.args.save_mesh and trimesh_meshes is not None:
            mesh_filename = f"seq_{seq_idx:03d}_{current_scene.scene_id}{self.args.mesh_format}"
            path_to_mesh = os.path.join(output_dir, mesh_filename)
            whole_scene_mesh = merge_meshes(trimesh_meshes)
            o3d.io.write_triangle_mesh(path_to_mesh, whole_scene_mesh)
        
        return {
            'scene_id': str(current_scene.scene_id),
            'num_objects': int(bbox_params_t.shape[1] if len(bbox_params_t.shape) == 3 else bbox_params_t.shape[0]),
            'image_filename': image_filename,
            'mesh_filename': mesh_filename,
        }
    
    def save_generation_record(self, output_dir, record_data):
        """Save generation record."""
        record_file = os.path.join(output_dir, "generation_records.jsonl")
        
        with open(record_file, 'a', encoding='utf-8') as f:
            json.dump(record_data, f, ensure_ascii=False)
            f.write('\n')
    
    def run_interactive_session(self):
        """Run interactive generation session."""
        print("\n" + "="*80)
        print("🎨 Interactive Scene Generation System")
        print("="*80)
        print("✓ Models loaded successfully!")
        print("✓ Ready to generate scenes from your descriptions")
        print("\nType 'quit', 'exit', or 'q' to end the session")
        print("="*80 + "\n")
        
        while True:
            # Get text input
            text_description = self.get_text_input()
            
            if text_description is None:
                break
            
            # Confirm generation
            print(f"\n📝 Text: \"{text_description}\"")
            print(f"🔢 Generating {self.args.n_sequences} variation(s)...")
            print("-"*80)
            
            # Create output directory for this input
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_text = "".join(c if c.isalnum() or c in (' ', '_') else '_' 
                               for c in text_description[:50])
            safe_text = safe_text.strip().replace(' ', '_')
            
            text_output_dir = os.path.join(
                self.args.output_directory,
                f"{timestamp}_{safe_text}"
            )
            os.makedirs(text_output_dir, exist_ok=True)
            
            # Save input text
            input_text_file = os.path.join(text_output_dir, "input_text.txt")
            with open(input_text_file, 'w', encoding='utf-8') as f:
                f.write(text_description)
            
            generation_start_time = datetime.now()
            
            # Generate scenes
            for seq_i in range(self.args.n_sequences):
                print(f"  [{seq_i + 1}/{self.args.n_sequences}] Generating...", end=" ", flush=True)
                
                result = self.generate_scene(text_description, text_output_dir, seq_i)
                
                # Save record
                record_data = {
                    'timestamp': generation_start_time.isoformat(),
                    'session_generation_index': self.total_generations,
                    'sequence_index': seq_i,
                    'input_text': text_description,
                    'scene_id': result['scene_id'],
                    'num_objects': result['num_objects'],
                    'output_image': result['image_filename'],
                    'output_mesh': result['mesh_filename'],
                    'output_directory': text_output_dir,
                }
                self.save_generation_record(self.args.output_directory, record_data)
                
                print(f"✓ Done")
                if result['image_filename']:
                    print(f"      Image: {result['image_filename']}")
                if result['mesh_filename']:
                    print(f"      Mesh:  {result['mesh_filename']}")
                
                self.total_generations += 1
            
            generation_end_time = datetime.now()
            duration = (generation_end_time - generation_start_time).total_seconds()
            
            print(f"\n✅ Completed in {duration:.2f}s")
            print(f"📁 Output: {text_output_dir}")
        
        # Session summary
        self._print_session_summary()
    
    def _print_session_summary(self):
        """Print session summary."""
        session_end_time = datetime.now()
        session_duration = (session_end_time - self.session_start_time).total_seconds()
        
        print("\n" + "="*80)
        print("📊 Session Summary")
        print("="*80)
        print(f"Total scenes generated: {self.total_generations}")
        print(f"Session duration: {session_duration:.2f} seconds")
        print(f"Average time per scene: {session_duration/max(self.total_generations, 1):.2f}s")
        print(f"Results saved to: {self.args.output_directory}")
        print("="*80)
        print("\n👋 Thank you for using the interactive scene generator!")
        print()


def main(argv):
    parser = argparse.ArgumentParser(
        description="Interactive text-based scene generation"
    )
    
    parser.add_argument(
        "config_file",
        help="Path to the experiment configuration file"
    )
    parser.add_argument(
        "output_directory",
        help="Path to the output directory"
    )
    parser.add_argument(
        "path_to_pickled_3d_futute_models",
        help="Path to the 3D-FUTURE model meshes"
    )
    parser.add_argument(
        "--path_to_3d_future_models_dir",
        default="../dataset/3D-FUTURE-model",
        help="Directory containing 3D-FUTURE models"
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
        default=3,
        type=int,
        help="Number of variations to generate per text input"
    )
    parser.add_argument(
        "--scene_id",
        default=None,
        help="Specific scene ID to use for floor plan (optional)"
    )
    parser.add_argument(
        "--render_top2down",
        action="store_true",
        help="Render top-down view"
    )
    parser.add_argument(
        "--without_floor",
        action="store_true",
        help="Remove the floor plane"
    )
    parser.add_argument(
        "--no_texture",
        action="store_true",
        help="Remove textures"
    )
    parser.add_argument(
        "--save_mesh",
        action="store_true",
        help="Save mesh files"
    )
    parser.add_argument(
        "--mesh_format",
        type=str,
        default=".ply",
        help="Mesh format (.ply, .obj, etc.)"
    )
    parser.add_argument(
        "--clip_denoised",
        action="store_true",
        help="Clip denoised values"
    )
    parser.add_argument(
        "--retrive_objfeats",
        action="store_true",
        help="Retrieve most similar object features"
    )
    
    args = parser.parse_args(argv)
    
    # Disable trimesh logger
    logging.getLogger("trimesh").setLevel(logging.ERROR)
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Running on: {device}")
    
    # Create output directory
    os.makedirs(args.output_directory, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config_file)
    
    # Adjust encoding for evaluation
    if 'text' in config["data"]["encoding_type"]:
        if 'textfix' not in config["data"]["encoding_type"]:
            config["data"]["encoding_type"] = config["data"]["encoding_type"].replace('text', 'textfix')
    
    if "no_prm" not in config["data"]["encoding_type"]:
        config["data"]["encoding_type"] = config["data"]["encoding_type"] + "_no_prm"
    
    print(f"📝 Encoding type: {config['data']['encoding_type']}")
    
    # Create and run interactive generator
    generator = InteractiveSceneGenerator(args, config, device)
    generator.run_interactive_session()


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
