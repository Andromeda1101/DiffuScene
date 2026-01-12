"""
Post-processing utilities for generated scenes to ensure furniture stays within room bounds.
"""

import torch
import numpy as np


def clip_furniture_to_room_bounds(bbox_params, room_bound=-1.0, room_bound_max=1.0, margin=0.05):
    """
    Clip generated furniture to stay within room bounds.
    
    Args:
        bbox_params: Dictionary with keys including 'translations' and 'sizes'
        room_bound: Minimum room boundary (default -1.0)
        room_bound_max: Maximum room boundary (default 1.0)
        margin: Safety margin to keep furniture away from walls (default 0.05)
    
    Returns:
        Clipped bbox_params with translations adjusted to keep objects within bounds
    """
    # Make a copy to avoid modifying the original
    clipped_params = {}
    for key in bbox_params.keys():
        if isinstance(bbox_params[key], torch.Tensor):
            clipped_params[key] = bbox_params[key].clone()
        else:
            clipped_params[key] = bbox_params[key].copy() if hasattr(bbox_params[key], 'copy') else bbox_params[key]
    
    translations = clipped_params['translations']
    sizes = clipped_params['sizes']
    
    # Convert to numpy if needed for calculation
    if isinstance(translations, torch.Tensor):
        trans_np = translations.cpu().numpy()
        sizes_np = sizes.cpu().numpy()
        is_torch = True
    else:
        trans_np = np.array(translations)
        sizes_np = np.array(sizes)
        is_torch = False
    
    # Calculate object bounds
    # translations shape: (B, N, 3), sizes shape: (B, N, 3)
    if trans_np.ndim == 3:
        B, N, C = trans_np.shape
        for b in range(B):
            for n in range(N):
                center = trans_np[b, n, :2]  # Only care about XZ in top-down view
                size = sizes_np[b, n, :2]
                
                # Min and max coordinates of the object
                obj_min = center - size / 2
                obj_max = center + size / 2
                
                # Apply margin
                effective_room_min = room_bound + margin
                effective_room_max = room_bound_max - margin
                
                # Clip the center position to keep the object within bounds
                new_center = np.clip(center, effective_room_min + size / 2, effective_room_max - size / 2)
                
                # Update translation
                trans_np[b, n, :2] = new_center
    else:
        # 2D case (B, 3)
        center = trans_np[:, :2]
        size = sizes_np[:, :2]
        
        obj_min = center - size / 2
        obj_max = center + size / 2
        
        effective_room_min = room_bound + margin
        effective_room_max = room_bound_max - margin
        
        new_center = np.clip(center, effective_room_min + size / 2, effective_room_max - size / 2)
        trans_np[:, :2] = new_center
    
    # Convert back to original type
    if is_torch:
        clipped_params['translations'] = torch.from_numpy(trans_np).to(translations.device).to(translations.dtype)
    else:
        clipped_params['translations'] = trans_np
    
    return clipped_params


def filter_invalid_objects(bbox_params, min_size=0.1):
    """
    Remove objects that are too small (likely invalid).
    
    Args:
        bbox_params: Dictionary with keys including 'sizes'
        min_size: Minimum acceptable object size (default 0.1)
    
    Returns:
        Filtered bbox_params
    """
    filtered_params = {}
    for key in bbox_params.keys():
        if isinstance(bbox_params[key], torch.Tensor):
            filtered_params[key] = bbox_params[key].clone()
        else:
            filtered_params[key] = bbox_params[key].copy() if hasattr(bbox_params[key], 'copy') else bbox_params[key]
    
    sizes = filtered_params['sizes']
    
    if isinstance(sizes, torch.Tensor):
        sizes_np = sizes.cpu().numpy()
        is_torch = True
    else:
        sizes_np = np.array(sizes)
        is_torch = False
    
    # Calculate volume of each object
    if sizes_np.ndim == 3:
        # (B, N, 3)
        volume = np.prod(sizes_np, axis=-1)  # (B, N)
        # Keep objects with volume > min_size^3
        valid_mask = volume > (min_size ** 3)
        
        # Filter all arrays
        for key in filtered_params.keys():
            if key in ['class_labels', 'translations', 'sizes', 'angles', 'objfeats', 'objfeats_32', 'objectness']:
                if isinstance(filtered_params[key], torch.Tensor):
                    filtered_params[key] = filtered_params[key][valid_mask]
                else:
                    filtered_params[key] = filtered_params[key][valid_mask]
    
    return filtered_params


def apply_post_processing(bbox_params, config=None):
    """
    Apply all post-processing steps to generated bbox_params.
    
    Args:
        bbox_params: Dictionary with generated bbox parameters
        config: Optional configuration dictionary
    
    Returns:
        Post-processed bbox_params
    """
    # Step 1: Clip to room bounds
    room_bound = config.get('room_bound', -1.0) if config else -1.0
    room_bound_max = config.get('room_bound_max', 1.0) if config else 1.0
    margin = config.get('boundary_margin', 0.05) if config else 0.05
    
    processed_params = clip_furniture_to_room_bounds(
        bbox_params,
        room_bound=room_bound,
        room_bound_max=room_bound_max,
        margin=margin
    )
    
    # Step 2: Resolve collisions (optional, more aggressive)
    resolve_collisions = config.get('resolve_collisions', False) if config else False
    if resolve_collisions:
        processed_params = resolve_object_collisions(
            processed_params,
            max_iterations=config.get('collision_iterations', 10) if config else 10
        )
    
    return processed_params


def resolve_object_collisions(bbox_params, max_iterations=10, push_factor=0.1):
    """
    Iteratively resolve object collisions by pushing overlapping objects apart.
    
    Args:
        bbox_params: Dictionary with keys including 'translations' and 'sizes'
        max_iterations: Maximum number of iterations for collision resolution
        push_factor: Factor to control how much to push objects apart
    
    Returns:
        bbox_params with collisions resolved
    """
    resolved_params = {}
    for key in bbox_params.keys():
        if isinstance(bbox_params[key], torch.Tensor):
            resolved_params[key] = bbox_params[key].clone()
        else:
            resolved_params[key] = bbox_params[key].copy() if hasattr(bbox_params[key], 'copy') else bbox_params[key]
    
    translations = resolved_params['translations']
    sizes = resolved_params['sizes']
    
    # Convert to numpy
    if isinstance(translations, torch.Tensor):
        trans_np = translations.cpu().numpy()
        sizes_np = sizes.cpu().numpy()
        is_torch = True
        original_device = translations.device
        original_dtype = translations.dtype
    else:
        trans_np = np.array(translations)
        sizes_np = np.array(sizes)
        is_torch = False
    
    if trans_np.ndim == 3:
        B, N, _ = trans_np.shape
        
        for b in range(B):
            for _ in range(max_iterations):
                has_collision = False
                
                for i in range(N):
                    for j in range(i + 1, N):
                        # Calculate overlap in XZ plane (top-down view)
                        center_i = trans_np[b, i, :2]
                        center_j = trans_np[b, j, :2]
                        size_i = sizes_np[b, i, :2]
                        size_j = sizes_np[b, j, :2]
                        
                        # Distance between centers
                        diff = center_i - center_j
                        dist = np.abs(diff)
                        
                        # Minimum required distance
                        min_dist = (size_i + size_j) / 2 + 0.02  # Small margin
                        
                        # Check for overlap in both X and Z
                        overlap = min_dist - dist
                        if (overlap > 0).all():
                            has_collision = True
                            
                            # Push objects apart
                            push_dir = diff / (np.linalg.norm(diff) + 1e-6)
                            push_amount = overlap.max() * push_factor
                            
                            trans_np[b, i, :2] += push_dir * push_amount
                            trans_np[b, j, :2] -= push_dir * push_amount
                
                if not has_collision:
                    break
        
        # Re-clip to room bounds after resolving collisions
        for b in range(B):
            for n in range(N):
                center = trans_np[b, n, :2]
                size = sizes_np[b, n, :2]
                
                effective_room_min = -1.0 + 0.05
                effective_room_max = 1.0 - 0.05
                
                new_center = np.clip(center, effective_room_min + size / 2, effective_room_max - size / 2)
                trans_np[b, n, :2] = new_center
    
    # Convert back
    if is_torch:
        resolved_params['translations'] = torch.from_numpy(trans_np).to(original_device).to(original_dtype)
    else:
        resolved_params['translations'] = trans_np
    
    return resolved_params

