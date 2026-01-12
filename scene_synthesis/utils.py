
import numpy as np
from PIL import Image
import trimesh

from simple_3dviz import Mesh, Lines
from simple_3dviz.renderables.textured_mesh import Material, TexturedMesh
import seaborn as sns

def get_textured_objects(bbox_params_t, objects_dataset, classes, diffusion=False, no_texture=False, render_bboxes=False):
    # For each one of the boxes replace them with an object
    renderables = []
    lines_renderables = []
    trimesh_meshes = []
    model_jids = []
    
    # Debug: Check if input has negative sizes
    # NOTE: class_labels in bbox_params has C-2 features (excluding start/end tokens)
    # But 'classes' array has C features (including start/end)
    C = len(classes)  # Total classes including start/end
    C_bbox = C - 2    # Actual features in bbox_params class_labels
    if bbox_params_t.shape[1] > 0:
        sizes_slice = bbox_params_t[0, :, C_bbox+3:C_bbox+6]
        if (sizes_slice < 0).any():
            print(f"\n[UTILS INPUT ERROR] Negative sizes detected in bbox_params_t!")
            print(f"  Size range: [{sizes_slice.min():.4f}, {sizes_slice.max():.4f}]")
            print(f"  Negative count: {(sizes_slice < 0).sum()}")
            print(f"  Sample negative sizes (first 3):")
            neg_indices = np.where(sizes_slice < 0)
            for idx in range(min(3, len(neg_indices[0]))):
                obj_idx = neg_indices[0][idx]
                dim_idx = neg_indices[1][idx]
                print(f"    Object {obj_idx}, dim {dim_idx}: {sizes_slice[obj_idx, dim_idx]:.4f}")
    
    if diffusion:
        start, end = 0, bbox_params_t.shape[1]
    else:
        #for autoregressive model, we delete the 'start' and 'end'
        start, end = 1, bbox_params_t.shape[1]-1

    color_palette = np.array(sns.color_palette('hls', len(classes)-2))

    for j in range(start, end):
        # STANDARDIZED INDEXING: [Classes(C-2), Trans(3), Size(3), Angles(1/2)]
        # class_labels in bbox_params has C-2 features (excluding start/end tokens)
        # But 'classes' array has C features
        C = len(classes)  # Total classes including start/end
        C_bbox = C - 2    # Actual features in bbox_params
        
        # 1. Extract Label
        query_label = classes[bbox_params_t[0, j, :C_bbox].argmax(-1)]
        class_index = bbox_params_t[0, j, :C_bbox].argmax(-1)
        
        # Skip start/end tokens or labels without models
        if query_label in ["start", "end", "pad", "unknown"]:
            continue

        # 2. Extract Translation
        translation = bbox_params_t[0, j, C_bbox : C_bbox+3]
        
        # 3. Extract Size (FULL DIMENSIONS) -> Radii
        full_size = bbox_params_t[0, j, C_bbox+3 : C_bbox+6]
        query_size = full_size
        
        # CRITICAL: Ensure all sizes are positive (final safety check)
        # If post_process failed to clip properly, we do it here
        query_size = np.abs(query_size)  # Force positive
        
        # Skip empty/invalid boxes
        if np.all(query_size < 1e-4):
            continue

        # 4. Extract Angle and handle 2D (cos, sin) if present
        angles = bbox_params_t[0, j, C_bbox+6:]
        if len(angles) >= 2:
            # angles = [cos, sin]
            theta = np.arctan2(angles[1], angles[0])
        elif len(angles) == 1:
            theta = angles[0]
        else:
            theta = 0.0

        furniture = objects_dataset.get_closest_furniture_to_box(
            query_label, query_size
        )
        
        if furniture is None:
            continue

        # Ensure class_index is within palette range
        p_idx = min(class_index, color_palette.shape[0] - 1)
        
        raw_mesh = Mesh.from_file(furniture.raw_model_path, color=color_palette[p_idx, :])
        
        # 1. Reset to unit size and center at origin
        m_bbox = raw_mesh.bbox
        m_centroid = (m_bbox[0] + m_bbox[1])/2
        m_extent = (m_bbox[1] - m_bbox[0])/2
        
        # DEBUG: Log the scaling process
        if j < 3:  # Only log first 3 objects
            print(f"\n[SCALING_DEBUG] Object {j}: {query_label}")
            print(f"  query_size (from model): {query_size}")
            print(f"  m_extent (model half-extent): {m_extent}")
        
        # 2. Apply non-uniform scaling to match query_size [Radius]
        scale_factors = query_size / (m_extent + 1e-6)
        
        if j < 3:
            print(f"  scale_factors: {scale_factors}")
        
        # Apply normalization and then target scale
        raw_mesh.affine_transform(t=-m_centroid)
        S_mat = np.diag(scale_factors)
        raw_mesh.affine_transform(R=S_mat)

        # 3. Apply rotation (Y-axis for Y-UP dataset)
        from scipy.spatial.transform import Rotation
        # Create rotation matrix for Y-axis (Yaw)
        R_rot = Rotation.from_euler('y', theta, degrees=False).as_matrix()
        
        raw_mesh.affine_transform(R=R_rot, t=translation)
        renderables.append(raw_mesh)
        
        # DEBUG: Log final mesh size
        if j < 3:
            final_check_bbox = raw_mesh.bbox
            final_check_extent = (final_check_bbox[1] - final_check_bbox[0]) / 2
            print(f"  final_extent (after all transforms): {final_check_extent}")
            print(f"  final_diameter (2x extent): {final_check_extent * 2}")
        
        # Debug: Check for abnormal aspect ratios in the final mesh
        final_bbox = raw_mesh.bbox
        final_extent = (final_bbox[1] - final_bbox[0]) / 2
        aspect_ratio_xy = final_extent[0] / (final_extent[1] + 1e-6)
        aspect_ratio_yz = final_extent[1] / (final_extent[2] + 1e-6)
        
        if aspect_ratio_yz < 0.1 or aspect_ratio_yz > 10.0:
            print(f"[DEBUG] {query_label}: Y-axis aspect ratio unusual!")
            print(f"  Input query_size: {query_size}")
            print(f"  Raw mesh extent: {m_extent}")
            print(f"  Scale factors: {scale_factors}")
            print(f"  Final extent: {final_extent}")
            print(f"  Aspect (Y/Z): {aspect_ratio_yz:.2f}")
            if aspect_ratio_yz < 0.3:
                print(f"  ⚠️ WARNING: Object is extremely flat in Y-axis!")

        if render_bboxes:
            # Create a wireframe box representing the collision volume.
            # query_size is the full dimension (diameter), so we use half-extents.
            hx, hy, hz = query_size
            if query_label in ["double_bed", "single_bed", "kids_bed"]:
                hx *= 0.85 
                hz *= 0.85
            
            # 8 vertices for the bounding box
            v = np.array([
                [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx, -hy,  hz], [-hx, -hy,  hz], 
                [-hx,  hy, -hz], [ hx,  hy, -hz], [ hx,  hy,  hz], [-hx,  hy,  hz]
            ])
            
            # Rotate around Y axis (Yaw) for bounding box visualization
            v_rot = v @ R_rot + translation
            
            # Edges
            indices = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7]
            lines = []
            for i in range(0, len(indices), 2):
                lines.append(v_rot[indices[i]])
                lines.append(v_rot[indices[i+1]])
            
            lines = np.array(lines)
            lines[:, 1] += 0.05
            
            bbox_renderable = Lines(lines, colors=(0.0, 1.0, 0.0, 1.0), width=0.03)
            renderables.append(bbox_renderable)

        # Create a trimesh object for the same mesh in order to save
        # everything as a single scene
        tr_mesh = trimesh.load(furniture.raw_model_path, force="mesh")
        
        # Apply the SAME transformations as simple_3dviz (CRITICAL: same order!)
        # 1. Compute original centroid BEFORE any transformation (like simple_3dviz)
        t_bbox = tr_mesh.bounds
        t_centroid = (t_bbox[0] + t_bbox[1])/2
        t_extent = (t_bbox[1] - t_bbox[0])/2
        
        # 2. Move to origin (matching simple_3dviz: affine_transform(t=-m_centroid))
        tr_mesh.apply_translation(-t_centroid)
        
        # 3. Apply scaling (matching simple_3dviz: affine_transform(R=S_mat))
        tr_mesh.apply_scale(scale_factors)
        
        # Debug: Check trimesh extent BEFORE rotation (before applying transform)
        post_scale_bbox = tr_mesh.bounds
        post_scale_extent = (post_scale_bbox[1] - post_scale_bbox[0])
        
        # Expected extent after scaling: query_size * 2
        query_extent_full = query_size * 2
        extent_diff = np.abs(post_scale_extent - query_extent_full)
        if np.any(extent_diff > 0.1):
            print(f"[DEBUG] {query_label}: Scaling mismatch (before rotation)!")
            print(f"  Expected (from query_size): {query_extent_full}")
            print(f"  Got (after scaling): {post_scale_extent}")
            print(f"  Difference: {extent_diff}")
        
        # 4. Apply rotation and translation
        # simple_3dviz: v_new = v @ R + t   
        # trimesh: v_new = T @ v (Column) -> T[:3,:3] must be R.T
        T_mat = np.eye(4)
        T_mat[:3, :3] = R_rot.T  # Transpose rotation for Trimesh
        T_mat[:3, 3] = translation
        tr_mesh.apply_transform(T_mat)
        
        # Debug: After rotation, check aspect ratios
        final_tr_bbox = tr_mesh.bounds
        final_tr_extent = (final_tr_bbox[1] - final_tr_bbox[0])
        
        if no_texture:
            color = color_palette[class_index, :]
            tr_mesh.visual.vertex_colors = (color[None, :].repeat(tr_mesh.vertices.shape[0], axis=0).reshape(-1, 3) * 255.0).astype(np.uint8)
            tr_mesh.visual.face_colors = (color[None, :].repeat(tr_mesh.faces.shape[0], axis=0).reshape(-1, 3) * 255.0).astype(np.uint8)
        else:
            try:
                tr_mesh.visual.material.image = Image.open(furniture.texture_image_path)
                tr_mesh.visual.vertex_colors = (tr_mesh.visual.to_color()).vertex_colors[:, 0:3]
                print('convert texture to vertex colors')
            except Exception as e:
                print(f"Warning: Texture loading failed: {e}")
        
        trimesh_meshes.append(tr_mesh)
        model_jids.append( (furniture.raw_model_path).split('/')[-2] )

    return renderables, trimesh_meshes, model_jids


def get_textured_objects_based_on_objfeats(bbox_params_t, objects_dataset, classes, diffusion=False, no_texture=False, query_objfeats=None, combine_size=False, render_bboxes=False):
    # For each one of the boxes replace them with an object
    renderables = []
    lines_renderables = []
    trimesh_meshes = []
    model_jids = []

    if diffusion:
        start, end = 0, bbox_params_t.shape[1]
    else:
        #for autoregressive model, we delete the 'start' and 'end'
        start, end = 1, bbox_params_t.shape[1]-1

    color_palette = np.array(sns.color_palette('hls', len(classes)-2))

    for j in range(start, end):
        query_size = bbox_params_t[0, j, -4:-1]
        query_label = classes[bbox_params_t[0, j, :-7].argmax(-1)]
        if combine_size:
            furniture = objects_dataset.get_closest_furniture_to_objfeats_and_size(
                query_label, query_objfeats[0, j], query_size
            )
        else:
            furniture = objects_dataset.get_closest_furniture_to_objfeats(
                query_label, query_objfeats[0, j]
            )

        # Load the furniture and scale it as it is given in the dataset
        if no_texture:
            class_index = bbox_params_t[0, j, :-7].argmax(-1)
            raw_mesh = Mesh.from_file(furniture.raw_model_path, color=color_palette[class_index, :])
        else:
            class_index = bbox_params_t[0, j, :-7].argmax(-1)
            raw_mesh = Mesh.from_file(furniture.raw_model_path, color=color_palette[class_index, :])
            #raw_mesh = TexturedMesh.from_file(furniture.raw_model_path)
        
        # instead of using retrieved object scale, we use predicted size
        raw_bbox_vertices = np.load(furniture.path_to_bbox_vertices, mmap_mode="r") #np.array(raw_mesh.bounding_box.vertices)
        raw_sizes = np.array([
            np.sqrt(np.sum((raw_bbox_vertices[4]-raw_bbox_vertices[0])**2))/2,
            np.sqrt(np.sum((raw_bbox_vertices[2]-raw_bbox_vertices[0])**2))/2,
            np.sqrt(np.sum((raw_bbox_vertices[1]-raw_bbox_vertices[0])**2))/2
        ])
        raw_mesh.scale(query_size / raw_sizes)
        #print('raw mesh sizes is {}, and the desired size is {}, the computed scale is {}'.format(raw_sizes, query_size, query_size/raw_sizes))

        # Compute the centroid of the vertices in order to match the
        # bbox (because the prediction only considers bboxes)
        bbox = raw_mesh.bbox
        centroid = (bbox[0] + bbox[1])/2

        # Extract the predicted affine transformation to position the
        # mesh
        translation = bbox_params_t[0, j, -7:-4]
        theta = bbox_params_t[0, j, -1]
        R = np.zeros((3, 3))
        R[0, 0] = np.cos(theta)
        R[0, 2] = -np.sin(theta)
        R[2, 0] = np.sin(theta)
        R[2, 2] = np.cos(theta)
        R[1, 1] = 1.

        # Apply rotation and translation
        raw_mesh.affine_transform(R=R, t=translation)
        renderables.append(raw_mesh)

        if render_bboxes:
            # Create a wireframe box representing the collision volume.
            sx, sy, sz = query_size
            
            # Vertex order: 0-3 Bottom (y=-sy), 4-7 Top (y=sy)
            v = np.array([
                [-sx, -sy, -sz], [ sx, -sy, -sz], [ sx, -sy,  sz], [-sx, -sy,  sz], # bottom layer
                [-sx,  sy, -sz], [ sx,  sy, -sz], [ sx,  sy,  sz], [-sx,  sy,  sz]  # top layer
            ])
            
            # Rotate around Y axis
            v_rot = np.zeros_like(v)
            v_rot[:, 0] = v[:, 0] * np.cos(theta) - v[:, 2] * np.sin(theta)
            v_rot[:, 1] = v[:, 1]
            v_rot[:, 2] = v[:, 0] * np.sin(theta) + v[:, 2] * np.cos(theta)
            v_rot += translation
            
            indices = [
                0, 1, 1, 2, 2, 3, 3, 0, # bottom plane
                4, 5, 5, 6, 6, 7, 7, 4, # top plane
                0, 4, 1, 5, 2, 6, 3, 7  # vertical posts
            ]
            lines = []
            for i in range(0, len(indices), 2):
                lines.append(v_rot[indices[i]])
                lines.append(v_rot[indices[i+1]])
            
            lines = np.array(lines)
            lines[:, 1] += 0.05 # Shift 5cm up to float above the furniture
            
            bbox_renderable = Lines(lines, colors=(0.0, 1.0, 0.0, 1.0), width=0.03)
            renderables.append(bbox_renderable)

        # Create a trimesh object for the same mesh in order to save
        # everything as a single scene
        tr_mesh = trimesh.load(furniture.raw_model_path, force="mesh")
        if no_texture:
            color=color_palette[class_index, :]
            tr_mesh.visual.vertex_colors = (color[None, :].repeat(tr_mesh.vertices.shape[0], axis=0).reshape(-1, 3) * 255.0).astype(np.uint8)
            tr_mesh.visual.face_colors = (color[None, :].repeat(tr_mesh.faces.shape[0], axis=0).reshape(-1, 3) * 255.0).astype(np.uint8)
        else:
            tr_mesh.visual.material.image = Image.open(
                furniture.texture_image_path
            )
            tr_mesh.visual.vertex_colors = (tr_mesh.visual.to_color()).vertex_colors[:, 0:3]
        # tr_mesh.vertices *= furniture.scale
        # use the calculated scale from query size and retrieved object size :
        tr_mesh.vertices *= (query_size / raw_sizes)
        tr_mesh.vertices -= centroid
        tr_mesh.vertices[...] = tr_mesh.vertices.dot(R) + translation
        trimesh_meshes.append(tr_mesh)
        model_jids.append( (furniture.raw_model_path).split('/')[-2] )

    return renderables, trimesh_meshes, model_jids



def get_floor_plan(scene, floor_textures):
    """Return the floor plan of the scene as a trimesh mesh and a simple-3dviz
    TexturedMesh."""
    vertices, faces = scene.floor_plan
    vertices = vertices - scene.floor_plan_centroid
    uv = np.copy(vertices[:, [0, 2]])
    uv -= uv.min(axis=0)
    uv /= 0.3  # repeat every 30cm
    texture = np.random.choice(floor_textures)

    floor = TexturedMesh.from_faces(
        vertices=vertices,
        uv=uv,
        faces=faces,
        material=Material.with_texture_image(texture)
    )

    tr_floor = trimesh.Trimesh(
        np.copy(vertices), np.copy(faces), process=False
    )
    tr_floor.visual = trimesh.visual.TextureVisuals(
        uv=np.copy(uv),
        material=trimesh.visual.material.SimpleMaterial(
            image=Image.open(texture)
        )
    )

    return floor, tr_floor
