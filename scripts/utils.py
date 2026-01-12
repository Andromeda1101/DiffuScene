import os
from turtle import color

import numpy as np
import torch
from PIL import Image
from pyrr import Matrix44

from simple_3dviz import Mesh, Scene
from simple_3dviz.renderables.textured_mesh import Material, TexturedMesh
from simple_3dviz.utils import save_frame
from simple_3dviz.behaviours.misc import LightToCamera
from simple_3dviz.behaviours.io import SaveFrames
from simple_3dviz.utils import render as render_simple_3dviz

from scene_synthesis.utils import get_textured_objects, get_textured_objects_based_on_objfeats
import trimesh
import torch
import open3d as o3d
import pyvista as pv

class DirLock(object):
    def __init__(self, dirpath):
        self._dirpath = dirpath
        self._acquired = False

    @property
    def is_acquired(self):
        return self._acquired

    def acquire(self):
        if self._acquired:
            return
        try:
            os.mkdir(self._dirpath)
            self._acquired = True
        except FileExistsError:
            pass

    def release(self):
        if not self._acquired:
            return
        try:
            os.rmdir(self._dirpath)
            self._acquired = False
        except FileNotFoundError:
            self._acquired = False
        except OSError:
            pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


def ensure_parent_directory_exists(filepath):
    os.makedirs(filepath, exist_ok=True)


def floor_plan_renderable(room, color=(1.0, 1.0, 1.0, 1.0)):
    vertices, faces = room.floor_plan
    # Center the floor
    vertices -= room.floor_plan_centroid
    # Return a simple-3dviz renderable
    return Mesh.from_faces(vertices, faces, color)


def floor_plan_from_scene(
    scene,
    path_to_floor_plan_textures,
    without_room_mask=False,
    no_texture=False,
):
    if not without_room_mask:
        room_mask = torch.from_numpy(
            np.transpose(scene.room_mask[None, :, :, 0:1], (0, 3, 1, 2))
        )
    else:
        room_mask = None
    # Also get a renderable for the floor plan
    if no_texture:
        floor, tr_floor = get_floor_plan_white(scene)
    else:
        floor, tr_floor = get_floor_plan(
            scene,
            [
                os.path.join(path_to_floor_plan_textures, fi)
                for fi in os.listdir(path_to_floor_plan_textures)
            ]
        )
    return [floor], [tr_floor], room_mask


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


def get_textured_objects_in_scene(scene, ignore_lamps=False):
    renderables = []
    for furniture in scene.bboxes:
        model_path = furniture.raw_model_path
        if not model_path.endswith("obj"):
            import pdb
            pdb.set_trace()

        # Load the furniture and scale it as it is given in the dataset
        raw_mesh = TexturedMesh.from_file(model_path)
        raw_mesh.scale(furniture.scale)

        # Compute the centroid of the vertices in order to match the
        # bbox (because the prediction only considers bboxes)
        bbox = raw_mesh.bbox
        centroid = (bbox[0] + bbox[1])/2

        # Extract the predicted affine transformation to position the mesh
        translation = furniture.centroid(offset=-scene.centroid)
        theta = furniture.z_angle
        R = np.zeros((3, 3))
        R[0, 0] = np.cos(theta)
        R[0, 2] = -np.sin(theta)
        R[2, 0] = np.sin(theta)
        R[2, 2] = np.cos(theta)
        R[1, 1] = 1.

        # Apply the transformations in order to correctly position the mesh
        raw_mesh.affine_transform(t=-centroid)
        raw_mesh.affine_transform(R=R, t=translation)
        renderables.append(raw_mesh)
    return renderables


## render floor with white background , not texture
def get_floor_plan_white(scene):
    """Return the floor plan of the scene as a trimesh mesh and a simple-3dviz Mesh."""
    vertices, faces = scene.floor_plan
    vertices = vertices - scene.floor_plan_centroid
    floor = Mesh.from_faces(
        vertices=vertices,
        faces=faces,
        colors=np.ones((len(vertices), 3))*[1.0, 1.0, 1.0],
    )

    tr_floor = trimesh.Trimesh(
        np.copy(vertices), np.copy(faces), process=False
    )

    # trimesh.visual.face_colors
    tr_floor.visual.vertex_colors = (np.ones((len(vertices), 3)) * 255).astype(np.uint8)

    return floor, tr_floor


def get_colored_objects_in_scene(scene, colors, ignore_lamps=False):
    renderables = []
    for furniture, c in zip(scene.bboxes, colors):
        model_path = furniture.raw_model_path
        if not model_path.endswith("obj"):
            import pdb
            pdb.set_trace()

        # Load the furniture and scale it as it is given in the dataset
        raw_mesh = Mesh.from_file(model_path, color=c)
        raw_mesh.scale(furniture.scale)

        # Compute the centroid of the vertices in order to match the
        # bbox (because the prediction only considers bboxes)
        bbox = raw_mesh.bbox
        centroid = (bbox[0] + bbox[1])/2

        # Extract the predicted affine transformation to position the
        # mesh
        translation = furniture.centroid(offset=-scene.centroid)
        theta = furniture.z_angle
        R = np.zeros((3, 3))
        R[0, 0] = np.cos(theta)
        R[0, 2] = -np.sin(theta)
        R[2, 0] = np.sin(theta)
        R[2, 2] = np.cos(theta)
        R[1, 1] = 1.

        # Apply the transformations in order to correctly position the mesh
        raw_mesh.affine_transform(t=-centroid)
        raw_mesh.affine_transform(R=R, t=translation)
        renderables.append(raw_mesh)
    return renderables



def render(scene, renderables, color, mode, frame_path=None):
    if color is not None:
        try:
            color[0][0]
        except TypeError:
            color = [color]*len(renderables)
    else:
        color = [None]*len(renderables)

    scene.clear()
    for r, c in zip(renderables, color):
        if isinstance(r, Mesh) and c is not None:
            r.mode = mode
            r.colors = c
        scene.add(r)
    scene.render()
    if frame_path is not None:
        save_frame(frame_path, scene.frame)

    return np.copy(scene.frame)


def scene_from_args(args):
    # Create the scene and the behaviour list for simple-3dviz
    scene = Scene(size=args.window_size, background=args.background)
    scene.up_vector = args.up_vector
    scene.camera_target = args.camera_target
    scene.camera_position = args.camera_position
    scene.light = args.camera_position
    scene.camera_matrix = Matrix44.orthogonal_projection(
        left=-args.room_side, right=args.room_side,
        bottom=-args.room_side, top=args.room_side,
        near=0.1, far=6
    )
    return scene


def export_scene(output_directory, trimesh_meshes, names=None):
    if names is None:
        names = [
            "object_{:03d}.obj".format(i) for i in range(len(trimesh_meshes))
        ]
    mtl_names = [
        "material_{:03d}".format(i) for i in range(len(trimesh_meshes))
    ]

    for i, m in enumerate(trimesh_meshes):
        obj_out, tex_out = trimesh.exchange.obj.export_obj(
            m,
            return_texture=True
        )

        with open(os.path.join(output_directory, names[i]), "w") as f:
            f.write(obj_out.replace("material0", mtl_names[i]))

        # No material and texture to rename
        if tex_out is None:
            continue

        mtl_key = next(k for k in tex_out.keys() if k.endswith(".mtl"))
        path_to_mtl_file = os.path.join(output_directory, mtl_names[i]+".mtl")
        with open(path_to_mtl_file, "wb") as f:
            f.write(
                tex_out[mtl_key].replace(
                    b"material0", mtl_names[i].encode("ascii")
                )
            )
        tex_key = next(k for k in tex_out.keys() if not k.endswith(".mtl"))
        tex_ext = os.path.splitext(tex_key)[1]
        path_to_tex_file = os.path.join(output_directory, mtl_names[i]+tex_ext)
        with open(path_to_tex_file, "wb") as f:
            f.write(tex_out[tex_key])


def merge_meshes(meshes):
    # Compute total number of vertices and faces.
    num_vertices = 0
    num_triangles = 0
    num_vertex_colors = 0
    for i in range(len(meshes)):
        num_vertices += np.asarray(meshes[i].vertices).shape[0]
        num_triangles += np.asarray(meshes[i].faces).shape[0]
        # Handle both vertex colors and textured meshes
        if hasattr(meshes[i].visual, 'vertex_colors'):
            num_vertex_colors += np.asarray(meshes[i].visual.vertex_colors/255.0).shape[0]
        else:
            # For textured meshes, use vertex count
            num_vertex_colors += np.asarray(meshes[i].vertices).shape[0]

    # Merge vertices and faces.
    vertices = np.zeros((num_vertices, 3), dtype=np.float64)
    triangles = np.zeros((num_triangles, 3), dtype=np.int32)
    vertex_colors = np.zeros((num_vertex_colors, 3), dtype=np.float64)

    vertex_offset = 0
    triangle_offset = 0
    vertex_color_offset = 0
    for i in range(len(meshes)):
        current_vertices = np.asarray(meshes[i].vertices)
        current_triangles = np.asarray(meshes[i].faces)
        
        # Handle both vertex colors and textured meshes
        if hasattr(meshes[i].visual, 'vertex_colors'):
            current_vertex_colors = np.asarray(meshes[i].visual.vertex_colors/255.0)
        else:
            # For textured meshes, use a default color
            current_vertex_colors = np.ones((current_vertices.shape[0], 3)) * 0.7

        vertices[vertex_offset:vertex_offset + current_vertices.shape[0]] = current_vertices
        triangles[triangle_offset:triangle_offset + current_triangles.shape[0]] = current_triangles + vertex_offset
        vertex_colors[vertex_color_offset:vertex_color_offset + current_vertex_colors.shape[0]] = current_vertex_colors[:, 0:3] if current_vertex_colors.shape[1] >= 3 else current_vertex_colors

        vertex_offset += current_vertices.shape[0]
        triangle_offset += current_triangles.shape[0]
        vertex_color_offset += current_vertex_colors.shape[0]

    # Create a merged mesh object.
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles))
    mesh.paint_uniform_color([1, 0, 0])
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    return mesh


def print_predicted_labels(dataset, boxes):
    object_types = np.array(dataset.object_types)
    box_id = boxes["class_labels"][0, 1:-1].argmax(-1)
    labels = object_types[box_id.cpu().numpy()].tolist()
    print("The predicted scene contains {}".format(labels))


def poll_specific_class(dataset):
    label = input(
        "Select an object class from {}\n".format(dataset.object_types)
    )
    if label in dataset.object_types:
        return dataset.object_types.index(label)
    else:
        return None


def make_network_input(current_boxes, indices):
    def _prepare(x):
        return torch.from_numpy(x[None].astype(np.float32))

    return dict(
        class_labels=_prepare(current_boxes["class_labels"][indices]),
        translations=_prepare(current_boxes["translations"][indices]),
        sizes=_prepare(current_boxes["sizes"][indices]),
        angles=_prepare(current_boxes["angles"][indices])
    )


def render_to_folder(
    args,
    folder,
    filename,
    dataset,
    objects_dataset,
    tr_floor,
    floor_plan,
    scene,
    scene_top2down,
    bbox_params,
    add_start_end=False,
    diffusion=False,
):
    boxes = dataset.post_process(bbox_params)
    bbox_params_t = torch.cat(
        [
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ],
        dim=-1
    ).cpu()

    if add_start_end:
        bbox_params_t = torch.cat([
            torch.zeros(1, 1, bbox_params_t.shape[2]),
            bbox_params_t,
            torch.zeros(1, 1, bbox_params_t.shape[2]),
        ], dim=1)

    if args.retrive_objfeats:
        objfeats = boxes["objfeats"].cpu().numpy()
        print('shape retrieval based on obj latent feats')
        decoded_surf = None
        renderables, trimesh_meshes, model_jids = get_textured_objects_based_on_objfeats(
            bbox_params_t.numpy(), objects_dataset, np.array(dataset.class_labels), diffusion=diffusion, no_texture=args.no_texture,
            query_objfeats=objfeats, #query_surfs=decoded_surf, 
        )
    else:
        renderables, trimesh_meshes, model_jids = get_textured_objects(
            bbox_params_t.numpy(), objects_dataset, np.array(dataset.class_labels), diffusion=diffusion,  no_texture=args.no_texture,
        )

    if not args.without_floor:
        renderables += floor_plan
        trimesh_meshes += tr_floor
        
    
    if args.save_mesh:
        path_to_objs = os.path.join(args.output_directory, folder)
        if not os.path.exists(path_to_objs):
            os.mkdir(path_to_objs)
            
        if args.no_texture:
            # save whole scene as a single mesh
            path_to_scene = os.path.join(args.output_directory, folder, filename+args.mesh_format)
            whole_scene_mesh = merge_meshes( trimesh_meshes )
            o3d.io.write_triangle_mesh(path_to_scene, whole_scene_mesh)
        else:
            path_to_scene = os.path.join(path_to_objs, filename)
            if not os.path.exists(path_to_scene):
                os.mkdir(path_to_scene)
            export_scene(path_to_scene, trimesh_meshes)

    
    path_to_image_folder = os.path.join(args.output_directory, folder)
    if not os.path.exists(path_to_image_folder):
        os.mkdir(path_to_image_folder)
    path_to_image = os.path.join(args.output_directory, folder, filename + "_render.png")
    
    if args.render_top2down:
        # render_top2down is render:
        render(
            scene_top2down,
            renderables,
            color=None,
            mode="shading",
            frame_path=path_to_image,
        )
    else:
        behaviours = [
            LightToCamera(),
            SaveFrames(path_to_image, 1)
        ]
        render_simple_3dviz(
            renderables,
            behaviours=behaviours,
            size=args.window_size,
            camera_position=args.camera_position,
            camera_target=args.camera_target,
            up_vector=args.up_vector,
            background=args.background,
            n_frames=args.n_frames,
            scene=scene
        )


def render_scene_from_bbox_params(
    args,
    bbox_params,
    dataset,
    objects_dataset,
    classes,
    floor_plan,
    tr_floor,
    scene,
    scene_top2down,
    path_to_image,
    path_to_objs,
    filename,
    network_objae=None,
    device=None,
    diffusion=False,
):
    boxes = dataset.post_process(bbox_params)
    print_predicted_labels(dataset, boxes)
    bbox_params_t = torch.cat(
        [
            boxes["class_labels"],
            boxes["translations"],
            boxes["sizes"],
            boxes["angles"]
        ],
        dim=-1
    ).cpu().numpy()
    
    if args.retrive_objfeats:
        objfeats = boxes["objfeats"].cpu().numpy()
        # if args.retrive_surface:
        #     print('shape retrieval based on decoded surface')
        #     B, N, C = boxes["objfeats"].shape
        #     with torch.no_grad():
        #         decoded_surf = network_objae.decode(boxes["objfeats"].to(device).float().reshape(B*N, C))
        #         assert decoded_surf.shape[-1] == 3
        #         decoded_surf = decoded_surf.reshape(B, N, -1, 3)
        #         decoded_surf = decoded_surf.cpu().numpy()
        # else:
        #     print('shape retrieval based on obj latent feats')
        #     decoded_surf = None

        renderables, trimesh_meshes, model_jids = get_textured_objects_based_on_objfeats(
            bbox_params_t, objects_dataset, classes, diffusion=diffusion, no_texture=args.no_texture,
            query_objfeats=objfeats, 
            # query_surfs=decoded_surf, 
        )
    else:
        renderables, trimesh_meshes, model_jids = get_textured_objects(
            bbox_params_t, objects_dataset, classes, diffusion=diffusion, no_texture=args.no_texture,
        )
        
    if not args.without_floor:
        renderables += floor_plan
        trimesh_meshes += tr_floor

    # Do the rendering
    if args.render_top2down:
        #render_top2down is render:
        render(
            scene_top2down,
            renderables,
            color=None,
            mode="shading",
            frame_path=path_to_image,
        )
    else:
        behaviours = [
            LightToCamera(),
            SaveFrames(path_to_image+".png", 1)
        ]
        render_simple_3dviz(
            renderables,
            behaviours=behaviours,
            size=args.window_size,
            camera_position=args.camera_position,
            camera_target=args.camera_target,
            up_vector=args.up_vector,
            background=args.background,
            n_frames=args.n_frames,
            scene=scene
        )
        
    if args.save_mesh:
        if trimesh_meshes is not None:
            if not os.path.exists(path_to_objs):
                os.mkdir(path_to_objs)
            # Create a trimesh scene and export it
            if args.no_texture:
                path_to_scene = os.path.join(path_to_objs, filename+args.mesh_format)
                whole_scene_mesh = merge_meshes( trimesh_meshes )
                o3d.io.write_triangle_mesh(path_to_scene, whole_scene_mesh)
            else:
                path_to_scene = os.path.join(path_to_objs, filename)
                if not os.path.exists(path_to_scene):
                    os.mkdir(path_to_scene)
                export_scene(path_to_scene, trimesh_meshes)
                
                
## calcalte iou
def axis_aligned_bbox_overlaps_3d(bboxes1,
                                  bboxes2,
                                  mode='iou',
                                  is_aligned=False,
                                  eps=1e-6):
    """Calculate overlap between two set of axis aligned 3D bboxes. If
        ``is_aligned`` is ``False``, then calculate the overlaps between each bbox
        of bboxes1 and bboxes2, otherwise the overlaps between each aligned pair of
        bboxes1 and bboxes2.
        Args:
            bboxes1 (Tensor): shape (B, m, 6) in <x1, y1, z1, x2, y2, z2>
                format or empty.
            bboxes2 (Tensor): shape (B, n, 6) in <x1, y1, z1, x2, y2, z2>
                format or empty.
                B indicates the batch dim, in shape (B1, B2, ..., Bn).
                If ``is_aligned`` is ``True``, then m and n must be equal.
            mode (str): "iou" (intersection over union) or "giou" (generalized
                intersection over union).
            is_aligned (bool, optional): If True, then m and n must be equal.
                Defaults to False.
            eps (float, optional): A value added to the denominator for numerical
                stability. Defaults to 1e-6.
        Returns:
            Tensor: shape (m, n) if ``is_aligned`` is False else shape (m,)
    """

    assert mode in ['iou', 'giou'], f'Unsupported mode {mode}'
    # Either the boxes are empty or the length of boxes's last dimension is 6
    assert (bboxes1.size(-1) == 6 or bboxes1.size(0) == 0)
    assert (bboxes2.size(-1) == 6 or bboxes2.size(0) == 0)

    # Batch dim must be the same
    # Batch dim: (B1, B2, ... Bn)
    assert bboxes1.shape[:-2] == bboxes2.shape[:-2]
    batch_shape = bboxes1.shape[:-2]

    rows = bboxes1.size(-2)
    cols = bboxes2.size(-2)
    if is_aligned:
        assert rows == cols

    if rows * cols == 0:
        if is_aligned:
            return bboxes1.new(batch_shape + (rows, ))
        else:
            return bboxes1.new(batch_shape + (rows, cols))

    area1 = (bboxes1[..., 3] -
             bboxes1[..., 0]) * (bboxes1[..., 4] - bboxes1[..., 1]) * (
                 bboxes1[..., 5] - bboxes1[..., 2])
    area2 = (bboxes2[..., 3] -
             bboxes2[..., 0]) * (bboxes2[..., 4] - bboxes2[..., 1]) * (
                 bboxes2[..., 5] - bboxes2[..., 2])

    if is_aligned:
        lt = torch.max(bboxes1[..., :3], bboxes2[..., :3])  # [B, rows, 3]
        rb = torch.min(bboxes1[..., 3:], bboxes2[..., 3:])  # [B, rows, 3]

        wh = (rb - lt).clamp(min=0)  # [B, rows, 2]
        overlap = wh[..., 0] * wh[..., 1] * wh[..., 2]

        if mode in ['iou', 'giou']:
            union = area1 + area2 - overlap
        else:
            union = area1
        if mode == 'giou':
            enclosed_lt = torch.min(bboxes1[..., :3], bboxes2[..., :3])
            enclosed_rb = torch.max(bboxes1[..., 3:], bboxes2[..., 3:])
    else:
        lt = torch.max(bboxes1[..., :, None, :3],
                       bboxes2[..., None, :, :3])  # [B, rows, cols, 3]
        rb = torch.min(bboxes1[..., :, None, 3:],
                       bboxes2[..., None, :, 3:])  # [B, rows, cols, 3]

        wh = (rb - lt).clamp(min=0)  # [B, rows, cols, 3]
        overlap = wh[..., 0] * wh[..., 1] * wh[..., 2]

        if mode in ['iou', 'giou']:
            union = area1[..., None] + area2[..., None, :] - overlap
        if mode == 'giou':
            enclosed_lt = torch.min(bboxes1[..., :, None, :3],
                                    bboxes2[..., None, :, :3])
            enclosed_rb = torch.max(bboxes1[..., :, None, 3:],
                                    bboxes2[..., None, :, 3:])

    eps = union.new_tensor([eps])
    union = torch.max(union, eps)
    ious = overlap / union
    # make the diagonal line to zero
    assert rows == cols
    for i in range(rows):
        overlap[:, i, i] = 0.0
    overlap_sum = overlap.sum(dim=[1, 2]) / 2.0
    area_sum = (area1.sum(dim=1) + area2.sum(dim=1)) / 2.0 - overlap_sum
    overlap_ratio = overlap_sum / area_sum
    if mode in ['iou']:
        return ious, overlap_ratio
    # calculate gious
    enclose_wh = (enclosed_rb - enclosed_lt).clamp(min=0)
    enclose_area = enclose_wh[..., 0] * enclose_wh[..., 1] * enclose_wh[..., 2]
    enclose_area = torch.max(enclose_area, eps)
    gious = ious - (enclose_area - union) / enclose_area
    return gious

def computer_intersection(trimeshes, judge_mesh_intersec=False):
    box_list = []
    for i in range(len(trimeshes)):
        box = trimeshes[i].bounding_box.bounds.reshape(-1)
        box_list.append(box)
    
    if len(box_list) >1:
        box_array = np.stack(box_list, axis=0).astype(np.float32)
    else:
        return len(trimeshes), 1, 0, 0, 0
    
    box_tensor = torch.from_numpy(box_array[None, ])
    box_iou, overlap_ratio = axis_aligned_bbox_overlaps_3d(box_tensor, box_tensor)
    
    box_iou = box_iou.squeeze(0).cpu().numpy()

    iou_list = []
    insec_list = []
    for i in range(len(trimeshes)):
        for j in range(i+1, len(trimeshes)):
            if box_iou[i, j] > 0.0:
                if judge_mesh_intersec:
                    s1, s2 = pv.wrap(trimeshes[i]), pv.wrap(trimeshes[j])
                    intersection, s1_split, s2_split = s1.intersection(s2)
                    if intersection.n_verts >0 and intersection.n_faces >0:
                        iou_list.append(box_iou[i, j])
                        insec_list.append(1)
                    else:
                        iou_list.append(0)
                        insec_list.append(0)
                else:
                    iou_list.append(box_iou[i, j])
                    insec_list.append(1)
            else:
                iou_list.append(0)
                insec_list.append(0)
    # return num_of_objects, number of pairs, avg iou (iou sum / pairs), avg intersection numbers ( intersec sum/ pairs)
    return len(trimeshes), len(iou_list), float(sum(iou_list))/len(iou_list), float(sum(insec_list))/len(iou_list), overlap_ratio.item()

def judge_if_symmetry(box1, box2, size_diff=0.1, pos_diff=0.1):
    center1, size1 = (box1[3:6] + box1[0:3])/2.0,  (box1[3:6] - box1[0:3])/2.0
    center2, size2 = (box2[3:6] + box2[0:3])/2.0,  (box2[3:6] - box2[0:3])/2.0
    
    if np.abs(size1-size2).max() < size_diff:
        if abs(center1[0]-center2[0]) < pos_diff or abs(center1[2]-center2[2]) < pos_diff:
            return True
        else:
            return False
    else:
        return False


def computer_symmetry(trimeshes, class_labels, model_jids=None):
    num_symmetry = 0
    box_list = []
    num_verts_list = []
    num_faces_list = []
    for i in range(len(trimeshes)):
        box = trimeshes[i].bounding_box.bounds.reshape(-1)
        box_list.append(box)
        num_verts_list.append(len(trimeshes[i].vertices))
        num_faces_list.append(len(trimeshes[i].faces))


    if len(box_list) <=1:
        return 0
    else:
        for i in range(len(trimeshes)):
            box1 = box_list[i]
            class1 = class_labels[i].argmax(-1)
            for j in range(i+1, len(trimeshes)):
                box2 = box_list[j]
                class2 = class_labels[j].argmax(-1)

                if model_jids is not None:
                    if class1 == class2 and model_jids[i] == model_jids[j]:
                        if judge_if_symmetry(box1, box2):
                            num_symmetry += 1
                else:
                    if class1 == class2 and num_verts_list[i] == num_verts_list[j] and num_faces_list[i] == num_faces_list[j]:
                        if judge_if_symmetry(box1, box2):
                            num_symmetry += 1
                
    return num_symmetry


def save_object_info_json(bbox_params_t, classes, model_jids, output_path):
    """
    保存物体信息到JSON文件
    
    Args:
        bbox_params_t: numpy array, shape (N, feature_dim) or (B, N, feature_dim) 包含物体的参数
            格式: [class_labels(probability), translations(3), sizes(3), angles(1)]
        classes: numpy array, 类别标签列表（可能包含start和end）
        model_jids: list, 检索到的模型ID列表
        output_path: str, JSON文件保存路径
    """
    import json
    
    # Handle batch dimension if present
    if len(bbox_params_t.shape) == 3:
        # Shape is (B, N, feature_dim), take first batch
        bbox_params_t = bbox_params_t[0]
    
    objects_info = []
    
    # bbox_params_t shape: (N, feature_dim)
    # 需要确定class_labels的实际维度
    # 先尝试从bbox_params_t的形状推断
    
    # 固定维度：translation(3) + size(3) + angle(1) = 7
    fixed_dims = 7
    
    # 推断class_labels的维度
    if bbox_params_t.shape[1] > fixed_dims:
        n_class_labels = bbox_params_t.shape[1] - fixed_dims
    else:
        # 如果维度不够，说明数据有问题
        print(f"Warning: bbox_params_t shape {bbox_params_t.shape} is too small, skipping")
        return []
    
    # 过滤掉 start 和 end，获取实际类别
    actual_classes = [c for c in classes if c not in ['start', 'end']]
    
    # 确保类别数量匹配
    if len(actual_classes) != n_class_labels:
        # 如果不匹配，使用推断出的维度创建类别列表
        print(f"Warning: actual_classes length ({len(actual_classes)}) != n_class_labels ({n_class_labels})")
        print(f"Using first {min(n_class_labels, len(actual_classes))} classes from actual_classes")
        # 如果actual_classes不够，用索引填充
        if len(actual_classes) < n_class_labels:
            actual_classes = actual_classes + [f"class_{i}" for i in range(len(actual_classes), n_class_labels)]
        else:
            actual_classes = actual_classes[:n_class_labels]
    
    for i in range(bbox_params_t.shape[0]):
        # 提取物体参数
        obj_params = bbox_params_t[i]
        
        # 解析参数 (class_label, translation_x, translation_y, translation_z, size_x, size_y, size_z, angle)
        class_probs = obj_params[:n_class_labels]
        class_idx = int(np.argmax(class_probs))
        
        # 边界检查
        if class_idx >= len(actual_classes):
            print(f"Warning: class_idx {class_idx} >= len(actual_classes) {len(actual_classes)}, using last class")
            class_idx = len(actual_classes) - 1
        
        translation = obj_params[n_class_labels:n_class_labels+3].tolist()
        size = obj_params[n_class_labels+3:n_class_labels+6].tolist()
        angle = obj_params[n_class_labels+6:n_class_labels+7].tolist() if n_class_labels+6 < len(obj_params) else [0.0]
        
        # 安全地提取类别概率值
        try:
            class_prob_value = float(class_probs[class_idx])
        except (TypeError, ValueError):
            # 如果是数组，取第一个元素
            class_prob_value = float(np.array(class_probs[class_idx]).flat[0])
        
        obj_info = {
            "object_id": i,
            "class_label": actual_classes[class_idx] if class_idx < len(actual_classes) else "unknown",
            "class_index": int(class_idx),
            "class_probability": class_prob_value,
            "translation": {
                "x": float(translation[0]),
                "y": float(translation[1]),
                "z": float(translation[2])
            },
            "size": {
                "x": float(size[0]),
                "y": float(size[1]),
                "z": float(size[2])
            },
            "rotation_angle": float(angle[0]) if angle else 0.0,
            "model_jid": model_jids[i] if i < len(model_jids) else "unknown"
        }
        objects_info.append(obj_info)
    
    # 保存到JSON文件
    with open(output_path, 'w') as f:
        json.dump({
            "num_objects": len(objects_info),
            "objects": objects_info
        }, f, indent=2)
    
    return objects_info


def save_progressive_data_json(bbox_params_list, model_jids_list, timesteps_list, scene_id, scene_idx, output_path, additional_config=None):
    """
    Save progressive generation data with all timesteps in a single JSON file
    
    Args:
        bbox_params_list: list of numpy arrays, bbox parameters for each timestep
        model_jids_list: list of lists, model IDs for each timestep
        timesteps_list: list of timesteps
        scene_id: scene identifier
        scene_idx: scene index
        output_path: str, JSON file save path
        additional_config: dict, optional additional configuration to save
    """
    import json
    
    # Prepare config section
    config = {
        "scene_id": str(scene_id),
        "scene_idx": int(scene_idx),
        "num_timesteps": len(timesteps_list),
        "total_timesteps": int(max(timesteps_list)) if timesteps_list else 0
    }
    
    # Add any additional config
    if additional_config:
        config.update(additional_config)
    
    # Prepare data section
    data = []
    for timestep, bbox_params, model_jids in zip(timesteps_list, bbox_params_list, model_jids_list):
        # Handle batch dimension if present
        if len(bbox_params.shape) == 3:
            bbox_params = bbox_params[0]
        
        timestep_data = {
            "timestep": int(timestep),
            "num_objects": int(bbox_params.shape[0]),
            "bbox_params_t": bbox_params.tolist(),  # Convert numpy array to list
            "model_jids": model_jids
        }
        data.append(timestep_data)
    
    # Combine config and data
    output_data = {
        "config": config,
        "data": data
    }
    
    # Save to JSON file
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Saved progressive data with {len(data)} timesteps to: {output_path}")
    return output_data


def create_video_from_frames(frame_paths, output_video_path, fps=5):
    """
    将图像帧序列合成为MP4视频
    
    Args:
        frame_paths: list of str, 按时间顺序排列的图像文件路径列表
        output_video_path: str, 输出视频文件路径
        fps: int, 视频帧率（每秒帧数）
    """
    try:
        import cv2
        use_opencv = True
    except ImportError:
        try:
            import imageio
            use_opencv = False
        except ImportError:
            print("Warning: Neither opencv-python nor imageio is installed. Cannot create video.")
            return False
    
    if not frame_paths:
        print("Warning: No frames to create video.")
        return False
    
    if use_opencv:
        # 使用OpenCV创建视频
        # 读取第一帧以获取尺寸
        first_frame = cv2.imread(frame_paths[0])
        if first_frame is None:
            print(f"Error: Cannot read frame {frame_paths[0]}")
            return False
        
        height, width, layers = first_frame.shape
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path)
            if frame is not None:
                video.write(frame)
            else:
                print(f"Warning: Cannot read frame {frame_path}")
        
        video.release()
        print(f"Video saved to: {output_video_path}")
        return True
    else:
        # 使用imageio创建视频
        frames = []
        for frame_path in frame_paths:
            try:
                frames.append(imageio.imread(frame_path))
            except Exception as e:
                print(f"Warning: Cannot read frame {frame_path}: {e}")
        
        if frames:
            imageio.mimsave(output_video_path, frames, fps=fps)
            print(f"Video saved to: {output_video_path}")
            return True
        else:
            print("Error: No valid frames to create video.")
            return False


def save_ply_mesh(trimesh_meshes, output_ply_path):
    """
    将trimesh网格列表合并并保存为PLY格式
    
    Args:
        trimesh_meshes: list of trimesh.Trimesh, 网格对象列表
        output_ply_path: str, 输出PLY文件路径
    
    Returns:
        bool: 保存是否成功
    """
    try:
        if not trimesh_meshes:
            print("Warning: No meshes to save.")
            return False
        
        # 使用merge_meshes函数合并所有网格
        merged_mesh = merge_meshes(trimesh_meshes)
        
        # 保存为PLY格式
        o3d.io.write_triangle_mesh(output_ply_path, merged_mesh, write_ascii=False)
        
        return True
    except Exception as e:
        print(f"Error saving PLY file: {e}")
        return False


def save_ply_point_cloud(trimesh_meshes, output_ply_path, num_points=50000):
    """
    将trimesh网格列表转换为点云并保存为PLY格式
    
    Args:
        trimesh_meshes: list of trimesh.Trimesh, 网格对象列表
        output_ply_path: str, 输出PLY文件路径
        num_points: int, 采样的点数
    
    Returns:
        bool: 保存是否成功
    """
    try:
        if not trimesh_meshes:
            print("Warning: No meshes to save.")
            return False
        
        # 合并所有网格
        merged_mesh = merge_meshes(trimesh_meshes)
        
        # 从网格采样点云
        pcd = merged_mesh.sample_points_uniformly(number_of_points=num_points)
        
        # 保存点云为PLY格式
        o3d.io.write_point_cloud(output_ply_path, pcd, write_ascii=False)
        
        return True
    except Exception as e:
        print(f"Error saving PLY point cloud: {e}")
        return False


def create_ply_sequence_from_meshes(mesh_list, output_dir, scene_id, scene_idx, save_as_point_cloud=False, num_points=50000):
    """
    从trimesh网格列表序列创建PLY文件序列
    
    Args:
        mesh_list: list of list of trimesh.Trimesh, 每个时间步的网格列表
        output_dir: str, 输出目录
        scene_id: str, 场景ID
        scene_idx: int, 场景索引
        save_as_point_cloud: bool, 是否保存为点云格式（True）或网格格式（False）
        num_points: int, 如果保存为点云，采样的点数
    
    Returns:
        list: 保存的PLY文件路径列表
    """
    os.makedirs(output_dir, exist_ok=True)
    ply_paths = []
    
    for step_idx, trimesh_meshes in enumerate(mesh_list):
        ply_filename = "{}_scene{:03d}_step{:04d}.ply".format(
            scene_id, scene_idx, step_idx
        )
        ply_path = os.path.join(output_dir, ply_filename)
        
        if save_as_point_cloud:
            success = save_ply_point_cloud(trimesh_meshes, ply_path, num_points)
        else:
            success = save_ply_mesh(trimesh_meshes, ply_path)
        
        if success:
            ply_paths.append(ply_path)
            print(f"  Saved PLY step {step_idx}/{len(mesh_list)-1}: {ply_path}")
        else:
            print(f"  Failed to save PLY step {step_idx}")
    
    print(f"Created {len(ply_paths)} PLY files in: {output_dir}")
    return ply_paths


def create_animated_ply_from_meshes(mesh_list, output_ply_path, save_as_point_cloud=False, num_points=50000, add_timestep_info=True):
    """
    将所有时间步的网格合并到单个PLY文件中，每个时间步作为独立的对象组
    可以在Blender等3D软件中作为动画关键帧使用
    
    Args:
        mesh_list: list of list of trimesh.Trimesh, 每个时间步的网格列表
        output_ply_path: str, 输出PLY文件路径
        save_as_point_cloud: bool, 是否保存为点云格式
        num_points: int, 点云采样数
        add_timestep_info: bool, 是否在顶点中添加时间步信息
    
    Returns:
        bool: 保存是否成功
    """
    try:
        import numpy as np
        
        if not mesh_list:
            print("Warning: No meshes to save.")
            return False
        
        print(f"Merging {len(mesh_list)} timesteps into single PLY file...")
        
        all_vertices = []
        all_triangles = []
        all_colors = []
        all_timesteps = []
        vertex_offset = 0
        
        for step_idx, trimesh_meshes in enumerate(mesh_list):
            if not trimesh_meshes:
                continue
                
            # 合并当前时间步的所有网格
            merged_mesh = merge_meshes(trimesh_meshes)
            
            if save_as_point_cloud:
                # 采样点云
                pcd = merged_mesh.sample_points_uniformly(number_of_points=num_points)
                vertices = np.asarray(pcd.points)
                colors = np.asarray(pcd.colors) if pcd.has_colors() else np.ones((len(vertices), 3)) * 0.7
                
                # 对于点云，不需要三角形
                all_vertices.append(vertices)
                all_colors.append(colors)
                
            else:
                # 网格模式
                vertices = np.asarray(merged_mesh.vertices)
                triangles = np.asarray(merged_mesh.triangles)
                colors = np.asarray(merged_mesh.vertex_colors) if merged_mesh.has_vertex_colors() else np.ones((len(vertices), 3)) * 0.7
                
                # 调整三角形索引
                adjusted_triangles = triangles + vertex_offset
                
                all_vertices.append(vertices)
                all_triangles.append(adjusted_triangles)
                all_colors.append(colors)
                vertex_offset += len(vertices)
            
            # 记录时间步信息
            timestep_array = np.full(len(vertices), step_idx, dtype=np.float32)
            all_timesteps.append(timestep_array)
            
            print(f"  Processed timestep {step_idx}/{len(mesh_list)-1}")
        
        # 合并所有数据
        final_vertices = np.vstack(all_vertices)
        final_colors = np.vstack(all_colors)
        final_timesteps = np.hstack(all_timesteps)
        
        print(f"Total vertices: {len(final_vertices)}")
        
        if save_as_point_cloud:
            # 创建点云
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(final_vertices)
            pcd.colors = o3d.utility.Vector3dVector(final_colors)
            
            # 保存
            o3d.io.write_point_cloud(output_ply_path, pcd, write_ascii=False)
            
        else:
            # 创建网格
            final_triangles = np.vstack(all_triangles)
            print(f"Total triangles: {len(final_triangles)}")
            
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(final_vertices)
            mesh.triangles = o3d.utility.Vector3iVector(final_triangles)
            mesh.vertex_colors = o3d.utility.Vector3dVector(final_colors)
            mesh.compute_vertex_normals()
            
            # 保存
            o3d.io.write_triangle_mesh(output_ply_path, mesh, write_ascii=False)
        
        # 同时保存时间步信息到配套的JSON文件
        if add_timestep_info:
            json_path = output_ply_path.replace('.ply', '_timesteps.json')
            import json
            timestep_info = {
                'num_timesteps': len(mesh_list),
                'total_vertices': len(final_vertices),
                'vertices_per_timestep': [len(v) for v in all_vertices],
                'format': 'point_cloud' if save_as_point_cloud else 'mesh'
            }
            with open(json_path, 'w') as f:
                json.dump(timestep_info, f, indent=2)
            print(f"Saved timestep info to: {json_path}")
        
        print(f"Successfully saved animated PLY to: {output_ply_path}")
        file_size = os.path.getsize(output_ply_path) / (1024 * 1024)
        print(f"File size: {file_size:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"Error creating animated PLY: {e}")
        import traceback
        traceback.print_exc()
        return False
