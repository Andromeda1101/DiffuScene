import trimesh
import numpy as np

class ExactCollisionManager:
    """
    Validation-only collision manager.
    Falls back to sampling and SAT if python-fcl is missing.
    """
    def __init__(self):
        self.objects = {} # name -> {'mesh': mesh, 'class': cls, 'type': 'box'|'complex'}
        self.use_fcl = False
        try:
            # Try to init manager to see if FCL exists
            _ = trimesh.collision.CollisionManager()
            self.use_fcl = True
        except (ValueError, ImportError):
            print("! ExactCollisionManager: python-fcl not found. Using custom sampling fallback.")
            self.use_fcl = False
            self.manager = None
        
        if self.use_fcl:
            self.manager = trimesh.collision.CollisionManager()

    def add_object(self, name, mesh, class_name):
        is_bed = "bed" in class_name.lower()
        
        # Store for manual fallback
        self.objects[name] = {
            'mesh': mesh,
            'class': class_name,
            'is_bed': is_bed,
            # Compute OBB for "others" or even for bed (as simple check)
            'obb': mesh.bounding_box_oriented
        }
        
        if self.use_fcl:
            if is_bed:
                try:
                    geom = mesh.convex_hull
                except:
                    geom = mesh
            else:
                geom = mesh.bounding_box_oriented
            self.manager.add_object(name, geom)

    def check_collisions(self):
        if self.use_fcl:
            return self.manager.in_collision_internal(return_names=True, return_data=True)
        else:
            return self._manual_collision_check()

    def _manual_collision_check(self):
        # pair-wise check
        names = list(self.objects.keys())
        collisions = []
        is_collision = False
        
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                n1, n2 = names[i], names[j]
                obj1, obj2 = self.objects[n1], self.objects[n2]
                
                # Broad phase: AABB (manual check)
                min1, max1 = obj1['mesh'].bounds
                min2, max2 = obj2['mesh'].bounds
                
                overlap = np.all(np.maximum(min1, min2) < np.minimum(max1, max2))
                if not overlap:
                    continue
                
                # Narrow phase
                # Case 1: Both are simple (OBB-OBB check)
                if not obj1['is_bed'] and not obj2['is_bed']:
                    if self._obb_intersects_obb(obj1['obb'], obj2['obb']):
                        collisions.append({n1, n2})
                        is_collision = True
                
                # Case 2: At least one is Bed (Complex)
                # Check Local Point Containment + Reverse OBB check
                else:
                    bed_obj = obj1 if obj1['is_bed'] else obj2
                    other_obj = obj2 if obj1['is_bed'] else obj1
                    
                    if other_obj['is_bed']: 
                        # Both beds
                         if self._check_mesh_vs_obb(bed_obj['mesh'], other_obj['obb']) or \
                            self._check_mesh_vs_obb(other_obj['mesh'], bed_obj['obb']):
                             collisions.append({n1, n2})
                             is_collision = True
                    else:
                        # Bed vs Box
                        # Check: Bed points in Box
                        if self._check_mesh_vs_obb(bed_obj['mesh'], other_obj['obb']):
                            collisions.append({n1, n2})
                            is_collision = True
                    
        return is_collision, collisions

    def _obb_intersects_obb(self, obb1, obb2):
        # Sample points on OBB1 faces
        pts1, _ = trimesh.sample.sample_surface(obb1, 256) 
        # Check if in OBB2
        inv_t2 = np.linalg.inv(obb2.transform)
        pts_local = trimesh.transform_points(pts1, inv_t2)
        extents = obb2.extents / 2.0
        in_bounds = np.all(np.abs(pts_local) <= (extents + 1e-4), axis=1)
        if np.any(in_bounds): return True
        
        # Symmetric check
        pts2, _ = trimesh.sample.sample_surface(obb2, 256)
        inv_t1 = np.linalg.inv(obb1.transform)
        pts_local_1 = trimesh.transform_points(pts2, inv_t1)
        extents1 = obb1.extents / 2.0
        in_bounds_1 = np.all(np.abs(pts_local_1) <= (extents1 + 1e-4), axis=1)
        if np.any(in_bounds_1): return True
        
        return False

    def _check_mesh_vs_obb(self, mesh, obb):
        # Sample points on mesh surface
        pts = mesh.vertices
        if len(pts) > 2500:
             indices = np.random.choice(len(pts), 2500, replace=False)
             pts = pts[indices]
             
        # Transform to OBB local frame
        inv_t = np.linalg.inv(obb.transform)
        pts_local = trimesh.transform_points(pts, inv_t)
        
        # Check containment
        extents = obb.extents / 2.0
        in_bounds = np.all(np.abs(pts_local) < (extents + 1e-4), axis=1)
        count = np.sum(in_bounds)
        return count > 5 # Robust threshold

    def print_collisions(self):
        is_collision, contacts = self.check_collisions()
        
        if not is_collision:
            print("✓ ExactCollisionManager: No collisions found.")
            return False
            
        print("! ExactCollisionManager: Collisions Detected!")
        printed_pairs = set()
        
        if self.use_fcl:
            for diff in contacts:
                for contact in diff:
                    names = sorted([contact.names[0], contact.names[1]])
                    pair = tuple(names)
                    if pair not in printed_pairs:
                        print(f"  - Collision between {names[0]} and {names[1]}")
                        printed_pairs.add(pair)
        else:
             # Manual list of sets/dicts
             for pair_set in contacts:
                 # pair_set is a set {n1, n2}
                 names = sorted(list(pair_set))
                 pair = tuple(names)
                 if pair not in printed_pairs:
                     print(f"  - Collision between {names[0]} and {names[1]}")
                     printed_pairs.add(pair)
                     
        return True