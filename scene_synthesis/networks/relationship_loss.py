import torch
import torch.nn as nn

class RelationshipLoss(nn.Module):
    def __init__(self, collision_weight=1.0, boundary_weight=0.5):
        super().__init__()
        self.collision_weight = collision_weight
        self.boundary_weight = boundary_weight

    def forward(self, translations, sizes, class_labels):
        loss = 0.0
        loss_dict = {}

        # Collision Loss
        # translations: (B, N, 3) - center
        # sizes: (B, N, 3) - full size
        
        B, N, _ = translations.shape
        
        # Expand to (B, N, N, 3)
        centers_i = translations.unsqueeze(2) # (B, N, 1, 3)
        centers_j = translations.unsqueeze(1) # (B, 1, N, 3)
        
        sizes_i = sizes.unsqueeze(2)
        sizes_j = sizes.unsqueeze(1)
        
        # Half sizes
        hs_i = sizes_i / 2
        hs_j = sizes_j / 2
        
        # Distance between centers
        dist = torch.abs(centers_i - centers_j)
        
        # Sum of half sizes
        sum_hs = hs_i + hs_j
        
        # Overlap = sum_hs - dist. If > 0, there is overlap.
        overlap = sum_hs - dist
        overlap = torch.relu(overlap) # (B, N, N, 3)
        
        # Volume of overlap (approximate as product of overlaps in each dim)
        overlap_vol = torch.prod(overlap, dim=-1) # (B, N, N)
        
        # Mask out self-collision (diagonal)
        mask = torch.eye(N, device=translations.device).unsqueeze(0).bool()
        overlap_vol = overlap_vol.masked_fill(mask, 0.0)
        
        collision_loss = overlap_vol.sum() / (B * N * (N-1) + 1e-6)
        
        loss += self.collision_weight * collision_loss
        loss_dict['collision'] = collision_loss
        
        # Boundary Loss (keep objects within room bounds [-1, 1])
        # Assuming normalized coordinates in [-1, 1]
        # min_coords = translations - sizes / 2
        # max_coords = translations + sizes / 2
        
        min_coords = translations - sizes / 2
        max_coords = translations + sizes / 2
        
        out_of_bounds = torch.relu(-1.0 - min_coords) + torch.relu(max_coords - 1.0)
        boundary_loss = out_of_bounds.sum() / (B * N + 1e-6)
        
        loss += self.boundary_weight * boundary_loss
        loss_dict['boundary'] = boundary_loss
        
        loss_dict['relationship_loss'] = loss
        
        return loss, loss_dict

class EnhancedRelationshipLoss(RelationshipLoss):
    def __init__(self, collision_weight=1.0, boundary_weight=0.5, symmetry_weight=0.3):
        super().__init__(collision_weight, boundary_weight)
        self.symmetry_weight = symmetry_weight
        
    def forward(self, translations, sizes, class_labels):
        loss, loss_dict = super().forward(translations, sizes, class_labels)
        
        # Placeholder for symmetry loss
        # For now just return the base loss
        
        return loss, loss_dict
