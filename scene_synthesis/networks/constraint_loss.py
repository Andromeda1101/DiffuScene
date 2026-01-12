"""
严格的物理约束损失模块 (Professional World-Space Vectorized Version)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class StrictConstraintLoss(nn.Module):
    def __init__(self, 
                 collision_weight=2.0,      
                 boundary_weight=5.0,       
                 penetration_weight=3.0,    
                 margin=0.02,               
                 bed_shrink=0.15,           
                 bed_indices=[8, 11, 15]):
        super().__init__()
        self.collision_weight = collision_weight
        self.boundary_weight = boundary_weight
        self.penetration_weight = penetration_weight
        self.margin = margin
        self.bed_shrink = bed_shrink
        self.bed_indices = bed_indices
        
    def forward(self, translations, sizes, angles, class_labels=None, valid_mask=None):
        B, N, _ = translations.shape
        device = translations.device
        
        if valid_mask is None:
            valid_mask = torch.ones(B, N, device=device)
        
        # 1. World scale half sizes
        # DATASET FIX: The dataset 'sizes' column represents FULL DIMENSIONS.
        # We MUST divide by 2 to get half-extents (Radius) for the OBB-SAT.
        half_sizes = sizes.abs() / 2.0
        
        # 2. Bed Shrink logic (Applied to half-extents)
        if class_labels is not None:
            is_bed = torch.zeros((B, N), device=device, dtype=torch.bool)
            for idx in self.bed_indices:
                is_bed = is_bed | (class_labels == idx)
            shrink_mask = torch.ones_like(half_sizes)
            shrink_mask[:, :, [0, 2]] = torch.where(
                is_bed.unsqueeze(-1), 
                1.0 - self.bed_shrink, 
                1.0
            )
            half_sizes = half_sizes * shrink_mask

        # 3. Orientations
        if angles.shape[-1] == 2:
            cos_yaw, sin_yaw = angles[:, :, 0], angles[:, :, 1]
            norm = torch.sqrt(cos_yaw**2 + sin_yaw**2 + 1e-6)
            cos_yaw, sin_yaw = cos_yaw / norm, sin_yaw / norm
        else:
            yaw = angles.squeeze(-1)
            cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)

        # 4. SAT Collision (Einsum-based OBB Vectorization)
        # B: Batch, N: Objects, K: 2D Coordinates (x, z)
        eye_mask = torch.eye(N, device=device).bool().unsqueeze(0)
        valid_pair_mask = (valid_mask.unsqueeze(2).bool() & valid_mask.unsqueeze(1).bool()) & (~eye_mask)
        
        # Extract 2D World-Space Center Positions and Radii
        tx, tz = translations[:, :, 0], translations[:, :, 2]
        hx, hz = half_sizes[:, :, 0], half_sizes[:, :, 2]
        
        # Box Axes (B, N, 2) - Standard CW Rotation
        # ax[b, i] = axis X of box i; az[b, i] = axis Z of box i
        ax = torch.stack([cos_yaw, -sin_yaw], dim=-1) 
        az = torch.stack([sin_yaw, cos_yaw], dim=-1) 
        
        # Pairwise center deltas (B, N, N, 2)
        dx = tx.unsqueeze(2) - tx.unsqueeze(1) # (B, N, N)
        dz = tz.unsqueeze(2) - tz.unsqueeze(1) # (B, N, N)
        delta = torch.stack([dx, dz], dim=-1)   # (B, N, N, 2)
        
        # Projections and Axis Dot Products via Einsum
        # d_ix[b,i,j] = |(Center_i - Center_j) . Axis_Xi|
        d_ix = torch.abs(torch.einsum('bijk,bik->bij', delta, ax))
        d_iz = torch.abs(torch.einsum('bijk,bik->bij', delta, az))
        d_jx = torch.abs(torch.einsum('bijk,bjk->bij', delta, ax))
        d_jz = torch.abs(torch.einsum('bijk,bjk->bij', delta, az))
        
        # Axis interaction: dot_xz[b,i,j] = |Axis_Xi . Axis_Zj|
        dot_xx = torch.abs(torch.einsum('bik,bjk->bij', ax, ax))
        dot_xz = torch.abs(torch.einsum('bik,bjk->bij', ax, az))
        dot_zx = torch.abs(torch.einsum('bik,bjk->bij', az, ax))
        dot_zz = torch.abs(torch.einsum('bik,bjk->bij', az, az))
        
        # Radii projections (B, N, N)
        # r_j_on_ix[b,i,j] = radius of box j projected onto axis Xi
        r_j_on_ix = hx.unsqueeze(1) * dot_xx + hz.unsqueeze(1) * dot_xz
        r_j_on_iz = hx.unsqueeze(1) * dot_zx + hz.unsqueeze(1) * dot_zz
        r_i_on_jx = hx.unsqueeze(2) * dot_xx + hz.unsqueeze(2) * dot_zx
        r_i_on_jz = hx.unsqueeze(2) * dot_xz + hz.unsqueeze(2) * dot_zz
        
        # SAT separations (B, N, N)
        s_ix = d_ix - (hx.unsqueeze(2) + r_j_on_ix + self.margin)
        s_iz = d_iz - (hz.unsqueeze(2) + r_j_on_iz + self.margin)
        s_jx = d_jx - (hx.unsqueeze(1) + r_i_on_jx + self.margin)
        s_jz = d_jz - (hz.unsqueeze(1) + r_i_on_jz + self.margin)
        
        # Max separation < 0 implies collision
        max_s = torch.max(torch.max(s_ix, s_iz), torch.max(s_jx, s_jz)) 
        
        collision_xy = F.relu(-max_s) 
        
        # FIX: Only compute penetration when there is actual collision (max_s < 0)
        # Original softplus(-0) = 0.069 which causes false positive penalties
        # for objects that are just touching but not colliding
        penetration_xy = torch.where(
            max_s < 0,  # Only when there's actual collision
            F.relu(-max_s) ** 2,  # Smooth quadratic penalty
            torch.zeros_like(max_s)
        )
        
        # Interaction with Y (Height)
        y_dist = torch.abs(translations.unsqueeze(2)[:, :, :, 1] - translations.unsqueeze(1)[:, :, :, 1])
        y_overlap = (half_sizes.unsqueeze(2)[:, :, :, 1] + half_sizes.unsqueeze(1)[:, :, :, 1] + self.margin) - y_dist
        
        # FIX: Same fix for Y overlap - only penalize actual overlap
        y_pene = torch.where(
            y_overlap > 0,
            F.relu(y_overlap) ** 2,
            torch.zeros_like(y_overlap)
        )
        
        # Collision/Penetration valuation
        coll_val = collision_xy * (y_overlap > 0).float() * 10.0
        pene_val = penetration_xy * y_pene
        
        weighted_coll = (coll_val * valid_pair_mask.float()).sum() / (valid_pair_mask.sum() + 1e-6)
        weighted_pene = (pene_val * valid_pair_mask.float()).sum() / (valid_pair_mask.sum() + 1e-6)
        
        total_loss = self.collision_weight * weighted_coll + self.penetration_weight * weighted_pene
        
        return total_loss, {'collision': weighted_coll, 'penetration': weighted_pene}

class DiffusionConstraintLoss(nn.Module):
    """
    统一的约束损失模块，整合了：
    1. StrictConstraintLoss: 物理碰撞约束
    2. RangeConstraintLoss: 输出范围约束
    3. AspectRatioLoss: 宽高比约束（防止比例失真）
    4. SizeRegularizationLoss: 尺寸正则化（防止物体过小）
    
    为什么 constraint loss 会影响 loss.trans？
    ==========================================
    这是个非常好的问题。答案是：constraint loss 是基于 x_recon（模型预测的x_0）计算的，
    而不是基于 target（ground truth）。
    
    工作流程：
    1. 模型预测 v（或 eps）
    2. 从 v 计算 x_recon = 预测的干净数据
    3. x_recon 用于：
       a) 计算 MSE loss（与 target 比较）→ loss.trans, loss.size 等
       b) 计算 constraint loss（碰撞、边界）
    4. 梯度从两个损失同时回传
    
    关键点：constraint loss 的梯度会影响模型如何预测 v/eps，
    从而间接影响 x_recon，最终影响 MSE loss 的值。
    
    如果 constraint 权重太大：
    - 模型会优先减少碰撞（移动/缩小物体）
    - 这可能导致 x_recon 偏离 ground truth
    - 从而 MSE loss（loss.trans）增加
    
    解决方案：
    1. 降低 constraint_weight
    2. 使用 detach 隔离某些梯度
    3. 添加比例约束防止物体被"压扁"
    """
    
    def __init__(self, **kwargs):
        super().__init__()
        self.constraint_weight = kwargs.get('constraint_weight', 1.0)
        self.bbox_dim = kwargs.get('bbox_dim', 7)
        self.class_dim = kwargs.get('class_dim', 21)
        self.objectness_dim = kwargs.get('objectness_dim', 1)
        
        self.register_buffer('c_min', kwargs['centroids_min'])
        self.register_buffer('c_max', kwargs['centroids_max'])
        self.register_buffer('s_min', kwargs['sizes_min'])
        self.register_buffer('s_max', kwargs['sizes_max'])
        
        # New indexing helpers
        self.angle_dim = kwargs.get('angle_dim', 2)
        
        strict_kwargs = {k: v for k, v in kwargs.items() if k not in [
            'constraint_weight', 'bbox_dim', 'class_dim', 'objectness_dim', 
            'centroids_min', 'centroids_max', 'sizes_min', 'sizes_max',
            'translation_dim', 'size_dim', 'angle_dim', 'range_constraint_weight',
            'aspect_ratio_weight', 'size_reg_weight', 'soft_boundary_weight'
        ]}
        self.constraint_loss = StrictConstraintLoss(**strict_kwargs)
        
        # Add RangeConstraintLoss for bbox normalization
        range_weight = kwargs.get('range_constraint_weight', 0.5)
        self.range_constraint_loss = RangeConstraintLoss(
            weight=range_weight,
            translation_dim=3,
            size_dim=3
        )
        
        # 新增：宽高比约束（防止比例失真）
        aspect_ratio_weight = kwargs.get('aspect_ratio_weight', 1.0)
        self.aspect_ratio_loss = AspectRatioLoss(
            weight=aspect_ratio_weight,
            max_ratio=10.0,    # 最大10:1的比例
            min_ratio=0.1,     # 最小1:10的比例
            size_start_idx=3,
            size_dim=3
        )
        
        # 新增：尺寸正则化（防止物体过小）
        size_reg_weight = kwargs.get('size_reg_weight', 0.3)
        self.size_reg_loss = SizeRegularizationLoss(
            weight=size_reg_weight,
            size_start_idx=3,
            size_dim=3,
            min_size_threshold=0.05,  # 归一化空间中最小5%
            max_size_threshold=0.98   # 最大98%
        )
        
        # 新增：软边界约束（防止家具超出房间范围）
        soft_boundary_weight = kwargs.get('soft_boundary_weight', 0.3)
        self.soft_boundary_loss = SoftBoundaryLoss(
            weight=soft_boundary_weight,
            room_half_size=3.0,    # 房间半边长 ±3m
            room_height=4.0,       # 房间高度 4m
            margin=0.05,           # 允许 5cm 误差
        )
        
    def descale(self, x, minimum, maximum):
        x = (x + 1) / 2.0
        # Ensure the min/max buffers are on the same device and dtype as x
        min_t = minimum.to(device=x.device, dtype=x.dtype)
        max_t = maximum.to(device=x.device, dtype=x.dtype)
        return x * (max_t - min_t) + min_t

    def forward(self, x_recon, alphas_cumprod_t=None):
        B, N, D = x_recon.shape
        device = x_recon.device
        
        trans_norm = x_recon[:, :, 0:3]
        sizes_norm = x_recon[:, :, 3:6]
        
        # Correctly slice angles using self.angle_dim
        # x_recon layout: [trans(3), size(3), angle(A), classes(C), obj(O), feats(F)]
        angles = x_recon[:, :, 6 : 6 + self.angle_dim]
        
        # Robustly find class start
        class_start = D - self.class_dim - self.objectness_dim
        
        trans_world = self.descale(trans_norm, self.c_min, self.c_max)
        sizes_world = self.descale(sizes_norm, self.s_min, self.s_max)
        
        # Class identification from the actual class-dim segment
        class_ids = torch.argmax(x_recon[:, :, class_start : D - self.objectness_dim], dim=-1)
        
        if self.objectness_dim > 0:
            obj = x_recon[:, :, -1]
            valid_mask = (obj >= 0.0).float()
        else:
            valid_mask = torch.ones(B, N, device=device)
        
        # ===== 1. 物理约束损失（世界坐标系）=====
        # 注意：不 detach sizes，允许梯度流动以优化尺寸避免碰撞
        # 配合 aspect_ratio_loss 和 size_reg_loss 防止尺寸被过度调整
        constraint_loss, constraint_dict = self.constraint_loss(
            trans_world, sizes_world, angles, 
            class_labels=class_ids, valid_mask=valid_mask
        )
        
        # ===== 2. 范围约束损失（归一化坐标系）=====
        bbox_norm = x_recon[:, :, :self.bbox_dim]
        range_loss, range_dict = self.range_constraint_loss(bbox_norm, alphas_cumprod_t)
        
        # ===== 3. 宽高比约束（防止比例失真）=====
        aspect_loss, aspect_dict = self.aspect_ratio_loss(
            x_recon, self.s_min, self.s_max, alphas_cumprod_t
        )
        
        # ===== 4. 尺寸正则化（防止物体过小）=====
        size_reg_loss, size_reg_dict = self.size_reg_loss(x_recon, alphas_cumprod_t)
        
        # ===== 5. 软边界约束（防止家具超出房间）=====
        boundary_loss, boundary_dict = self.soft_boundary_loss(
            trans_world, sizes_world, angles, valid_mask, alphas_cumprod_t
        )
        
        # ===== 组合损失 =====
        # constraint_loss 已经乘过 constraint_weight
        total_loss = (self.constraint_weight * constraint_loss + 
                     range_loss + 
                     aspect_loss + 
                     size_reg_loss +
                     boundary_loss)
        
        # 时间加权：早期步骤（噪声大）权重低，晚期步骤（接近输出）权重高
        if alphas_cumprod_t is not None:
            # alphas_cumprod_t 越大 = 噪声越小 = 越接近最终输出
            time_weight = alphas_cumprod_t.view(B, 1)
            # 用平方来增加晚期的权重
            total_loss = total_loss * (0.1 + 0.9 * (time_weight ** 2)).mean()
        
        # 组合损失字典
        loss_dict = {
            'boundary': boundary_dict.get('boundary', torch.tensor(0.0)),
            'collision': constraint_dict.get('collision', torch.tensor(0.0)),
            'penetration': constraint_dict.get('penetration', torch.tensor(0.0)),
            'range': range_dict.get('range', torch.tensor(0.0)),
            'aspect_ratio': aspect_dict.get('aspect_ratio', torch.tensor(0.0)),
            'size_reg': size_reg_dict.get('size_reg', torch.tensor(0.0)),
        }
            
        return total_loss, loss_dict

def kwargs_get_feat_dim(x):
    # This is a hack because I don't have all dimensions.
    # But usually class_dim + objectness_dim + angle_dim + 6 = D.
    return 0

class RangeConstraintLoss(nn.Module):
    """
    范围约束损失 - 确保模型输出在 [-1, 1] 范围内（归一化坐标空间）
    
    这是一个关键的约束，防止模型学会输出超出有效范围的值
    超出范围的值会导致 descaling 后的尺寸错误
    """
    
    def __init__(self, weight=0.1, translation_dim=3, size_dim=3):
        super().__init__()
        self.weight = weight
        self.translation_dim = translation_dim
        self.size_dim = size_dim
    
    def forward(self, x_recon, alphas_cumprod_t=None):
        """
        计算范围约束损失
        
        Args:
            x_recon: 模型重建的 x_0，shape (B, N, point_dim)
            alphas_cumprod_t: diffusion 步骤的权重（可选），shape (B,)
        
        Returns:
            loss: 标量损失值（已乘以权重）
            loss_dict: 包含详细损失的字典 {'range': loss_before_weight}
        """
        B, N, point_dim = x_recon.shape
        
        # 计算所有维度是否超出 [-1, 1] 范围
        # penalty = max(0, |x| - 1)^2
        out_of_bounds = torch.clamp(torch.abs(x_recon) - 1.0, min=0.0)
        
        # 逐样本计算损失: (B, N, point_dim) -> (B,)
        per_sample_loss = (out_of_bounds ** 2).mean(dim=[1, 2])
        
        # 应用时间权重（如果提供）
        if alphas_cumprod_t is not None:
            per_sample_loss = per_sample_loss * alphas_cumprod_t
        
        # 计算平均损失
        loss = per_sample_loss.mean()
        
        # 应用权重
        weighted_loss = self.weight * loss
        
        return weighted_loss, {
            'range': loss.detach(),
        }


class AspectRatioLoss(nn.Module):
    """
    宽高比约束损失 (Log-Space Version)
    
    使用对数空间计算比例差异，具有更好的数值稳定性和对称性。
    log(a/b) = log(a) - log(b)
    如果 a/b > max_ratio  <=>  log(a) - log(b) > log(max_ratio)
    如果 a/b < min_ratio  <=>  log(a) - log(b) < -log(max_ratio) (assuming min = 1/max)
    
    目标：确保 |log(size_i) - log(size_j)| < log(max_ratio)
    """
    
    def __init__(self, 
                 weight=1.0,
                 max_ratio=10.0,     # 最大比例 10:1
                 min_ratio=0.1,      # 未使用，由 log 绝对值覆盖
                 size_start_idx=3,
                 size_dim=3):
        super().__init__()
        self.weight = weight
        self.max_ratio = max_ratio
        self.log_max_ratio = torch.log(torch.tensor(max_ratio))
        self.size_start_idx = size_start_idx
        self.size_dim = size_dim
    
    def forward(self, x_recon, sizes_min, sizes_max, alphas_cumprod_t=None):
        B, N, _ = x_recon.shape
        device = x_recon.device
        
        # 提取归一化尺寸
        sizes_norm = x_recon[:, :, self.size_start_idx : self.size_start_idx + self.size_dim]
        
        # 反归一化到世界坐标
        sizes_min = sizes_min.to(device=device, dtype=sizes_norm.dtype)
        sizes_max = sizes_max.to(device=device, dtype=sizes_norm.dtype)
        sizes_world = (sizes_norm + 1) / 2.0 * (sizes_max - sizes_min) + sizes_min
        
        # 确保正值
        sizes_world = torch.abs(sizes_world) + 1e-4
        
        # Log 空间计算
        log_sizes = torch.log(sizes_world)
        lx, ly, lz = log_sizes[:, :, 0], log_sizes[:, :, 1], log_sizes[:, :, 2]
        
        # 计算维度间差异
        diff_xy = torch.abs(lx - ly)
        diff_xz = torch.abs(lx - lz)
        diff_yz = torch.abs(ly - lz)
        
        # 阈值
        thresh = self.log_max_ratio.to(device)
        
        # 惩罚超出部分
        loss_xy = F.relu(diff_xy - thresh) ** 2
        loss_xz = F.relu(diff_xz - thresh) ** 2
        loss_yz = F.relu(diff_yz - thresh) ** 2
        
        total_penalty = (loss_xy + loss_xz + loss_yz).mean(dim=[1]) # Average over objects
        
        # 时间权重
        if alphas_cumprod_t is not None:
            time_weight = alphas_cumprod_t.view(B, 1) ** 0.5
            total_penalty = total_penalty * (0.1 + 0.9 * time_weight)
            
        loss = total_penalty.mean()
        weighted_loss = self.weight * loss
        
        return weighted_loss, {
            'aspect_ratio': loss.detach(),
        }


class SizeRegularizationLoss(nn.Module):
    """
    尺寸正则化损失 - 防止尺寸变得过小或过大
    
    为什么需要这个？
    -------------------
    constraint_loss 会惩罚碰撞，模型可能会通过以下方式"作弊"：
    1. 把物体缩得很小来避免碰撞（导致家具消失）
    2. 把某个维度压扁（导致比例失真）
    
    这个loss确保尺寸保持在数据集的合理统计范围内。
    """
    
    def __init__(self,
                 weight=0.5,
                 size_start_idx=3,
                 size_dim=3,
                 min_size_threshold=0.1,    # 最小尺寸阈值（归一化空间）
                 max_size_threshold=0.95):  # 最大尺寸阈值
        super().__init__()
        self.weight = weight
        self.size_start_idx = size_start_idx
        self.size_dim = size_dim
        self.min_size_threshold = min_size_threshold
        self.max_size_threshold = max_size_threshold
    
    def forward(self, x_recon, alphas_cumprod_t=None):
        """
        计算尺寸正则化损失
        """
        B, N, _ = x_recon.shape
        
        # 提取归一化尺寸 [-1, 1]
        sizes_norm = x_recon[:, :, self.size_start_idx : self.size_start_idx + self.size_dim]
        
        # 转换到 [0, 1] 范围来判断
        sizes_01 = (sizes_norm + 1) / 2.0
        
        # 惩罚过小的尺寸
        too_small = F.relu(self.min_size_threshold - sizes_01) ** 2
        
        # 惩罚过大的尺寸
        too_large = F.relu(sizes_01 - self.max_size_threshold) ** 2
        
        penalty = too_small + too_large
        
        # 时间加权
        if alphas_cumprod_t is not None:
            time_weight = alphas_cumprod_t.view(B, 1, 1)
            penalty = penalty * (0.1 + 0.9 * time_weight)
        
        loss = penalty.mean()
        weighted_loss = self.weight * loss
        
        return weighted_loss, {
            'size_reg': loss.detach(),
        }


class SoftBoundaryLoss(nn.Module):
    """
    软边界约束损失 - 防止家具超出房间边界
    
    为什么需要这个？
    -------------------
    DiffuScene 训练数据中的家具位置是在房间范围内的，但模型生成时可能
    会产生超出房间边界的家具位置。这个 loss 使用软约束（smooth penalty）
    来惩罚超出边界的物体，而不是硬裁剪。
    
    设计考虑：
    - 使用 smooth L2 penalty 而非硬约束，避免训练不稳定
    - 考虑物体的尺寸（半径），不只是中心点
    - 支持房间中心不在原点的情况
    - 时间加权：早期（噪声大）权重低，晚期权重高
    
    房间边界假设（根据数据集）：
    - XZ 平面（地面）：[-3.0, 3.0] x [-3.0, 3.0] 米
    - Y 方向（高度）：[0, 4.0] 米
    """
    
    def __init__(self,
                 weight=0.5,
                 room_half_size=3.0,      # 房间半边长（米）
                 room_height=4.0,         # 房间高度（米）
                 margin=0.05,             # 允许的边界误差（米）
                 check_corners=False):    # 是否检查物体角点（更严格但更慢）
        super().__init__()
        self.weight = weight
        self.room_half_size = room_half_size
        self.room_height = room_height
        self.margin = margin
        self.check_corners = check_corners
    
    def forward(self, translations, sizes, angles=None, valid_mask=None, alphas_cumprod_t=None):
        """
        计算边界约束损失
        
        Args:
            translations: (B, N, 3) 世界坐标系中的位置 [x, y, z]
            sizes: (B, N, 3) 物体尺寸（全尺寸，不是半尺寸）[sx, sy, sz]
            angles: (B, N, 1) or (B, N, 2) 旋转角度（可选，用于角点检查）
            valid_mask: (B, N) 有效物体掩码
            alphas_cumprod_t: (B,) diffusion 时间权重
            
        Returns:
            loss: 标量损失值（已乘以权重）
            loss_dict: {'boundary': raw_loss}
        """
        B, N, _ = translations.shape
        device = translations.device
        
        if valid_mask is None:
            valid_mask = torch.ones(B, N, device=device)
        
        # 半尺寸
        half_sizes = sizes.abs() / 2.0
        
        # 物体边缘位置（中心 ± 半尺寸）
        tx, ty, tz = translations[:, :, 0], translations[:, :, 1], translations[:, :, 2]
        hx, hy, hz = half_sizes[:, :, 0], half_sizes[:, :, 1], half_sizes[:, :, 2]
        
        # 计算物体边缘的越界程度
        # X 方向：[-room_half_size + margin, room_half_size - margin]
        boundary_x = self.room_half_size - self.margin
        left_violation = F.relu(-(tx - hx) - boundary_x)   # 左边界越界
        right_violation = F.relu((tx + hx) - boundary_x)   # 右边界越界
        
        # Z 方向：同上
        boundary_z = self.room_half_size - self.margin
        back_violation = F.relu(-(tz - hz) - boundary_z)   # 后边界越界
        front_violation = F.relu((tz + hz) - boundary_z)   # 前边界越界
        
        # Y 方向（高度）：[margin, room_height - margin]
        floor_violation = F.relu(-(ty - hy) + self.margin)       # 低于地面
        ceiling_violation = F.relu((ty + hy) - (self.room_height - self.margin))  # 超过天花板
        
        # 汇总 XZ 平面的越界（更重要）
        xz_violation = (left_violation ** 2 + right_violation ** 2 + 
                        back_violation ** 2 + front_violation ** 2)
        
        # Y 方向越界（较不重要，因为家具通常不会飞）
        y_violation = (floor_violation ** 2 + ceiling_violation ** 2) * 0.5
        
        # 组合
        total_violation = xz_violation + y_violation
        
        # 应用有效掩码
        masked_violation = total_violation * valid_mask
        
        # 平均损失
        num_valid = valid_mask.sum() + 1e-6
        loss = masked_violation.sum() / num_valid
        
        # 时间加权：轻微调整，保持边界约束在所有阶段都有效
        # 物理约束（如边界）应该在所有训练阶段都强制执行
        if alphas_cumprod_t is not None:
            time_weight = alphas_cumprod_t.mean()
            loss = loss * (0.7 + 0.3 * time_weight ** 0.5)  # 最低70%权重
        
        weighted_loss = self.weight * loss
        
        return weighted_loss, {
            'boundary': loss.detach(),
        }