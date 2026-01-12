"""
尺寸稳定性损失 - 直接约束物体尺寸不要过度变化
防止优化器通过缩小物体来逃避物理约束的"偷懒"行为

核心思想：
1. 约束sizes不要偏离训练数据的分布
2. 使用L2范数保证尺寸的相对比例不变化
3. 可选：绝对值约束，防止负值或极小值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleStabilityLoss(nn.Module):
    """
    尺寸稳定性损失：防止模型学会通过缩小物体来减少碰撞
    
    有三种约束模式：
    1. proportional: 保持相对比例（长宽高比不变）
    2. absolute: 绝对尺寸约束（每个物体的大小有上下界）
    3. variance: 方差约束（整个batch的sizes分布不应该坍缩）
    """
    
    def __init__(self, 
                 mode='proportional',  # proportional, absolute, or variance
                 weight=1.0,
                 sizes_mean=None,
                 sizes_std=None,
                 reference_sizes=None):
        """
        Args:
            mode: 约束模式
                - 'proportional': 保持relative proportions (L2 on normalized sizes)
                - 'absolute': 约束绝对尺寸范围
                - 'variance': 约束sizes的方差（防止batch collapse）
            weight: 损失权重
            sizes_mean: 数据集sizes的均值 (N_classes, 3) 或 (1, 3)
            sizes_std: 数据集sizes的标准差
            reference_sizes: 参考尺寸 (B, N, 3)，用于proportional模式
        """
        super().__init__()
        self.mode = mode
        self.weight = weight
        self.register_buffer('sizes_mean', sizes_mean) if sizes_mean is not None else None
        self.register_buffer('sizes_std', sizes_std) if sizes_std is not None else None
        self.reference_sizes = reference_sizes
        
    def forward(self, sizes_norm, gt_sizes=None, class_labels=None, alphas_cumprod_t=None):
        """
        计算尺寸稳定性损失
        
        Args:
            sizes_norm: 归一化的sizes (B, N, 3)，范围[-1, 1]
            gt_sizes: ground truth sizes (B, N, 3)，用于proportional模式
            class_labels: 类别标签 (B, N)，用于选择对应的参考尺寸
            alphas_cumprod_t: diffusion时间步权重，形状(B,)
            
        Returns:
            loss: 标量损失值
            loss_dict: 包含详细损失信息的字典
        """
        B, N, D = sizes_norm.shape
        
        if self.mode == 'proportional' and gt_sizes is not None:
            # 模式1：保持相对比例
            # 思想：sizes和gt_sizes的长宽高比应该相同
            # 通过计算它们之间的余弦相似度来衡量
            
            # 防止sizes变成负数（取绝对值）
            sizes_pos = sizes_norm.abs()  # (B, N, 3)
            gt_sizes_pos = gt_sizes.abs()
            
            # 计算每个物体内部的比例向量
            # 例如 [1, 2, 3] 的比例是 [1/6, 2/6, 3/6]
            # 但由于我们只关心方向（比例关系），直接用向量本身就够了
            
            # 使用cosine_similarity衡量方向相似度
            # reshape: (B, N, 3) -> (B*N, 3)
            sizes_flat = sizes_pos.view(-1, 3)  # (B*N, 3)
            gt_flat = gt_sizes_pos.view(-1, 3)  # (B*N, 3)
            
            # 计算余弦相似度：相同方向=1，相反方向=-1
            cos_sim = F.cosine_similarity(sizes_flat, gt_flat, dim=-1)  # (B*N,)
            
            # 转换为距离：相同=0，相反=2
            cosine_dist = 1.0 - cos_sim  # (B*N,)
            
            loss = cosine_dist.mean()  # 标量
            loss_dict = {'scale_proportional': loss.detach()}
            
        elif self.mode == 'absolute':
            # 模式2：绝对尺寸约束
            # 思想：sizes不要太小（避免缩小逃避碰撞）
            # 约束: sizes > min_threshold
            
            sizes_abs = sizes_norm.abs()
            min_threshold = 0.1  # 最小尺寸阈值（归一化空间）
            
            # 惩罚太小的尺寸
            too_small = F.relu(min_threshold - sizes_abs)  # (B, N, 3)
            loss = (too_small ** 2).mean()
            
            loss_dict = {'scale_absolute': loss.detach()}
            
        elif self.mode == 'variance':
            # 模式3：方差约束（防止batch collapse）
            # 思想：在一个batch内，不同物体的sizes应该有多样性
            # 如果方差太小，说明优化器在均匀缩小所有物体
            
            sizes_abs = sizes_norm.abs()  # (B, N, 3)
            
            # 计算每个batch内部的方差
            # 目标：方差不要太小
            batch_mean = sizes_abs.mean(dim=1, keepdim=True)  # (B, 1, 3)
            batch_var = ((sizes_abs - batch_mean) ** 2).mean(dim=1)  # (B, 3)
            
            min_variance = 0.01  # 最小方差阈值
            variance_penalty = F.relu(min_variance - batch_var)
            loss = (variance_penalty ** 2).mean()
            
            loss_dict = {'scale_variance': loss.detach()}
            
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # 应用时间权重（如果提供）
        if alphas_cumprod_t is not None:
            # 在diffusion的早期阶段更强调约束
            time_weight = 1.0 - alphas_cumprod_t.view(B, 1, 1)  # 越早（alphas小）权重越大
            loss = (loss * time_weight).mean()
        
        # 应用权重
        weighted_loss = self.weight * loss
        
        return weighted_loss, loss_dict


class SizeLimitLoss(nn.Module):
    """
    直接限制sizes不低于某个下界的损失函数
    这是最简单的防护措施：确保sizes不会被缩小到极端值
    """
    
    def __init__(self, 
                 min_size_ratio=0.3,  # sizes不能小于ground truth的30%
                 weight=5.0):
        """
        Args:
            min_size_ratio: 最小尺寸比例（相对于初始/GT尺寸）
            weight: 损失权重
        """
        super().__init__()
        self.min_size_ratio = min_size_ratio
        self.weight = weight
        
    def forward(self, sizes_norm, gt_sizes=None):
        """
        计算尺寸下界约束损失
        
        如果sizes < min_size_ratio * gt_sizes，则施加惩罚
        
        Args:
            sizes_norm: 归一化sizes (B, N, 3)
            gt_sizes: ground truth sizes (B, N, 3)
            
        Returns:
            loss: 标量损失
            loss_dict: 详细信息
        """
        if gt_sizes is None:
            # 如果没有ground truth，使用绝对下界
            min_threshold = 0.2  # 归一化空间中的最小值
            sizes_abs = sizes_norm.abs()
            violation = F.relu(min_threshold - sizes_abs)
            loss = (violation ** 2).mean()
        else:
            # 与GT尺寸的相对约束
            sizes_abs = sizes_norm.abs()
            gt_abs = gt_sizes.abs()
            
            # 计算比例：actual / expected
            size_ratio = sizes_abs / (gt_abs + 1e-6)
            
            # 惩罚比例过小的情况
            min_ratio = torch.full_like(size_ratio, self.min_size_ratio)
            violation = F.relu(min_ratio - size_ratio)
            
            loss = (violation ** 2).mean()
        
        weighted_loss = self.weight * loss
        loss_dict = {'size_limit': loss.detach()}
        
        return weighted_loss, loss_dict


class AdaptiveScaleLoss(nn.Module):
    """
    自适应尺寸损失：根据是否发生碰撞来动态调整约束强度
    
    核心思想：
    - 当发生严重碰撞时，允许模型调整sizes以避免碰撞
    - 但不允许sizes缩小超过某个阈值
    - 这样既能灵活处理几何约束，又能防止极端缩小
    """
    
    def __init__(self,
                 min_shrink_ratio=0.5,  # sizes最多只能缩到原来的50%
                 collision_threshold=0.05,
                 weight=2.0):
        """
        Args:
            min_shrink_ratio: 最小缩放比例（sizes不能小于此比例）
            collision_threshold: 碰撞强度阈值
            weight: 损失权重
        """
        super().__init__()
        self.min_shrink_ratio = min_shrink_ratio
        self.collision_threshold = collision_threshold
        self.weight = weight
        
    def forward(self, sizes_norm, collision_value=None, gt_sizes=None):
        """
        Args:
            sizes_norm: 模型输出的sizes (B, N, 3)
            collision_value: 碰撞损失值 (B,) 或标量
            gt_sizes: 参考尺寸 (B, N, 3)
            
        Returns:
            loss: 标量损失
            loss_dict: 详细信息
        """
        sizes_abs = sizes_norm.abs()
        
        if gt_sizes is not None:
            gt_abs = gt_sizes.abs()
            # 计算缩放因子：actual_size / reference_size
            scale_factor = sizes_abs / (gt_abs + 1e-6)
            
            # 约束：scale_factor >= min_shrink_ratio
            violation = F.relu(self.min_shrink_ratio - scale_factor)
            loss = (violation ** 2).mean()
        else:
            # 直接约束绝对最小值
            min_threshold = 0.2
            violation = F.relu(min_threshold - sizes_abs)
            loss = (violation ** 2).mean()
        
        # 如果提供了碰撞值，根据碰撞强度调整权重
        if collision_value is not None:
            if isinstance(collision_value, torch.Tensor):
                collision_scalar = collision_value.mean().item()
            else:
                collision_scalar = collision_value
            
            # 当碰撞小时，应用更强的约束（权重更大）
            # 当碰撞大时，放宽约束，让模型有更多自由度
            if collision_scalar < self.collision_threshold:
                adaptive_weight = self.weight * 2.0
            else:
                adaptive_weight = self.weight * 0.5
        else:
            adaptive_weight = self.weight
        
        weighted_loss = adaptive_weight * loss
        loss_dict = {'adaptive_scale': loss.detach()}
        
        return weighted_loss, loss_dict
