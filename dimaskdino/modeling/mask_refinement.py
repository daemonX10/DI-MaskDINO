# ------------------------------------------------------------------------
# Mask Refinement Module for DI-MaskDINO
# Improves mask quality with boundary-aware refinement
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
import math


class MaskRefinementModule(nn.Module):
    """
    PointRend-style mask refinement for better boundary quality.
    
    Key features:
    1. Iterative refinement at uncertain boundary points
    2. Multi-scale feature fusion
    3. Boundary-aware point sampling
    """
    
    def __init__(self, 
                 hidden_dim=256, 
                 num_classes=1,
                 num_iterations=3,
                 num_points=2048,
                 boundary_aware=True):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_iterations = num_iterations
        self.num_points = num_points
        self.boundary_aware = boundary_aware
        
        # Point feature extractor
        self.point_head = nn.Sequential(
            nn.Conv1d(hidden_dim + 1, hidden_dim, 1),  # +1 for coarse mask value
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim // 2, num_classes, 1),
        )
        
        # Boundary-aware attention
        if boundary_aware:
            self.boundary_attn = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim // 4, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 4, 1, 1),
                nn.Sigmoid()
            )
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def get_uncertain_point_coords(self, coarse_masks, num_points):
        """
        Sample points with highest uncertainty (close to 0.5 probability).
        
        Args:
            coarse_masks: (B, N, H, W) coarse mask predictions
            num_points: number of points to sample
            
        Returns:
            point_coords: (B, N, num_points, 2) normalized coordinates
        """
        B, N, H, W = coarse_masks.shape
        
        # Compute uncertainty as distance from 0.5
        probs = torch.sigmoid(coarse_masks)
        uncertainty = -torch.abs(probs - 0.5)  # Higher = more uncertain
        
        # Flatten spatial dimensions
        uncertainty_flat = uncertainty.view(B, N, -1)  # (B, N, H*W)
        
        # Get top-k uncertain points
        num_points = min(num_points, H * W)
        _, top_indices = torch.topk(uncertainty_flat, num_points, dim=-1)
        
        # Convert to coordinates
        y_coords = (top_indices // W).float() / (H - 1) * 2 - 1  # Normalize to [-1, 1]
        x_coords = (top_indices % W).float() / (W - 1) * 2 - 1
        
        point_coords = torch.stack([x_coords, y_coords], dim=-1)  # (B, N, num_points, 2)
        
        return point_coords, top_indices
    
    def point_sample(self, features, point_coords):
        """
        Sample features at specified points.
        
        Args:
            features: (B, C, H, W) feature map
            point_coords: (B, N, P, 2) normalized coordinates
            
        Returns:
            point_features: (B, N, C, P) sampled features
        """
        B, C, H, W = features.shape
        B, N, P, _ = point_coords.shape
        
        # Expand features for each query
        features_expanded = features.unsqueeze(1).expand(-1, N, -1, -1, -1)  # (B, N, C, H, W)
        features_expanded = features_expanded.reshape(B * N, C, H, W)
        
        # Reshape point_coords for grid_sample
        point_coords_flat = point_coords.reshape(B * N, P, 1, 2)
        
        # Sample features
        point_features = F.grid_sample(
            features_expanded, 
            point_coords_flat,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )  # (B*N, C, P, 1)
        
        point_features = point_features.squeeze(-1).reshape(B, N, C, P)
        
        return point_features
    
    def forward(self, coarse_masks, mask_features, query_features=None):
        """
        Refine coarse masks using iterative point-wise prediction.
        
        Args:
            coarse_masks: (B, N, H, W) initial mask predictions
            mask_features: (B, C, H, W) high-resolution features
            query_features: (B, N, C) optional query embeddings
            
        Returns:
            refined_masks: (B, N, H, W) refined mask predictions
        """
        B, N, H, W = coarse_masks.shape
        device = coarse_masks.device
        
        # Apply boundary attention if enabled
        if self.boundary_aware and hasattr(self, 'boundary_attn'):
            boundary_weights = self.boundary_attn(mask_features)  # (B, 1, H, W)
            mask_features = mask_features * (1 + boundary_weights)
        
        refined_masks = coarse_masks.clone()
        
        # Iterative refinement
        for iteration in range(self.num_iterations):
            # Get uncertain points
            num_points = self.num_points // (2 ** iteration)  # Fewer points in later iterations
            num_points = max(num_points, 256)
            
            point_coords, point_indices = self.get_uncertain_point_coords(
                refined_masks, num_points
            )
            
            # Sample features at uncertain points
            point_features = self.point_sample(mask_features, point_coords)  # (B, N, C, P)
            
            # Sample coarse mask values at points
            coarse_values = self.point_sample(
                refined_masks.unsqueeze(2), 
                point_coords
            ).squeeze(2)  # (B, N, P)
            
            # Concatenate features and coarse values
            point_input = torch.cat([
                point_features,  # (B, N, C, P)
                coarse_values.unsqueeze(2)  # (B, N, 1, P)
            ], dim=2)  # (B, N, C+1, P)
            
            # Predict refined values
            B_N = B * N
            point_input_flat = point_input.reshape(B_N, -1, num_points)  # (B*N, C+1, P)
            point_preds = self.point_head(point_input_flat)  # (B*N, 1, P)
            point_preds = point_preds.reshape(B, N, num_points)  # (B, N, P)
            
            # Update mask at sampled points
            refined_masks_flat = refined_masks.view(B, N, -1)  # (B, N, H*W)
            refined_masks_flat.scatter_(2, point_indices, point_preds)
            refined_masks = refined_masks_flat.view(B, N, H, W)
        
        return refined_masks


class BoundaryAwareMaskHead(nn.Module):
    """
    Enhanced mask head with explicit boundary modeling.
    
    Key features:
    1. Boundary feature extraction using Sobel filters
    2. Boundary-guided mask prediction
    3. Multi-scale feature aggregation
    """
    
    def __init__(self, hidden_dim=256, mask_dim=256):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.mask_dim = mask_dim
        
        # Boundary feature extractor
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.GroupNorm(16, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, 3, padding=1),
            nn.GroupNorm(8, hidden_dim // 4),
            nn.ReLU(inplace=True),
        )
        
        # Combine mask and boundary features
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim + hidden_dim // 4, hidden_dim, 1),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, mask_dim, 3, padding=1),
        )
        
        # Register Sobel filters
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def compute_boundary_features(self, features):
        """Extract boundary-aware features using gradient information."""
        B, C, H, W = features.shape
        
        # Compute gradients for each channel (sample a few channels for efficiency)
        sample_channels = min(C, 32)
        feat_sample = features[:, :sample_channels]
        
        # Apply Sobel filters
        sobel_x = self.sobel_x.expand(sample_channels, 1, -1, -1)
        sobel_y = self.sobel_y.expand(sample_channels, 1, -1, -1)
        
        grad_x = F.conv2d(feat_sample, sobel_x, padding=1, groups=sample_channels)
        grad_y = F.conv2d(feat_sample, sobel_y, padding=1, groups=sample_channels)
        
        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        
        # Expand back to full feature dimension
        grad_mag = F.interpolate(grad_mag, size=(H, W), mode='bilinear', align_corners=False)
        
        return grad_mag
    
    def forward(self, mask_features, query_embed):
        """
        Generate boundary-aware mask features.
        
        Args:
            mask_features: (B, C, H, W) per-pixel features
            query_embed: (B, N, C) query embeddings
            
        Returns:
            enhanced_features: (B, C, H, W) boundary-enhanced features
        """
        # Extract boundary features
        boundary_feat = self.boundary_conv(mask_features)
        
        # Fuse with original features
        combined = torch.cat([mask_features, boundary_feat], dim=1)
        enhanced_features = self.fusion(combined)
        
        return enhanced_features


class MultiScaleMaskDecoder(nn.Module):
    """
    Multi-scale mask decoder for improved spatial precision.
    """
    
    def __init__(self, hidden_dim=256, scales=[0.5, 1.0, 2.0]):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.scales = scales
        
        # Scale-specific convolutions
        self.scale_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.GroupNorm(32, hidden_dim),
                nn.ReLU(inplace=True),
            )
            for _ in scales
        ])
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * len(scales), hidden_dim, 1),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )
    
    def forward(self, mask_features):
        """
        Apply multi-scale processing to mask features.
        
        Args:
            mask_features: (B, C, H, W) input features
            
        Returns:
            multi_scale_features: (B, C, H, W) enhanced features
        """
        B, C, H, W = mask_features.shape
        
        scale_outputs = []
        for scale, conv in zip(self.scales, self.scale_convs):
            if scale != 1.0:
                # Resize
                new_H, new_W = int(H * scale), int(W * scale)
                scaled = F.interpolate(mask_features, size=(new_H, new_W), 
                                      mode='bilinear', align_corners=False)
                scaled = conv(scaled)
                # Resize back
                scaled = F.interpolate(scaled, size=(H, W), 
                                      mode='bilinear', align_corners=False)
            else:
                scaled = conv(mask_features)
            
            scale_outputs.append(scaled)
        
        # Concatenate and fuse
        combined = torch.cat(scale_outputs, dim=1)
        output = self.fusion(combined)
        
        return output + mask_features  # Residual connection
