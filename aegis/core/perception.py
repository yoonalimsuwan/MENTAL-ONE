# aegis/core/perception.py
import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Tuple
import torchvision.models as models

class MultiModalPerception(nn.Module):
    """
    Multi-modal perception system for facial, skeletal, and physiological sensing.
    """
    
    def __init__(
        self,
        image_size: int = 224,
        hidden_dim: int = 512,
    ):
        super().__init__()
        
        # Facial micro-expression encoder (ViT-based)
        self.facial_encoder = FacialExpressionEncoder(
            image_size=image_size,
            hidden_dim=hidden_dim,
        )
        
        # Ocular tracking encoder (pupil dilation, saccades)
        self.ocular_encoder = OcularTrackingEncoder(
            hidden_dim=hidden_dim,
        )
        
        # Remote photoplethysmography (rPPG) encoder
        self.rppg_encoder = rPPGEncoder(
            hidden_dim=hidden_dim,
        )
        
        # Thermal imaging encoder
        self.thermal_encoder = ThermalEncoder(
            hidden_dim=hidden_dim,
        )
        
        # Multi-modal fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
    def forward(
        self,
        facial_images: Tensor,      # [B, T, 3, H, W]
        ocular_features: Tensor,    # [B, T, ocular_dim]
        rppg_signals: Tensor,       # [B, T, rppg_dim]
        thermal_images: Tensor,     # [B, T, 1, H, W]
    ) -> Dict[str, Tensor]:
        """
        Process multi-modal sensory inputs.
        """
        # Encode each modality
        facial_emb = self.facial_encoder(facial_images)      # [B, T, hidden]
        ocular_emb = self.ocular_encoder(ocular_features)    # [B, T, hidden]
        rppg_emb = self.rppg_encoder(rppg_signals)           # [B, T, hidden]
        thermal_emb = self.thermal_encoder(thermal_images)   # [B, T, hidden]
        
        # Fuse modalities
        combined = torch.cat([facial_emb, ocular_emb, rppg_emb, thermal_emb], dim=-1)
        fused = self.fusion(combined)
        
        return {
            "fused_embedding": fused,
            "facial_embedding": facial_emb,
            "ocular_embedding": ocular_emb,
            "rppg_embedding": rppg_emb,
            "thermal_embedding": thermal_emb,
        }


class FacialExpressionEncoder(nn.Module):
    """Vision Transformer for facial micro-expression and Action Unit detection."""
    
    def __init__(self, image_size: int = 224, hidden_dim: int = 512):
        super().__init__()
        
        # Use pre-trained ViT
        self.backbone = models.vit_b_16(pretrained=True)
        
        # Freeze early layers (optional for fine-tuning)
        for param in self.backbone.parameters():
            param.requires_grad = True  # Set to False to freeze
            
        # Project to hidden dimension
        self.projection = nn.Linear(768, hidden_dim)
        
        # Temporal aggregation
        self.temporal_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
    def forward(self, facial_images: Tensor) -> Tensor:
        """
        Args:
            facial_images: [B, T, 3, H, W]
        Returns:
            embedding: [B, T, hidden_dim]
        """
        B, T, C, H, W = facial_images.shape
        
        # Reshape for batch processing
        images = facial_images.reshape(B * T, C, H, W)
        
        # Extract features
        features = self.backbone(images)  # [B*T, 768]
        
        # Project
        projected = self.projection(features)  # [B*T, hidden]
        
        # Reshape and temporal pool
        projected = projected.reshape(B, T, -1)
        temporal_features = self.temporal_pool(projected)
        
        return temporal_features


class OcularTrackingEncoder(nn.Module):
    """Encoder for ocular features (pupil dilation, saccade patterns, etc.)."""
    
    def __init__(self, hidden_dim: int = 512, ocular_dim: int = 32):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(ocular_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
    def forward(self, ocular_features: Tensor) -> Tensor:
        """
        Args:
            ocular_features: [B, T, ocular_dim]
        Returns:
            embedding: [B, T, hidden_dim]
        """
        return self.encoder(ocular_features)


class rPPGEncoder(nn.Module):
    """Encoder for remote photoplethysmography signals (heart rate, HRV)."""
    
    def __init__(self, hidden_dim: int = 512, rppg_dim: int = 64):
        super().__init__()
        
        # 1D temporal convolution for rPPG signals
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(rppg_dim, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.GELU(),
        )
        
        self.projection = nn.Linear(256, hidden_dim)
        
    def forward(self, rppg_signals: Tensor) -> Tensor:
        """
        Args:
            rppg_signals: [B, T, rppg_dim]
        Returns:
            embedding: [B, T, hidden_dim]
        """
        # Transpose for Conv1d: [B, rppg_dim, T]
        rppg_transposed = rppg_signals.transpose(1, 2)
        
        # Apply temporal convolution
        features = self.temporal_conv(rppg_transposed)  # [B, 256, T]
        
        # Transpose back and project
        features = features.transpose(1, 2)  # [B, T, 256]
        projected = self.projection(features)  # [B, T, hidden]
        
        return projected


class ThermalEncoder(nn.Module):
    """Encoder for thermal imaging (skin temperature variations)."""
    
    def __init__(self, hidden_dim: int = 512, image_size: int = 64):
        super().__init__()
        
        # Simple CNN for thermal images
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.projection = nn.Linear(128 * 4 * 4, hidden_dim)
        
    def forward(self, thermal_images: Tensor) -> Tensor:
        """
        Args:
            thermal_images: [B, T, 1, H, W]
        Returns:
            embedding: [B, T, hidden_dim]
        """
        B, T, C, H, W = thermal_images.shape
        
        # Reshape for batch processing
        images = thermal_images.reshape(B * T, C, H, W)
        
        # Extract features
        features = self.backbone(images)  # [B*T, 128, 4, 4]
        features = features.reshape(B * T, -1)  # [B*T, 128*4*4]
        
        # Project
        projected = self.projection(features)  # [B*T, hidden]
        
        # Reshape
        projected = projected.reshape(B, T, -1)
        
        return projected
