# aegis/core/biomechanical_model.py
import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Tuple, Optional
import torch.nn.functional as F

class DifferentiableBiomechanicalModel(nn.Module):
    """
    Native fully-differentiable biomechanical world model.
    Maps skeletal kinematics → muscle activation → physiological state.
    """
    
    def __init__(
        self,
        num_skeletal_joints: int = 33,  # MediaPipe pose landmarks
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Spatio-Temporal Graph Neural Network for skeletal → muscle mapping
        self.skeletal_encoder = SpatioTemporalGNN(
            num_joints=num_skeletal_joints,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        
        # Differentiable muscle activation model
        self.muscle_activation = MuscleActivationNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
        )
        
        # Physiological state predictor (smooth muscle, vascular, etc.)
        self.physio_predictor = PhysiologicalStateNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
        )
        
    def forward(
        self,
        skeletal_sequence: Tensor,  # [B, T, J, 3]
        temporal_features: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Args:
            skeletal_sequence: 3D joint positions over time
            temporal_features: Optional rPPG/thermal features
            
        Returns:
            Dictionary with muscle activations, physiological states, etc.
        """
        # Encode skeletal kinematics
        skeletal_embedding = self.skeletal_encoder(skeletal_sequence)
        
        # Predict muscle activations (striated muscle)
        muscle_activations = self.muscle_activation(skeletal_embedding)
        
        # Predict physiological state (smooth muscle, vascular, etc.)
        physio_state = self.physio_predictor(
            skeletal_embedding, 
            temporal_features
        )
        
        return {
            "muscle_activations": muscle_activations,  # [B, T, num_muscles]
            "physiological_state": physio_state,  # [B, T, physio_dim]
            "skeletal_embedding": skeletal_embedding,  # [B, T, hidden_dim]
        }


class SpatioTemporalGNN(nn.Module):
    """Graph Neural Network for skeletal kinematics with temporal attention."""
    
    def __init__(
        self,
        num_joints: int,
        hidden_dim: int,
        num_layers: int,
    ):
        super().__init__()
        
        self.joint_embedding = nn.Linear(3, hidden_dim)
        
        # Temporal transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # Spatial graph convolution (simplified)
        self.spatial_conv = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
    def forward(self, skeletal_sequence: Tensor) -> Tensor:
        """
        Args:
            skeletal_sequence: [B, T, J, 3]
        Returns:
            embedding: [B, T, hidden_dim]
        """
        B, T, J, _ = skeletal_sequence.shape
        
        # Embed each joint
        joint_features = self.joint_embedding(skeletal_sequence)  # [B, T, J, hidden]
        
        # Reshape for temporal processing: [B*T, J, hidden]
        joint_features = joint_features.reshape(B * T, J, -1)
        
        # Spatial graph conv
        spatial_features = self.spatial_conv(joint_features)  # [B*T, J, hidden]
        
        # Pool over joints: [B*T, hidden]
        pooled = spatial_features.mean(dim=1)
        
        # Reshape for temporal: [B, T, hidden]
        pooled = pooled.reshape(B, T, -1)
        
        # Temporal transformer
        temporal_output = self.temporal_encoder(pooled)  # [B, T, hidden]
        
        return temporal_output


class MuscleActivationNetwork(nn.Module):
    """Predicts muscle group activations from skeletal embeddings."""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_muscles: int = 64):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_muscles),
            nn.Sigmoid(),  # Activation levels [0, 1]
        )
        
    def forward(self, skeletal_embedding: Tensor) -> Tensor:
        """
        Args:
            skeletal_embedding: [B, T, hidden_dim]
        Returns:
            muscle_activations: [B, T, num_muscles]
        """
        return self.network(skeletal_embedding)


class PhysiologicalStateNetwork(nn.Module):
    """Predicts physiological state (HRV, skin temp, vascular tone, etc.)."""
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int,
        physio_dim: int = 16,
    ):
        super().__init__()
        
        self.skeletal_proj = nn.Linear(input_dim, hidden_dim)
        self.temporal_proj = nn.Linear(64, hidden_dim)  # rPPG/thermal features
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, physio_dim),
        )
        
    def forward(
        self,
        skeletal_embedding: Tensor,
        temporal_features: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            skeletal_embedding: [B, T, hidden_dim]
            temporal_features: [B, T, 64] (rPPG/thermal)
        Returns:
            physio_state: [B, T, physio_dim]
        """
        skeletal_proj = self.skeletal_proj(skeletal_embedding)
        
        if temporal_features is not None:
            temporal_proj = self.temporal_proj(temporal_features)
            combined = torch.cat([skeletal_proj, temporal_proj], dim=-1)
        else:
            # Fallback: use zeros for temporal features
            temporal_proj = torch.zeros_like(skeletal_proj)
            combined = torch.cat([skeletal_proj, temporal_proj], dim=-1)
        
        return self.fusion(combined)
