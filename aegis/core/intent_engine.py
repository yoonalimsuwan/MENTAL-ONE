# aegis/core/intent_engine.py
import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Optional
import torch.nn.functional as F

class IntentInferenceEngine(nn.Module):
    """
    LLM-based intent inference engine.
    Processes biomechanical state vectors and contextual information
    to predict intent and threat level.
    """
    
    def __init__(
        self,
        biomech_dim: int = 512,
        physio_dim: int = 512,
        perception_dim: int = 512,
        hidden_dim: int = 1024,
        num_layers: int = 12,
        num_heads: int = 16,
        vocab_size: int = 50000,  # For LLM tokenizer
    ):
        super().__init__()
        
        # Project different modalities to common dimension
        self.biomech_proj = nn.Linear(biomech_dim, hidden_dim)
        self.physio_proj = nn.Linear(physio_dim, hidden_dim)
        self.perception_proj = nn.Linear(perception_dim, hidden_dim)
        
        # Temporal transformer for sequence modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        
        # Intent classification heads
        self.threat_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 5),  # 5 threat levels
        )
        
        self.intent_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 20),  # 20 intent categories
        )
        
        # Confidence scorer
        self.confidence_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        
    def forward(
        self,
        biomech_state: Tensor,      # [B, T, biomech_dim]
        physio_state: Tensor,       # [B, T, physio_dim]
        perception_state: Tensor,   # [B, T, perception_dim]
        context_embedding: Optional[Tensor] = None,  # [B, T, hidden_dim]
    ) -> Dict[str, Tensor]:
        """
        Predict intent and threat level from multi-modal state.
        """
        # Project to common dimension
        biomech_emb = self.biomech_proj(biomech_state)
        physio_emb = self.physio_proj(physio_state)
        perception_emb = self.perception_proj(perception_state)
        
        # Combine modalities
        combined = biomech_emb + physio_emb + perception_emb
        
        if context_embedding is not None:
            combined = combined + context_embedding
        
        # Temporal transformer
        temporal_features = self.temporal_transformer(combined)
        
        # Pool over time (use last timestep or attention pooling)
        pooled = temporal_features[:, -1, :]  # [B, hidden_dim]
        
        # Classify threat level
        threat_logits = self.threat_classifier(pooled)
        threat_probs = F.softmax(threat_logits, dim=-1)
        
        # Classify intent
        intent_logits = self.intent_classifier(pooled)
        intent_probs = F.softmax(intent_logits, dim=-1)
        
        # Compute confidence
        confidence = self.confidence_scorer(pooled)
        
        return {
            "threat_level": threat_probs,           # [B, 5]
            "intent_distribution": intent_probs,    # [B, 20]
            "confidence": confidence,               # [B, 1]
            "temporal_features": temporal_features, # [B, T, hidden_dim]
        }
