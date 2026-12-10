# aegis/training/ddp_setup.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional

def setup_ddp(
    rank: int,
    world_size: int,
    backend: str = "nccl",
) -> None:
    """Initialize distributed training."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )
    
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    """Cleanup distributed training."""
    dist.destroy_process_group()


def wrap_model_ddp(
    model: torch.nn.Module,
    device_id: int,
    find_unused_parameters: bool = False,
) -> DDP:
    """Wrap model with DistributedDataParallel."""
    model = model.to(device_id)
    model = DDP(
        model,
        device_ids=[device_id],
        find_unused_parameters=find_unused_parameters,
    )
    return model


# aegis/training/trainer.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Optional
import tqdm

class AEGISTrainer:
    """
    Production-level trainer with:
    - Multi-GPU DDP
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Physics-informed loss
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = "cuda",
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        
        self.scaler = GradScaler(enabled=use_amp)
        self.global_step = 0
        
    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        rank: int = 0,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm.tqdm(
            dataloader,
            desc=f"Epoch {epoch}",
            disable=(rank != 0),
        )
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(progress_bar):
            # Forward pass with mixed precision
            with autocast(enabled=self.use_amp):
                outputs = self.model(batch)
                loss = self.compute_loss(outputs, batch)
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm,
                )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({"loss": total_loss / num_batches})
        
        avg_loss = total_loss / num_batches
        
        return {"train_loss": avg_loss}
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute combined loss:
        - Task loss (threat/intent classification)
        - Physics-informed loss
        - Reconstruction loss
        """
        # Task loss (cross-entropy for classification)
        threat_loss = nn.functional.cross_entropy(
            outputs["threat_logits"],
            batch["threat_labels"],
        )
        
        intent_loss = nn.functional.cross_entropy(
            outputs["intent_logits"],
            batch["intent_labels"],
        )
        
        # Physics loss (if surrogate models are used)
        physics_loss = torch.tensor(0.0, device=threat_loss.device)
        if "physics_surrogate_outputs" in outputs:
            for surrogate_name, surrogate_output in outputs["physics_surrogate_outputs"].items():
                # Compute physics-informed loss for each surrogate
                physics_loss = physics_loss + surrogate_output["physics_loss"]
        
        # Reconstruction loss (optional)
        recon_loss = torch.tensor(0.0, device=threat_loss.device)
        if "reconstructed_input" in outputs:
            recon_loss = nn.functional.mse_loss(
                outputs["reconstructed_input"],
                batch["input"],
            )
        
        # Combined loss with weighting
        total_loss = (
            threat_loss +
            0.5 * intent_loss +
            0.1 * physics_loss +
            0.01 * recon_loss
        )
        
        return total_loss
