import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from typing import Dict, Any
from ..models.fedvuln import FedVulnModel
from .privacy import AdaptiveDP

class Client:
    """
    Federated Client.
    Handles local training with Adaptive DP.
    """
    def __init__(self, client_id: int, dataset: Any, config: Dict[str, Any], 
                 device: torch.device, privacy_config: Dict[str, Any]):
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.config = config
        
        self.train_loader = DataLoader(dataset, batch_size=config.get('batch_size', 32), shuffle=True)
        
        self.privacy_engine = AdaptiveDP(
            sigma0=privacy_config.get('sigma0', 0.8),
            clip_norm=privacy_config.get('clip_norm', 1.0),
            gamma=privacy_config.get('gamma', 0.1),
            beta=privacy_config.get('beta', 0.9),
            delta=privacy_config.get('delta', 1e-5),
            enable_rdp=privacy_config.get('enable_rdp', True)
        )
        
    def train(self, global_model: FedVulnModel, epochs: int = 2) -> FedVulnModel:
        """
        Local training loop with Adaptive DP and comprehensive error handling.
        
        Args:
            global_model: Current global model
            epochs: Number of local training epochs
            
        Returns:
            Updated local model (on CPU)
            
        Raises:
            RuntimeError: If training fails
        """
        from ..models.losses import FocalLoss
        
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        
        if global_model is None:
            raise ValueError("global_model cannot be None")
        
        try:
            local_model = FedVulnModel(
                in_channels=global_model.embedding.W_r.in_features,
                hidden_channels=global_model.embedding.W_r.out_features
            ).to(self.device)
            local_model.load_state_dict(global_model.state_dict())
            local_model.train()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize local model: {e}")
        
        optimizer = optim.AdamW(
            local_model.parameters(),
            lr=self.config.get('lr', 2e-3),
            weight_decay=self.config.get('weight_decay', 5e-4)
        )
        criterion = FocalLoss(gamma=2.0)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            try:
                for batch in self.train_loader:
                    try:
                        batch = batch.to(self.device)
                        optimizer.zero_grad()
                        
                        logits = local_model(batch.x, batch.edge_index, batch.batch)
                        
                        if not torch.isfinite(logits).all():
                            print(f"Warning: Non-finite logits detected, skipping batch")
                            continue
                        
                        loss = criterion(logits, batch.y)
                        
                        if not torch.isfinite(loss):
                            print(f"Warning: Non-finite loss detected, skipping batch")
                            continue
                        
                        loss.backward()
                        
                        self.privacy_engine.step(local_model, optimizer)
                        
                        epoch_loss += loss.item()
                        num_batches += 1
                        
                    except RuntimeError as e:
                        if 'out of memory' in str(e):
                            print(f"Warning: OOM error, skipping batch")
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            continue
                        else:
                            raise
            
            except Exception as e:
                print(f"Error in epoch {epoch+1}/{epochs}: {e}")
                raise RuntimeError(f"Client {self.client_id} training failed") from e
            
            if num_batches > 0:
                avg_loss = epoch_loss / num_batches
            else:
                print(f"Warning: No valid batches in epoch {epoch+1}")
        
        try:
            local_model_cpu = local_model.cpu()
            
            for name, param in local_model_cpu.named_parameters():
                if not torch.isfinite(param).all():
                    raise ValueError(f"Non-finite parameters in {name}")
            
            return local_model_cpu
            
        except Exception as e:
            raise RuntimeError(f"Failed to finalize model: {e}")
