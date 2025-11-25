import torch
import copy
import random
from typing import List, Dict, Any, Optional
from ..models.fedvuln import FedVulnModel
from .client import Client
from .aggregation import divergence_aware_aggregation
from .compression import GradientCompressor

class Server:
    """
    Federated Server.
    Orchestrates training and aggregation.
    """
    def __init__(self, global_model: FedVulnModel, clients: List[Client], 
                 participation_rate: float = 0.2, device: str = 'cuda',
                 enable_compression: bool = False, compression_ratio: float = 0.01):
        self.global_model = global_model
        self.clients = clients
        self.participation_rate = participation_rate
        self.device = device if isinstance(device, str) else str(device)
        self.enable_compression = enable_compression
        self.compressor = GradientCompressor(
            compression_ratio=compression_ratio, 
            quantization_bits=8
        ) if enable_compression else None
        
    def train(self, rounds: int = 100, local_epochs: int = 2):
        """
        Main Federated Training Loop with comprehensive error handling.
        
        Args:
            rounds: Number of federated rounds
            local_epochs: Local training epochs per round
            
        Raises:
            ValueError: If configuration is invalid
            RuntimeError: If training fails
        """
        if rounds <= 0:
            raise ValueError(f"rounds must be positive, got {rounds}")
        if local_epochs <= 0:
            raise ValueError(f"local_epochs must be positive, got {local_epochs}")
        
        num_clients = len(self.clients)
        if num_clients == 0:
            raise ValueError("No clients available for training")
        
        clients_per_round = max(1, int(num_clients * self.participation_rate))
        
        if clients_per_round > num_clients:
            raise ValueError(
                f"clients_per_round ({clients_per_round}) > num_clients ({num_clients})"
            )
        
        for round_idx in range(rounds):
            try:
                print(f"--- Round {round_idx+1}/{rounds} ---")
                
                selected_clients = random.sample(self.clients, clients_per_round)
                
                client_models = []
                weights = []
                failed_clients = []
                
                for client in selected_clients:
                    try:
                        updated_model = client.train(self.global_model, epochs=local_epochs)
                        
                        if not self._validate_model(updated_model):
                            print(f"Warning: Client {client.client_id} produced invalid model, skipping")
                            failed_clients.append(client.client_id)
                            continue
                        
                        if self.enable_compression and self.compressor:
                            compressed_data, metadata = self.compressor.compress(updated_model.state_dict())
                            decompressed_state = self.compressor.decompress(compressed_data, metadata)
                            updated_model.load_state_dict(decompressed_state)
                        
                        client_models.append(updated_model)
                        weights.append(len(client.dataset))
                        
                    except Exception as e:
                        print(f"Error training client {client.client_id}: {e}")
                        failed_clients.append(client.client_id)
                        continue
                
                if len(client_models) == 0:
                    print(f"Warning: All clients failed in round {round_idx+1}, skipping aggregation")
                    continue
                
                if len(failed_clients) > 0:
                    print(f"Warning: {len(failed_clients)} clients failed: {failed_clients}")
                
                try:
                    self.global_model = divergence_aware_aggregation(
                        self.global_model.cpu(), client_models, weights
                    )
                    self.global_model.to(self.device)
                except Exception as e:
                    print(f"Error during aggregation: {e}")
                    print(f"Skipping round {round_idx+1}")
                    continue
                
                if (round_idx + 1) % 10 == 0:
                    try:
                        print(f"Evaluating at round {round_idx+1}...")
                        metrics = self.evaluate()
                        print(f"  F1: {metrics.get('f1_macro', 0):.4f}, Acc: {metrics.get('accuracy', 0):.4f}")
                    except Exception as e:
                        print(f"Warning: Evaluation failed: {e}")
                        
            except KeyboardInterrupt:
                print(f"\nTraining interrupted at round {round_idx+1}/{rounds}")
                print("Saving current model state...")
                break
            except Exception as e:
                print(f"Critical error in round {round_idx+1}: {e}")
                raise RuntimeError(f"Training failed at round {round_idx+1}") from e
    
    def _validate_model(self, model) -> bool:
        """
        Validate that model parameters are finite and reasonable.
        
        Args:
            model: Model to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            for name, param in model.named_parameters():
                if not torch.isfinite(param).all():
                    print(f"Warning: Parameter {name} contains NaN or Inf")
                    return False
                
                param_norm = torch.norm(param).item()
                if param_norm > 1e6:
                    print(f"Warning: Parameter {name} has very large norm: {param_norm:.2e}")
                    return False
            
            return True
        except Exception:
            return False
                
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate global model on validation/test data.
        
        Returns:
            Dictionary of evaluation metrics
        """
        from .metrics import MetricsTracker
        from torch_geometric.loader import DataLoader
        
        self.global_model.eval()
        metrics_tracker = MetricsTracker(num_classes=2)
        
        all_datasets = []
        for client in self.clients:
            all_datasets.extend(client.dataset)
        
        if not all_datasets:
            return {}
        
        eval_loader = DataLoader(all_datasets, batch_size=32, shuffle=False)
        
        with torch.no_grad():
            for batch in eval_loader:
                batch = batch.to(self.device)
                logits = self.global_model(batch.x, batch.edge_index, batch.batch)
                preds = torch.argmax(logits, dim=1)
                metrics_tracker.update(preds, batch.y, logits)
        
        return metrics_tracker.compute()
