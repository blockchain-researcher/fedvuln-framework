"""
FedVuln Quickstart Example

Demonstrates basic usage of FedVuln framework for federated vulnerability detection.
"""

import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fedvuln import FedVulnModel, Client, Server
from fedvuln.config import get_default_config
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.data.partitioning import partition_dirichlet
import numpy as np


def main():
    print("="*80)
    print("FedVuln Quickstart Example")
    print("="*80)
    
    config = get_default_config()
    config.federated.num_clients = 5
    config.federated.rounds = 10
    config.federated.local_epochs = 1
    config.federated.dirichlet_alpha = 0.1
    config.privacy.enable_dp = False
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    print("\nLoading dataset...")
    dataset = SmartContractDataset(
        root='./data_real',
        raw_dir='./datasets/contracts'
    )
    
    if len(dataset) == 0:
        print("ERROR: No dataset found. Please place contracts in ./datasets/contracts/")
        print("Expected structure:")
        print("  datasets/contracts/")
        print("    - contract1.sol")
        print("    - contract2.sol")
        print("    - ...")
        print("    - labels.csv (format: contract,label)")
        return
    
    print(f"Loaded {len(dataset)} contracts")
    
    print("\nPartitioning data across clients...")
    labels = np.array([data.y.item() for data in dataset])
    client_data = partition_dirichlet(
        labels, 
        config.federated.num_clients,
        config.federated.dirichlet_alpha
    )
    
    print(f"Created {len(client_data)} clients")
    for client_id, indices in client_data.items():
        print(f"  Client {client_id}: {len(indices)} contracts")
    
    print("\nInitializing global model...")
    global_model = FedVulnModel(
        in_channels=1247,
        hidden_channels=256,
        num_classes=2
    ).to(device)
    
    num_params = sum(p.numel() for p in global_model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    print("\nCreating federated clients...")
    clients = []
    for client_id, indices in client_data.items():
        client_dataset = [dataset[i] for i in indices]
        
        client = Client(
            client_id=client_id,
            dataset=client_dataset,
            config={
                'lr': config.training.lr,
                'weight_decay': config.training.weight_decay,
                'batch_size': config.training.batch_size
            },
            device=device,
            privacy_config={
                'sigma0': config.privacy.sigma0,
                'clip_norm': config.privacy.clip_norm,
                'gamma': config.privacy.gamma,
                'beta': config.privacy.beta,
                'delta': config.privacy.target_delta,
                'enable_rdp': config.privacy.enable_dp
            }
        )
        clients.append(client)
    
    print("\nInitializing federated server...")
    server = Server(
        global_model=global_model,
        clients=clients,
        participation_rate=config.federated.participation_rate,
        device=device,
        enable_compression=True,
        compression_ratio=0.01
    )
    
    print(f"\nStarting federated training...")
    print(f"  Rounds: {config.federated.rounds}")
    print(f"  Local epochs: {config.federated.local_epochs}")
    print(f"  Participation rate: {config.federated.participation_rate*100:.0f}%")
    print(f"  Compression: enabled (Top-1%)")
    print()
    
    server.train(
        rounds=config.federated.rounds,
        local_epochs=config.federated.local_epochs
    )
    
    print("\n" + "="*80)
    print("Training completed successfully!")
    print("="*80)
    
    print("\nFinal evaluation:")
    final_metrics = server.evaluate()
    if final_metrics:
        print(f"  Accuracy:  {final_metrics.get('accuracy', 0):.4f}")
        print(f"  Precision: {final_metrics.get('precision_macro', 0):.4f}")
        print(f"  Recall:    {final_metrics.get('recall_macro', 0):.4f}")
        print(f"  F1-Score:  {final_metrics.get('f1_macro', 0):.4f}")


if __name__ == '__main__':
    main()

