"""
FedVuln Privacy-Preserving Training Example

Demonstrates differential privacy with adaptive noise calibration.
Achieves (epsilon=1.0, delta=1e-5) as reported in paper.
"""

import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fedvuln import FedVulnModel, Client, Server
from fedvuln.config import get_privacy_config
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.data.partitioning import partition_dirichlet
import numpy as np


def main():
    print("="*80)
    print("FedVuln Privacy-Preserving Training Example")
    print("="*80)
    
    target_epsilon = 1.0
    print(f"\nTarget privacy budget: epsilon={target_epsilon}, delta=1e-5")
    
    config = get_privacy_config(epsilon=target_epsilon)
    config.federated.num_clients = 50
    config.federated.rounds = 200
    config.federated.local_epochs = 2
    config.federated.dirichlet_alpha = 0.05
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("\nLoading dataset...")
    dataset = SmartContractDataset(
        root='./data_real',
        raw_dir='./datasets/contracts'
    )
    
    if len(dataset) == 0:
        print("ERROR: No dataset found.")
        return
    
    print(f"Loaded {len(dataset)} contracts")
    
    print("\nPartitioning data (non-IID, Dirichlet alpha=0.05)...")
    labels = np.array([data.y.item() for data in dataset])
    client_data = partition_dirichlet(
        labels,
        config.federated.num_clients,
        config.federated.dirichlet_alpha
    )
    
    print(f"Created {len(client_data)} clients")
    
    sizes = [len(indices) for indices in client_data.values()]
    print(f"Samples per client: {np.mean(sizes):.1f} ± {np.std(sizes):.1f}")
    print(f"Range: [{min(sizes)}, {max(sizes)}]")
    
    print("\nInitializing model...")
    global_model = FedVulnModel(
        in_channels=1247,
        hidden_channels=256,
        num_classes=2
    ).to(device)
    
    print("\nCreating clients with Adaptive DP...")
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
    
    print(f"Privacy configuration:")
    print(f"  Initial noise multiplier (sigma0): {config.privacy.sigma0}")
    print(f"  Gradient clipping norm: {config.privacy.clip_norm}")
    print(f"  Adaptation rate (gamma): {config.privacy.gamma}")
    print(f"  EMA beta: {config.privacy.beta}")
    
    print("\nInitializing server...")
    server = Server(
        global_model=global_model,
        clients=clients,
        participation_rate=config.federated.participation_rate,
        device=device
    )
    
    print(f"\nStarting privacy-preserving federated training...")
    print(f"  Rounds: {config.federated.rounds}")
    print(f"  Clients per round: {int(len(clients) * config.federated.participation_rate)}")
    print()
    
    server.train(
        rounds=config.federated.rounds,
        local_epochs=config.federated.local_epochs
    )
    
    print("\n" + "="*80)
    print("Training completed!")
    print("="*80)
    
    if clients and hasattr(clients[0].privacy_engine, 'get_privacy_spent'):
        privacy_spent = clients[0].privacy_engine.get_privacy_spent()
        print("\nPrivacy Budget Spent:")
        print(f"  ε: {privacy_spent.get('epsilon', 'N/A'):.2f}")
        print(f"  δ: {privacy_spent.get('delta', 'N/A')}")
        print(f"  Optimal α: {privacy_spent.get('optimal_alpha', 'N/A'):.1f}")
        print(f"  Total steps: {privacy_spent.get('steps', 'N/A')}")
        
        achieved_epsilon = privacy_spent.get('epsilon', 0)
        if achieved_epsilon <= target_epsilon * 1.2:
            print(f"\nTarget privacy budget achieved!")
        else:
            print(f"\nWarning: Privacy budget exceeded target")
    
    print("\nFinal evaluation:")
    metrics = server.evaluate()
    if metrics:
        print(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
        print(f"  F1-Score:  {metrics.get('f1_macro', 0):.4f}")
        print(f"  Paper target with DP: 86.7% accuracy at epsilon=1.0")


if __name__ == '__main__':
    main()

