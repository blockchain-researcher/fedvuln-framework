"""
FedVuln Extreme Non-IID Training Example

Demonstrates training under extreme heterogeneity (Dirichlet alpha=0.008).
Paper reports 82.1% F1-score under these conditions with DAA.
"""

import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fedvuln import FedVulnModel, Client, Server
from fedvuln.config import get_extreme_noniid_config
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.data.partitioning import partition_dirichlet, get_client_statistics
import numpy as np


def main():
    print("="*80)
    print("FedVuln Extreme Non-IID Training Example")
    print("="*80)
    
    config = get_extreme_noniid_config()
    config.privacy.enable_dp = False
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    print("\nConfiguration:")
    print(f"  Clients: {config.federated.num_clients}")
    print(f"  Rounds: {config.federated.rounds}")
    print(f"  Dirichlet alpha: {config.federated.dirichlet_alpha} (extreme heterogeneity)")
    print(f"  Participation rate: {config.federated.participation_rate*100:.0f}%")
    
    print("\nLoading dataset...")
    dataset = SmartContractDataset(
        root='./data_real',
        raw_dir='./datasets/contracts'
    )
    
    if len(dataset) == 0:
        print("ERROR: No dataset found.")
        return
    
    print(f"Loaded {len(dataset)} contracts")
    
    print("\nPartitioning data with extreme heterogeneity...")
    labels = np.array([data.y.item() for data in dataset])
    client_data = partition_dirichlet(
        labels,
        config.federated.num_clients,
        config.federated.dirichlet_alpha
    )
    
    stats = get_client_statistics(client_data, labels)
    print(f"\nPartition statistics:")
    print(f"  Clients: {stats['num_clients']}")
    print(f"  Samples per client: {stats['mean_size']:.1f} ± {stats['std_size']:.1f}")
    print(f"  Range: [{stats['min_size']}, {stats['max_size']}]")
    print(f"  Mean KL divergence: {stats['mean_kl_divergence']:.4f}")
    print(f"  (Higher KL = more heterogeneity)")
    
    label_dist_analysis = []
    for client_id, indices in client_data.items():
        client_labels = labels[indices]
        unique, counts = np.unique(client_labels, return_counts=True)
        dominant_label = unique[np.argmax(counts)]
        dominant_ratio = counts.max() / len(client_labels)
        label_dist_analysis.append((client_id, dominant_label, dominant_ratio))
    
    highly_specialized = sum(1 for _, _, ratio in label_dist_analysis if ratio > 0.9)
    print(f"  Highly specialized clients (>90% one class): {highly_specialized}/{len(client_data)}")
    
    print("\nInitializing model...")
    global_model = FedVulnModel(
        in_channels=1247,
        hidden_channels=256,
        num_classes=2
    ).to(device)
    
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
                'enable_rdp': False
            }
        )
        clients.append(client)
    
    print("\nInitializing server with Divergence-Aware Aggregation...")
    server = Server(
        global_model=global_model,
        clients=clients,
        participation_rate=config.federated.participation_rate,
        device=device
    )
    
    print(f"\nDivergence-Aware Aggregation (DAA) details:")
    print(f"  - Geometric interpolation in parameter space")
    print(f"  - Angular divergence metric for weighting")
    print(f"  - 50% memory reduction vs SCAFFOLD")
    print(f"  - Paper result: 82.1% F1-score at alpha=0.008")
    
    print(f"\nStarting federated training...")
    print(f"  This may take a while with {config.federated.rounds} rounds...")
    print()
    
    server.train(
        rounds=config.federated.rounds,
        local_epochs=config.federated.local_epochs
    )
    
    print("\n" + "="*80)
    print("Training completed!")
    print("="*80)
    
    print("\nFinal evaluation:")
    metrics = server.evaluate()
    if metrics:
        print(f"  Accuracy:        {metrics.get('accuracy', 0):.4f}")
        print(f"  Precision:       {metrics.get('precision_macro', 0):.4f}")
        print(f"  Recall:          {metrics.get('recall_macro', 0):.4f}")
        print(f"  F1-Score (macro): {metrics.get('f1_macro', 0):.4f}")
        print(f"\n  Paper baseline (FedAvg):  69.8%")
        print(f"  Paper baseline (SCAFFOLD): 77.5%")
        print(f"  Paper result (FedVuln):   82.1%")
        
        achieved_f1 = metrics.get('f1_macro', 0)
        if achieved_f1 >= 0.75:
            print(f"\n Strong performance under extreme non-IID!")
        else:
            print(f"\n  Note: Performance may improve with more training rounds or data")


if __name__ == '__main__':
    main()

