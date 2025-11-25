"""
FedVuln: Federated Smart Contract Vulnerability Detection

Enhanced main script with command-line interface and experiment management.
"""

import argparse
import os
import json
import numpy as np
import torch
import random
from pathlib import Path

from fedvuln import FedVulnModel
from fedvuln.config import (
    ExperimentConfig, get_default_config, get_centralized_config,
    get_extreme_noniid_config, get_privacy_config
)
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.data.partitioning import (
    partition_iid, partition_dirichlet, get_client_statistics
)
from fedvuln.data.validation import DataValidator, validate_federated_partition
from fedvuln.federated.client import Client
from fedvuln.federated.server import Server


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(config: ExperimentConfig):
    """Load and prepare dataset."""
    print(f"Loading dataset from {config.data.contracts_dir}...")
    
    dataset = SmartContractDataset(
        root=config.data.data_root,
        raw_dir=config.data.contracts_dir
    )
    
    print(f"Loaded {len(dataset)} contracts")
    
    return dataset


def partition_dataset(dataset, config: ExperimentConfig, mode: str):
    """Partition dataset for federated learning."""
    labels = np.array([data.y.item() for data in dataset])
    
    if mode == 'centralized':
        client_data = {0: list(range(len(dataset)))}
    elif mode == 'iid':
        client_data = partition_iid(len(dataset), config.federated.num_clients)
    elif mode == 'dirichlet':
        client_data = partition_dirichlet(
            labels, config.federated.num_clients, 
            alpha=config.federated.dirichlet_alpha
        )
    else:
        raise ValueError(f"Unknown partition mode: {mode}")
    
    stats = get_client_statistics(client_data, labels)
    print(f"\nPartition statistics ({mode}):")
    print(f"  Clients: {stats['num_clients']}")
    print(f"  Samples per client: {stats['mean_size']:.1f} ± {stats['std_size']:.1f}")
    print(f"  Range: [{stats['min_size']}, {stats['max_size']}]")
    print(f"  Mean KL divergence: {stats['mean_kl_divergence']:.4f}")
    
    return client_data


def create_clients(dataset, client_data, config: ExperimentConfig, device):
    """Create client instances."""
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
    
    return clients


def run_experiment(args):
    """Run federated learning experiment."""
    if args.config_preset == 'default':
        config = get_default_config()
    elif args.config_preset == 'centralized':
        config = get_centralized_config()
    elif args.config_preset == 'extreme_noniid':
        config = get_extreme_noniid_config()
    elif args.config_preset == 'privacy':
        config = get_privacy_config(args.target_epsilon)
    else:
        raise ValueError(f"Unknown preset: {args.config_preset}")
    
    if args.num_clients:
        config.federated.num_clients = args.num_clients
    if args.rounds:
        config.federated.rounds = args.rounds
    if args.dirichlet_alpha:
        config.federated.dirichlet_alpha = args.dirichlet_alpha
    
    config.seed = args.seed
    config.device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    
    set_seed(config.seed)
    
    print("="*80)
    print("FedVuln: Federated Smart Contract Vulnerability Detection")
    print("="*80)
    print(f"\nExperiment: {args.experiment_name}")
    print(f"Config preset: {args.config_preset}")
    print(f"Device: {config.device}")
    print(f"Seed: {config.seed}")
    print()
    
    dataset = load_dataset(config)
    
    if len(dataset) == 0:
        print("ERROR: No dataset found. Please place contracts in:")
        print(f"  {config.data.contracts_dir}")
        return
    
    print(f"\nValidating dataset...")
    validator = DataValidator(expected_feature_dim=config.model.in_channels)
    is_valid, stats = validator.validate_dataset(dataset)
    
    if not is_valid:
        print("ERROR: Dataset validation failed:")
        print(validator.get_validation_report())
        print("\nDataset statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        return
    
    print(f"Dataset validated successfully")
    print(f"  Valid graphs: {stats['valid_graphs']}/{stats['total_graphs']}")
    print(f"  Avg nodes: {stats['node_count_mean']:.1f} ± {stats['node_count_std']:.1f}")
    print(f"  Avg edges: {stats['edge_count_mean']:.1f} ± {stats['edge_count_std']:.1f}")
    print(f"  Label distribution: {stats['label_distribution']}")
    print(f"  Class imbalance ratio: {stats['class_imbalance_ratio']:.2f}x")
    
    client_data = partition_dataset(dataset, config, args.partition_mode)
    
    print(f"\nInitializing model...")
    global_model = FedVulnModel(
        in_channels=config.model.in_channels,
        hidden_channels=config.model.hidden_channels,
        num_classes=config.model.num_classes
    ).to(config.device)
    
    num_params = sum(p.numel() for p in global_model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    clients = create_clients(dataset, client_data, config, config.device)
    
    server = Server(
        global_model=global_model,
        clients=clients,
        participation_rate=config.federated.participation_rate,
        device=config.device,
        enable_compression=config.federated.compression_ratio > 0,
        compression_ratio=config.federated.compression_ratio
    )
    
    print(f"\nStarting federated training...")
    print(f"  Rounds: {config.federated.rounds}")
    print(f"  Clients: {len(clients)}")
    print(f"  Participation: {config.federated.participation_rate*100:.0f}%")
    print(f"  Local epochs: {config.federated.local_epochs}")
    print()
    
    server.train(rounds=config.federated.rounds, local_epochs=config.federated.local_epochs)
    
    if args.save_model:
        save_path = Path(args.output_dir) / f"{args.experiment_name}_model.pt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(global_model.state_dict(), save_path)
        print(f"\nModel saved to: {save_path}")
    
    if config.privacy.enable_dp and hasattr(clients[0].privacy_engine, 'get_privacy_spent'):
        privacy_spent = clients[0].privacy_engine.get_privacy_spent()
        print(f"\nPrivacy Budget:")
        print(f"  ε = {privacy_spent.get('epsilon', 'N/A'):.2f}")
        print(f"  δ = {privacy_spent.get('delta', 'N/A')}")
        if 'optimal_alpha' in privacy_spent:
            print(f"  Optimal α = {privacy_spent['optimal_alpha']:.1f}")
    
    print("\nExperiment complete!")


def main():
    parser = argparse.ArgumentParser(
        description='FedVuln: Federated Smart Contract Vulnerability Detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--experiment-name', type=str, default='fedvuln_exp',
                       help='Experiment name for logging and saving')
    
    parser.add_argument('--config-preset', type=str, default='default',
                       choices=['default', 'centralized', 'extreme_noniid', 'privacy'],
                       help='Configuration preset to use')
    
    parser.add_argument('--partition-mode', type=str, default='dirichlet',
                       choices=['centralized', 'iid', 'dirichlet'],
                       help='Data partitioning strategy')
    
    parser.add_argument('--num-clients', type=int, default=None,
                       help='Number of clients (overrides preset)')
    
    parser.add_argument('--rounds', type=int, default=None,
                       help='Number of federated rounds (overrides preset)')
    
    parser.add_argument('--dirichlet-alpha', type=float, default=None,
                       help='Dirichlet concentration parameter for non-IID')
    
    parser.add_argument('--target-epsilon', type=float, default=1.0,
                       help='Target epsilon for privacy preset')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    parser.add_argument('--cpu', action='store_true',
                       help='Force CPU usage (disable CUDA)')
    
    parser.add_argument('--save-model', action='store_true',
                       help='Save trained model')
    
    parser.add_argument('--output-dir', type=str, default='./experiments',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    run_experiment(args)


if __name__ == '__main__':
    main()
