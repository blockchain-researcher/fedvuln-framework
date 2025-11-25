"""
Benchmarking script for FedVuln performance analysis.

Measures runtime, memory usage, communication volume, and scalability.
"""

import argparse
import time
import torch
import psutil
import os
from pathlib import Path
import numpy as np
from torch_geometric.loader import DataLoader

from fedvuln import FedVulnModel
from fedvuln.data.dataset import SmartContractDataset
from fedvuln.data.partitioning import partition_dirichlet
from fedvuln.federated.client import Client
from fedvuln.federated.server import Server
from fedvuln.config import ExperimentConfig, get_default_config


def get_memory_usage():
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def benchmark_model_inference(model: FedVulnModel, dataset: SmartContractDataset, 
                              device: str, num_samples: int = 100):
    """Benchmark forward and backward pass timing."""
    print("\n" + "="*80)
    print("Model Inference Benchmark")
    print("="*80)
    
    loader = DataLoader(dataset[:num_samples], batch_size=32, shuffle=False)
    model.to(device)
    model.train()
    
    forward_times = []
    backward_times = []
    
    for batch in loader:
        batch = batch.to(device)
        
        start = time.time()
        logits = model(batch.x, batch.edge_index, batch.batch)
        torch.cuda.synchronize() if device == 'cuda' else None
        forward_time = time.time() - start
        forward_times.append(forward_time * 1000)
        
        loss = logits.sum()
        
        start = time.time()
        loss.backward()
        torch.cuda.synchronize() if device == 'cuda' else None
        backward_time = time.time() - start
        backward_times.append(backward_time * 1000)
        
        model.zero_grad()
    
    print(f"Forward pass:  {np.mean(forward_times):.2f} ± {np.std(forward_times):.2f} ms")
    print(f"Backward pass: {np.mean(backward_times):.2f} ± {np.std(backward_times):.2f} ms")
    print(f"Total:         {np.mean(forward_times) + np.mean(backward_times):.2f} ms")
    
    return {
        'forward_mean': np.mean(forward_times),
        'forward_std': np.std(forward_times),
        'backward_mean': np.mean(backward_times),
        'backward_std': np.std(backward_times)
    }


def benchmark_federated_round(config: ExperimentConfig, dataset: SmartContractDataset,
                              device: str):
    """Benchmark one federated learning round."""
    print("\n" + "="*80)
    print("Federated Round Benchmark")
    print("="*80)
    
    labels = np.array([data.y.item() for data in dataset])
    client_data = partition_dirichlet(labels, config.federated.num_clients, 
                                     config.federated.dirichlet_alpha)
    
    global_model = FedVulnModel(
        in_channels=config.model.in_channels,
        hidden_channels=config.model.hidden_channels,
        num_classes=config.model.num_classes
    ).to(device)
    
    clients = []
    for client_id, indices in list(client_data.items())[:10]:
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
    
    server = Server(
        global_model=global_model,
        clients=clients,
        participation_rate=0.5,
        device=device
    )
    
    mem_before = get_memory_usage()
    
    start = time.time()
    server.train(rounds=1, local_epochs=1)
    round_time = time.time() - start
    
    mem_after = get_memory_usage()
    
    print(f"Round time:     {round_time:.2f} seconds")
    print(f"Memory usage:   {mem_after:.2f} MB (delta: {mem_after - mem_before:.2f} MB)")
    print(f"Clients/round:  {len(clients) // 2}")
    
    return {
        'round_time': round_time,
        'memory_mb': mem_after,
        'memory_delta': mem_after - mem_before
    }


def benchmark_scalability(dataset: SmartContractDataset, device: str, 
                          client_counts: list = [10, 20, 50]):
    """Benchmark scaling with different client counts."""
    print("\n" + "="*80)
    print("Scalability Benchmark")
    print("="*80)
    
    results = []
    
    for num_clients in client_counts:
        print(f"\nTesting with {num_clients} clients...")
        
        config = get_default_config()
        config.federated.num_clients = num_clients
        config.federated.rounds = 1
        config.federated.dirichlet_alpha = 0.1
        
        start = time.time()
        stats = benchmark_federated_round(config, dataset, device)
        elapsed = time.time() - start
        
        results.append({
            'num_clients': num_clients,
            'time': elapsed,
            'memory': stats['memory_mb']
        })
    
    print("\n" + "-"*80)
    print("Scalability Summary:")
    print(f"{'Clients':<10} {'Time (s)':<15} {'Memory (MB)':<15}")
    print("-"*80)
    for r in results:
        print(f"{r['num_clients']:<10} {r['time']:<15.2f} {r['memory']:<15.2f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='FedVuln Benchmarking')
    parser.add_argument('--dataset', type=str, default='./datasets/contracts',
                       help='Path to dataset')
    parser.add_argument('--num-clients', type=int, default=20,
                       help='Number of clients for federated round benchmark')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--inference-only', action='store_true',
                       help='Only run inference benchmark')
    parser.add_argument('--federated-only', action='store_true',
                       help='Only run federated benchmark')
    parser.add_argument('--scalability', action='store_true',
                       help='Run scalability benchmark')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    print(f"Using device: {device}")
    
    print("Loading dataset...")
    dataset = SmartContractDataset(root='./data_test', raw_dir=args.dataset)
    print(f"Loaded {len(dataset)} contracts")
    
    if not args.federated_only:
        model = FedVulnModel(in_channels=1247, hidden_channels=256, num_classes=2)
        benchmark_model_inference(model, dataset, device)
    
    if not args.inference_only:
        if args.scalability:
            benchmark_scalability(dataset, device, client_counts=[10, 20, 50])
        else:
            config = get_default_config()
            config.federated.num_clients = args.num_clients
            benchmark_federated_round(config, dataset, device)
    
    print("\n" + "="*80)
    print("Benchmark Complete")
    print("="*80)


if __name__ == '__main__':
    main()
