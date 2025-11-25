"""
Unit tests for federated learning components.

Tests client training, server aggregation, and communication.
"""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data

from fedvuln.models.fedvuln import FedVulnModel
from fedvuln.federated.client import Client
from fedvuln.federated.server import Server
from fedvuln.federated.aggregation import divergence_aware_aggregation
from fedvuln.data.partitioning import partition_iid, partition_dirichlet


class TestDivergenceAwareAggregation:
    """Tests for DAA aggregation algorithm."""
    
    def test_basic_aggregation(self):
        """Test basic aggregation functionality."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        client_models = []
        for _ in range(3):
            client_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
            client_model.load_state_dict(global_model.state_dict())
            
            for param in client_model.parameters():
                param.data.add_(torch.randn_like(param.data) * 0.01)
            
            client_models.append(client_model)
        
        weights = [100, 150, 200]
        
        updated_model = divergence_aware_aggregation(global_model, client_models, weights)
        
        assert updated_model is not None
        for param in updated_model.parameters():
            assert not torch.isnan(param).any()
            assert not torch.isinf(param).any()
    
    def test_weight_validation(self):
        """Test weight validation in aggregation."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        client_models = [FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)]
        
        with pytest.raises(ValueError, match="All weights must be positive"):
            divergence_aware_aggregation(global_model, client_models, [-1])
        
        with pytest.raises(ValueError, match="Weights contain NaN or Inf"):
            divergence_aware_aggregation(global_model, client_models, [float('nan')])
    
    def test_empty_client_list(self):
        """Test error handling for empty client list."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        with pytest.raises(ValueError, match="client_models list is empty"):
            divergence_aware_aggregation(global_model, [], [])
    
    def test_parameter_mismatch(self):
        """Test error detection for mismatched parameters."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        client_model = FedVulnModel(in_channels=1247, hidden_channels=256, num_classes=2)
        
        with pytest.raises(ValueError):
            divergence_aware_aggregation(global_model, [client_model], [1.0])


class TestDataPartitioning:
    """Tests for data partitioning strategies."""
    
    def test_iid_partition(self):
        """Test IID partitioning."""
        dataset_size = 1000
        num_clients = 10
        
        client_data = partition_iid(dataset_size, num_clients)
        
        assert len(client_data) == num_clients
        assert sum(len(indices) for indices in client_data.values()) == dataset_size
        
        for indices in client_data.values():
            assert len(indices) > 0
    
    def test_dirichlet_partition(self):
        """Test Dirichlet non-IID partitioning."""
        labels = np.array([0] * 500 + [1] * 500)
        num_clients = 10
        alpha = 0.1
        
        client_data = partition_dirichlet(labels, num_clients, alpha)
        
        assert len(client_data) == num_clients
        assert sum(len(indices) for indices in client_data.values()) == len(labels)
        
        for indices in client_data.values():
            assert len(indices) > 0
            client_labels = labels[indices]
            assert len(np.unique(client_labels)) <= 2
    
    def test_extreme_noniid(self):
        """Test extreme non-IID partitioning with alpha=0.008."""
        labels = np.array([0] * 400 + [1] * 400 + [2] * 200)
        num_clients = 20
        alpha = 0.008
        
        client_data = partition_dirichlet(labels, num_clients, alpha)
        
        assert len(client_data) == num_clients
        
        label_distributions = []
        for indices in client_data.values():
            client_labels = labels[indices]
            unique, counts = np.unique(client_labels, return_counts=True)
            label_distributions.append(len(unique))
        
        mean_unique_labels = np.mean(label_distributions)
        assert mean_unique_labels < 3


class TestClient:
    """Tests for federated client."""
    
    def create_dummy_dataset(self, size: int = 10):
        """Create dummy dataset for testing."""
        dataset = []
        for _ in range(size):
            x = torch.randn(5, 1247)
            edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
            y = torch.tensor([0], dtype=torch.long)
            data = Data(x=x, edge_index=edge_index, y=y)
            dataset.append(data)
        return dataset
    
    def test_client_initialization(self):
        """Test client initialization."""
        dataset = self.create_dummy_dataset(10)
        
        client = Client(
            client_id=0,
            dataset=dataset,
            config={'lr': 1e-3, 'weight_decay': 1e-4, 'batch_size': 4},
            device='cpu',
            privacy_config={
                'sigma0': 0.8,
                'clip_norm': 1.0,
                'gamma': 0.1,
                'beta': 0.9,
                'delta': 1e-5,
                'enable_rdp': False
            }
        )
        
        assert client.client_id == 0
        assert len(client.dataset) == 10
    
    def test_client_training(self):
        """Test local training on client."""
        dataset = self.create_dummy_dataset(10)
        
        client = Client(
            client_id=0,
            dataset=dataset,
            config={'lr': 1e-3, 'weight_decay': 1e-4, 'batch_size': 4},
            device='cpu',
            privacy_config={
                'sigma0': 0.8,
                'clip_norm': 1.0,
                'gamma': 0.1,
                'beta': 0.9,
                'delta': 1e-5,
                'enable_rdp': False
            }
        )
        
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        updated_model = client.train(global_model, epochs=1)
        
        assert updated_model is not None
        for param in updated_model.parameters():
            assert not torch.isnan(param).any()


class TestServer:
    """Tests for federated server."""
    
    def create_dummy_clients(self, num_clients: int = 5):
        """Create dummy clients for testing."""
        clients = []
        for i in range(num_clients):
            dataset = []
            for _ in range(10):
                x = torch.randn(5, 1247)
                edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
                y = torch.tensor([0], dtype=torch.long)
                data = Data(x=x, edge_index=edge_index, y=y)
                dataset.append(data)
            
            client = Client(
                client_id=i,
                dataset=dataset,
                config={'lr': 1e-3, 'weight_decay': 1e-4, 'batch_size': 4},
                device='cpu',
                privacy_config={
                    'sigma0': 0.8,
                    'clip_norm': 1.0,
                    'gamma': 0.1,
                    'beta': 0.9,
                    'delta': 1e-5,
                    'enable_rdp': False
                }
            )
            clients.append(client)
        return clients
    
    def test_server_initialization(self):
        """Test server initialization."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        clients = self.create_dummy_clients(5)
        
        server = Server(
            global_model=global_model,
            clients=clients,
            participation_rate=0.5,
            device='cpu'
        )
        
        assert server.global_model is not None
        assert len(server.clients) == 5
    
    def test_single_round_training(self):
        """Test one round of federated training."""
        global_model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        clients = self.create_dummy_clients(3)
        
        server = Server(
            global_model=global_model,
            clients=clients,
            participation_rate=1.0,
            device='cpu'
        )
        
        initial_params = [p.clone() for p in global_model.parameters()]
        
        server.train(rounds=1, local_epochs=1)
        
        updated_params = list(global_model.parameters())
        
        params_changed = any(
            not torch.allclose(init, updated)
            for init, updated in zip(initial_params, updated_params)
        )
        assert params_changed


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
