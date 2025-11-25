"""
Unit tests for FedVuln model components.

Tests tensor network layers, Neural ODE, and loss functions.
"""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data

from fedvuln.models.fedvuln import FedVulnModel
from fedvuln.models.layers import ComplexTensorLayer, ComplexEmbedding
from fedvuln.models.neural_ode import NeuralODE
from fedvuln.models.losses import FocalLoss


class TestComplexTensorLayer:
    """Tests for complex tensor network layer with unitary constraints."""
    
    def test_unitary_constraint(self):
        """Verify that transformation matrix is unitary: U^† U = I."""
        layer = ComplexTensorLayer(256, 256)
        U = layer.get_unitary_matrix()
        
        identity = torch.matmul(U.conj().T, U)
        eye = torch.eye(256, dtype=torch.complex64)
        
        assert torch.allclose(identity, eye, atol=1e-4), "Unitary constraint violated"
    
    def test_forward_pass(self):
        """Test forward pass with complex-valued inputs."""
        layer = ComplexTensorLayer(128, 128)
        x_real = torch.randn(10, 128)
        x_imag = torch.randn(10, 128)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        
        out_real, out_imag = layer(x_real, x_imag, edge_index)
        
        assert out_real.shape == (10, 128)
        assert out_imag.shape == (10, 128)
        assert not torch.isnan(out_real).any()
        assert not torch.isnan(out_imag).any()
    
    def test_dimension_adaptation(self):
        """Test layer can adapt between different dimensions."""
        layer = ComplexTensorLayer(64, 128)
        x_real = torch.randn(10, 64)
        x_imag = torch.randn(10, 64)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        
        out_real, out_imag = layer(x_real, x_imag, edge_index)
        
        assert out_real.shape == (10, 128)
        assert out_imag.shape == (10, 128)


class TestComplexEmbedding:
    """Tests for complex embedding layer."""
    
    def test_embedding_output_shape(self):
        """Test embedding produces correct output shape."""
        embedding = ComplexEmbedding(1247, 256)
        x = torch.randn(10, 1247)
        
        real, imag = embedding(x)
        
        assert real.shape == (10, 256)
        assert imag.shape == (10, 256)
    
    def test_embedding_nonlinearity(self):
        """Test embedding applies nonlinear activation."""
        embedding = ComplexEmbedding(100, 50)
        x = torch.zeros(5, 100)
        
        real, imag = embedding(x)
        
        assert (real >= 0).all()
        assert (imag >= 0).all()


class TestNeuralODE:
    """Tests for Neural ODE module."""
    
    def test_ode_integration(self):
        """Test ODE integration produces valid output."""
        ode = NeuralODE(hidden_dim=256, integration_time=(0.0, 5.0))
        h = torch.randn(10, 256)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        
        output = ode(h, edge_index)
        
        assert output.shape == h.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_ode_deterministic(self):
        """Test ODE produces deterministic results."""
        torch.manual_seed(42)
        ode = NeuralODE(hidden_dim=128)
        h = torch.randn(5, 128)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        
        output1 = ode(h, edge_index)
        output2 = ode(h, edge_index)
        
        assert torch.allclose(output1, output2, atol=1e-3)
    
    def test_ode_gradient_flow(self):
        """Test gradients flow through ODE integration."""
        ode = NeuralODE(hidden_dim=64)
        h = torch.randn(3, 64, requires_grad=True)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        
        output = ode(h, edge_index)
        loss = output.sum()
        loss.backward()
        
        assert h.grad is not None
        assert not torch.isnan(h.grad).any()


class TestFocalLoss:
    """Tests for Focal Loss implementation."""
    
    def test_focal_loss_computation(self):
        """Test focal loss computes valid loss value."""
        criterion = FocalLoss(gamma=2.0)
        logits = torch.randn(32, 2)
        labels = torch.randint(0, 2, (32,))
        
        loss = criterion(logits, labels)
        
        assert loss.item() > 0
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
    
    def test_focal_loss_with_alpha(self):
        """Test focal loss with class weights."""
        alpha = torch.tensor([0.25, 0.75])
        criterion = FocalLoss(alpha=alpha, gamma=2.0)
        logits = torch.randn(16, 2)
        labels = torch.randint(0, 2, (16,))
        
        loss = criterion(logits, labels)
        
        assert loss.item() > 0
        assert not torch.isnan(loss)
    
    def test_focal_loss_gradient(self):
        """Test gradients flow through focal loss."""
        criterion = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 2, requires_grad=True)
        labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        
        loss = criterion(logits, labels)
        loss.backward()
        
        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()


class TestFedVulnModel:
    """Integration tests for complete FedVuln model."""
    
    def test_model_forward(self):
        """Test end-to-end forward pass."""
        model = FedVulnModel(in_channels=1247, hidden_channels=256, num_classes=2)
        
        x = torch.randn(20, 1247)
        edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
        batch = torch.zeros(20, dtype=torch.long)
        
        logits = model(x, edge_index, batch)
        
        assert logits.shape == (1, 2)
        assert not torch.isnan(logits).any()
    
    def test_model_backward(self):
        """Test backward pass and gradient flow."""
        model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        x = torch.randn(10, 1247)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        batch = torch.zeros(10, dtype=torch.long)
        
        logits = model(x, edge_index, batch)
        loss = logits.sum()
        loss.backward()
        
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
    
    def test_model_parameter_count(self):
        """Test model has reasonable parameter count."""
        model = FedVulnModel(in_channels=1247, hidden_channels=256, num_classes=2, num_layers=3)
        
        total_params = sum(p.numel() for p in model.parameters())
        
        assert total_params > 0
        assert total_params < 10_000_000


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
