"""
Unit tests for Neural ODE DOPRI5 solver correctness.

Verifies implementation against known analytical solutions.
"""

import pytest
import torch
import numpy as np

from fedvuln.models.neural_ode import odeint_dopri5, ODEFunc, NeuralODE


class TestDOPRI5Correctness:
    """Test DOPRI5 solver against analytical solutions."""
    
    def test_linear_ode(self):
        """
        Test against linear ODE: dy/dt = -y with y(0) = 1
        Analytical solution: y(t) = exp(-t)
        """
        class LinearODE(torch.nn.Module):
            def forward(self, t, y):
                return -y
        
        func = LinearODE()
        y0 = torch.ones(5, 10)
        t = torch.tensor([0.0, 1.0])
        
        solution = odeint_dopri5(func, y0, t, rtol=1e-5, atol=1e-5)
        
        y_final = solution[-1]
        y_expected = torch.exp(torch.tensor(-1.0)) * torch.ones_like(y0)
        
        error = torch.abs(y_final - y_expected).max().item()
        
        assert error < 1e-3, f"Solution error {error:.2e} exceeds tolerance"
        assert torch.isfinite(solution).all(), "Solution contains non-finite values"
    
    def test_exponential_growth(self):
        """
        Test against exponential growth: dy/dt = y with y(0) = 1
        Analytical solution: y(t) = exp(t)
        """
        class ExponentialODE(torch.nn.Module):
            def forward(self, t, y):
                return y
        
        func = ExponentialODE()
        y0 = torch.ones(3, 8)
        t = torch.tensor([0.0, 0.5])
        
        solution = odeint_dopri5(func, y0, t, rtol=1e-5, atol=1e-5)
        
        y_final = solution[-1]
        y_expected = torch.exp(torch.tensor(0.5)) * torch.ones_like(y0)
        
        rel_error = (torch.abs(y_final - y_expected) / (torch.abs(y_expected) + 1e-8)).max().item()
        
        assert rel_error < 1e-3, f"Relative error {rel_error:.2e} exceeds tolerance"
    
    def test_conservation_of_norm(self):
        """
        Test that solver preserves properties when it should.
        For dy/dt = 0, norm should be constant.
        """
        class ConstantODE(torch.nn.Module):
            def forward(self, t, y):
                return torch.zeros_like(y)
        
        func = ConstantODE()
        y0 = torch.randn(10, 20)
        initial_norm = torch.norm(y0).item()
        
        t = torch.tensor([0.0, 5.0])
        
        solution = odeint_dopri5(func, y0, t, rtol=1e-5, atol=1e-5)
        
        final_norm = torch.norm(solution[-1]).item()
        
        norm_error = abs(final_norm - initial_norm) / (initial_norm + 1e-8)
        
        assert norm_error < 1e-4, f"Norm changed by {norm_error:.2e}"
    
    def test_adaptive_step_size(self):
        """
        Verify that adaptive step size works correctly.
        Solver should take more steps for stiff problems.
        """
        class StiffODE(torch.nn.Module):
            def forward(self, t, y):
                return -100.0 * y
        
        func = StiffODE()
        y0 = torch.ones(5, 10)
        t = torch.tensor([0.0, 1.0])
        
        solution = odeint_dopri5(func, y0, t, rtol=1e-6, atol=1e-6)
        
        assert solution.shape == torch.Size([2, 5, 10])
        assert torch.isfinite(solution).all()
        
        y_expected = torch.exp(torch.tensor(-100.0))
        
        assert solution[-1].abs().max() < y_expected * 10


class TestNeuralODEIntegration:
    """Test Neural ODE module in graph context."""
    
    def test_graph_neural_ode_forward(self):
        """Test Neural ODE forward pass with graph structure."""
        ode = NeuralODE(hidden_dim=64, integration_time=(0.0, 2.0))
        
        h = torch.randn(20, 64)
        edge_index = torch.randint(0, 20, (2, 50))
        
        output = ode(h, edge_index)
        
        assert output.shape == h.shape
        assert torch.isfinite(output).all()
    
    def test_ode_gradient_flow(self):
        """Test that gradients flow correctly through ODE solver."""
        ode = NeuralODE(hidden_dim=32, integration_time=(0.0, 1.0))
        
        h = torch.randn(10, 32, requires_grad=True)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        
        output = ode(h, edge_index)
        loss = output.sum()
        loss.backward()
        
        assert h.grad is not None
        assert torch.isfinite(h.grad).all()
        
        grad_norm = torch.norm(h.grad).item()
        assert grad_norm > 0, "Gradients are zero"
        assert grad_norm < 1e3, f"Gradient exploded: {grad_norm:.2e}"
    
    def test_ode_stability(self):
        """Test numerical stability over long integration."""
        ode = NeuralODE(hidden_dim=16, integration_time=(0.0, 10.0))
        
        h = torch.randn(5, 16) * 0.1
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
        
        output = ode(h, edge_index)
        
        assert torch.isfinite(output).all()
        
        output_norm = torch.norm(output).item()
        input_norm = torch.norm(h).item()
        
        assert output_norm < input_norm * 100, "Output exploded"


class TestODEFuncImplementation:
    """Test ODE derivative function implementation."""
    
    def test_ode_func_forward(self):
        """Test ODE function computes valid derivatives."""
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        func = ODEFunc(hidden_dim=32, edge_index=edge_index)
        
        h = torch.randn(3, 32)
        t = 0.5
        
        dh = func(t, h)
        
        assert dh.shape == h.shape
        assert torch.isfinite(dh).all()
    
    def test_ode_func_gradients(self):
        """Test gradients flow through ODE function."""
        edge_index = torch.tensor([[0, 1], [1, 0]])
        func = ODEFunc(hidden_dim=16, edge_index=edge_index)
        
        h = torch.randn(2, 16, requires_grad=True)
        t = 1.0
        
        dh = func(t, h)
        loss = dh.sum()
        loss.backward()
        
        assert h.grad is not None
        assert torch.isfinite(h.grad).all()


class TestDOPRI5EdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_graph(self):
        """Test handling of single-node graph."""
        ode = NeuralODE(hidden_dim=32)
        
        h = torch.randn(1, 32)
        edge_index = torch.tensor([[0], [0]])
        
        output = ode(h, edge_index)
        
        assert output.shape == h.shape
        assert torch.isfinite(output).all()
    
    def test_initial_nan_detection(self):
        """Test that NaN in initial state is detected."""
        class SimpleODE(torch.nn.Module):
            def forward(self, t, y):
                return -y
        
        func = SimpleODE()
        y0 = torch.tensor([[float('nan')]])
        t = torch.tensor([0.0, 1.0])
        
        with pytest.raises(ValueError, match="contains NaN or Inf"):
            odeint_dopri5(func, y0, t)
    
    def test_invalid_time_interval(self):
        """Test that invalid time interval is rejected."""
        class SimpleODE(torch.nn.Module):
            def forward(self, t, y):
                return -y
        
        func = SimpleODE()
        y0 = torch.ones(5, 10)
        t = torch.tensor([1.0, 0.0])
        
        with pytest.raises(ValueError, match="must be less than"):
            odeint_dopri5(func, y0, t)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])



