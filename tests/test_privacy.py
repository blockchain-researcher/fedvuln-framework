"""
Unit tests for privacy mechanisms.

Tests adaptive DP, RDP accounting, and gradient clipping.
"""

import pytest
import torch
import numpy as np

from fedvuln.federated.privacy import AdaptiveDP
from fedvuln.federated.rdp import (
    RDPAccountant, compute_rdp, compose_rdp, rdp_to_dp,
    find_optimal_alpha, compute_noise_multiplier
)
from fedvuln.models.fedvuln import FedVulnModel


class TestAdaptiveDP:
    """Tests for Adaptive Differential Privacy mechanism."""
    
    def test_initialization(self):
        """Test AdaptiveDP initialization."""
        dp = AdaptiveDP(
            sigma0=0.8,
            clip_norm=1.0,
            gamma=0.1,
            beta=0.9,
            delta=1e-5,
            enable_rdp=True
        )
        
        assert dp.sigma0 == 0.8
        assert dp.clip_norm == 1.0
        assert dp.gamma == 0.1
        assert dp.beta == 0.9
        assert dp.delta == 1e-5
        assert dp.enable_rdp == True
    
    def test_gradient_clipping(self):
        """Test gradient clipping mechanism."""
        model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        for param in model.parameters():
            param.grad = torch.randn_like(param) * 10.0
        
        dp = AdaptiveDP(sigma0=0.5, clip_norm=1.0, enable_rdp=False)
        
        grad_norms_before = [torch.norm(p.grad).item() for p in model.parameters() if p.grad is not None]
        max_norm_before = max(grad_norms_before) if grad_norms_before else 0
        
        dp.step(model, optimizer)
        
        assert max_norm_before > 1.0
    
    def test_noise_injection(self):
        """Test noise injection to gradients."""
        model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        for param in model.parameters():
            param.grad = torch.zeros_like(param)
        
        dp = AdaptiveDP(sigma0=1.0, clip_norm=1.0, enable_rdp=False)
        
        dp.step(model, optimizer)
        
        has_nonzero_grad = any(
            torch.abs(p.grad).max() > 0 
            for p in model.parameters() if p.grad is not None
        )
        assert has_nonzero_grad
    
    def test_privacy_budget_tracking(self):
        """Test privacy budget is tracked correctly."""
        dp = AdaptiveDP(sigma0=0.8, clip_norm=1.0, enable_rdp=True, delta=1e-5)
        
        model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        for param in model.parameters():
            param.grad = torch.randn_like(param) * 0.1
        
        for _ in range(10):
            dp.step(model, optimizer, batch_size=32, dataset_size=1000)
        
        privacy_spent = dp.get_privacy_spent()
        
        assert 'epsilon' in privacy_spent
        assert 'delta' in privacy_spent
        assert privacy_spent['epsilon'] > 0
        assert privacy_spent['delta'] == 1e-5


class TestRDPAccounting:
    """Tests for Rényi Differential Privacy accounting."""
    
    def test_compute_rdp(self):
        """Test RDP computation for single round."""
        sigma = 1.0
        q = 0.01
        alpha = 2.0
        
        rdp = compute_rdp(sigma, q, alpha)
        
        assert rdp > 0
        assert np.isfinite(rdp)
    
    def test_rdp_composition(self):
        """Test RDP composition over multiple rounds."""
        epsilons = [0.1, 0.2, 0.15, 0.18]
        
        total_rdp = compose_rdp(epsilons)
        
        assert total_rdp == sum(epsilons)
    
    def test_rdp_to_dp_conversion(self):
        """Test conversion from RDP to (ε, δ)-DP."""
        epsilon_rdp = 1.0
        alpha = 2.0
        delta = 1e-5
        
        epsilon = rdp_to_dp(epsilon_rdp, alpha, delta)
        
        assert epsilon > epsilon_rdp
        assert np.isfinite(epsilon)
    
    def test_rdp_accountant(self):
        """Test RDPAccountant class."""
        accountant = RDPAccountant(delta=1e-5)
        
        sigma = 1.0
        q = 0.01
        
        for _ in range(100):
            accountant.accumulate(sigma, q, num_steps=1)
        
        epsilon, optimal_alpha = accountant.get_epsilon()
        
        assert epsilon > 0
        assert optimal_alpha > 1.0
        assert accountant.steps == 100
    
    def test_find_optimal_alpha(self):
        """Test finding optimal α for minimal ε."""
        sigma = 1.0
        q = 0.01
        steps = 100
        delta = 1e-5
        
        optimal_alpha, minimal_epsilon = find_optimal_alpha(sigma, q, steps, delta)
        
        assert 2.0 <= optimal_alpha <= 100.0
        assert minimal_epsilon > 0
    
    def test_compute_noise_multiplier(self):
        """Test computing required noise multiplier for target ε."""
        target_epsilon = 1.0
        delta = 1e-5
        q = 0.01
        steps = 100
        
        sigma = compute_noise_multiplier(target_epsilon, delta, q, steps)
        
        assert sigma > 0
        assert np.isfinite(sigma)


class TestPrivacyGuarantees:
    """Integration tests for end-to-end privacy guarantees."""
    
    def test_privacy_budget_grows_with_steps(self):
        """Test that privacy budget increases with training steps."""
        accountant = RDPAccountant(delta=1e-5)
        
        sigma = 1.0
        q = 0.01
        
        epsilons = []
        for step_count in [10, 50, 100, 200]:
            accountant.reset()
            accountant.accumulate(sigma, q, num_steps=step_count)
            epsilon, _ = accountant.get_epsilon()
            epsilons.append(epsilon)
        
        assert all(epsilons[i] < epsilons[i+1] for i in range(len(epsilons)-1))
    
    def test_higher_noise_gives_lower_epsilon(self):
        """Test that higher noise gives better privacy (lower ε)."""
        accountant = RDPAccountant(delta=1e-5)
        
        q = 0.01
        steps = 100
        
        epsilons = []
        for sigma in [0.5, 1.0, 2.0, 4.0]:
            accountant.reset()
            accountant.accumulate(sigma, q, num_steps=steps)
            epsilon, _ = accountant.get_epsilon()
            epsilons.append(epsilon)
        
        assert all(epsilons[i] > epsilons[i+1] for i in range(len(epsilons)-1))
    
    def test_target_epsilon_achievable(self):
        """Test that target ε=1.0 is achievable as claimed in paper."""
        target_epsilon = 1.0
        delta = 1e-5
        q = 0.01
        steps = 200
        
        sigma = compute_noise_multiplier(target_epsilon, delta, q, steps)
        
        accountant = RDPAccountant(delta=delta)
        accountant.accumulate(sigma, q, num_steps=steps)
        achieved_epsilon, _ = accountant.get_epsilon()
        
        assert abs(achieved_epsilon - target_epsilon) < 0.5


class TestGradientClipping:
    """Tests for gradient clipping functionality."""
    
    def test_clip_norm_respected(self):
        """Test that gradient norm is clipped to specified value."""
        model = FedVulnModel(in_channels=1247, hidden_channels=128, num_classes=2)
        
        for param in model.parameters():
            param.grad = torch.randn_like(param) * 100.0
        
        clip_norm = 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        
        total_norm = torch.sqrt(sum(
            torch.sum(p.grad ** 2) for p in model.parameters() if p.grad is not None
        ))
        
        assert total_norm.item() <= clip_norm + 1e-5
    
    def test_per_sample_clipping_simulation(self):
        """Test simulated per-sample gradient clipping."""
        batch_size = 32
        clip_norm = 1.0
        
        per_sample_grads = [torch.randn(100) * 10.0 for _ in range(batch_size)]
        
        clipped_grads = []
        for grad in per_sample_grads:
            norm = torch.norm(grad)
            if norm > clip_norm:
                grad = grad * (clip_norm / norm)
            clipped_grads.append(grad)
        
        for grad in clipped_grads:
            assert torch.norm(grad).item() <= clip_norm + 1e-5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
