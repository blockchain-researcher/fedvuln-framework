import torch
import torch.nn as nn
import numpy as np


class AdaptiveDP:
    """
    Adaptive Differential Privacy mechanism with RDP accounting.
    
    Implements Algorithm 1 from paper with dynamic noise calibration and
    formal privacy budget tracking using Rényi Differential Privacy.
    """
    def __init__(self, sigma0: float = 0.8, clip_norm: float = 1.0, 
                 gamma: float = 0.1, beta: float = 0.9,
                 delta: float = 1e-5, enable_rdp: bool = True):
        self.sigma0 = sigma0
        self.clip_norm = clip_norm
        self.gamma = gamma
        self.beta = beta
        self.delta = delta
        self.enable_rdp = enable_rdp
        
        self.G_ema = 0.0
        self.total_steps = 0
        
        if enable_rdp:
            from .rdp import RDPAccountant
            self.rdp_accountant = RDPAccountant(delta=delta)
        
    def step(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
             batch_size: int = None, dataset_size: int = None):
        """
        Perform one step of Adaptive DP-SGD with RDP accounting.
        
        Should be called after backward() instead of optimizer.step().
        Applies gradient clipping and calibrated noise injection.
        
        Note: Uses batch-level gradient clipping. For strict per-sample DP,
        consider using libraries like Opacus for per-sample gradient computation.
        
        Args:
            model: Model being trained
            optimizer: Optimizer
            batch_size: Batch size for privacy amplification
            dataset_size: Dataset size for sampling rate computation
        """
        grads = []
        for param in model.parameters():
            if param.grad is not None:
                grads.append(param.grad.view(-1))
        
        if not grads:
            return
        
        grad_vec = torch.cat(grads)
        grad_norm = torch.norm(grad_vec, p=2).item()
        
        self.G_ema = self.beta * self.G_ema + (1 - self.beta) * grad_norm
        
        sigma_t = self.sigma0 * np.exp(-self.gamma * grad_norm / (self.G_ema + 1e-8))
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.clip_norm)
        
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * sigma_t * self.clip_norm
                param.grad.add_(noise)
        
        optimizer.step()
        
        self.total_steps += 1
        
        if self.enable_rdp and batch_size and dataset_size:
            q = batch_size / dataset_size
            self.rdp_accountant.accumulate(sigma=sigma_t, q=q, num_steps=1)
    
    def get_privacy_spent(self) -> dict:
        """
        Get current privacy budget.
        
        Returns:
            Dict with epsilon, delta, and other privacy metrics
        """
        if not self.enable_rdp:
            return {
                'epsilon': None,
                'delta': self.delta,
                'sigma_current': self.sigma0 * (1 + self.gamma * self.G_ema),
                'steps': self.total_steps
            }
        
        epsilon, optimal_alpha = self.rdp_accountant.get_epsilon()
        
        return {
            'epsilon': epsilon,
            'delta': self.delta,
            'optimal_alpha': optimal_alpha,
            'sigma_current': self.sigma0 * (1 + self.gamma * self.G_ema),
            'steps': self.total_steps,
            'G_ema': self.G_ema
        }
    
    def reset(self):
        """Reset privacy accounting."""
        self.G_ema = 0.0
        self.total_steps = 0
        if self.enable_rdp:
            self.rdp_accountant.reset()
