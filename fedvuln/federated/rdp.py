"""
Rényi Differential Privacy (RDP) accounting for federated learning.

Implements privacy budget tracking with composition across training rounds.
"""

import numpy as np
from typing import Tuple, List
from scipy.special import comb
from scipy.optimize import minimize_scalar


def compute_rdp(sigma: float, q: float, alpha: float) -> float:
    """
    Compute Rényi Differential Privacy (RDP) for a single round.
    
    For Gaussian mechanism with noise multiplier σ and sampling rate q.
    
    Args:
        sigma: Noise multiplier (σ in DP-SGD)
        q: Sampling rate (batch_size / dataset_size)
        alpha: Rényi parameter (order)
        
    Returns:
        RDP value ε_α
    """
    if alpha == 1.0:
        return 0.0
    
    epsilon = (alpha * q**2) / (2 * sigma**2)
    
    return epsilon


def compose_rdp(epsilons: List[float]) -> float:
    """
    Compose RDP over multiple rounds (additive composition).
    
    Args:
        epsilons: List of RDP values from each round
        
    Returns:
        Total RDP
    """
    return sum(epsilons)


def rdp_to_dp(epsilon_rdp: float, alpha: float, delta: float) -> float:
    """
    Convert RDP to (ε, δ)-DP.
    
    Uses the conversion: ε = ε_α + log(1/δ) / (α - 1)
    
    Args:
        epsilon_rdp: RDP value at order α
        alpha: Rényi parameter
        delta: Target delta
        
    Returns:
        Epsilon for (ε, δ)-DP
    """
    if alpha <= 1.0:
        return float('inf')
    
    epsilon = epsilon_rdp + np.log(1.0 / delta) / (alpha - 1)
    
    return epsilon


def find_optimal_alpha(sigma: float, q: float, steps: int, delta: float,
                      alpha_range: Tuple[float, float] = (2.0, 100.0)) -> Tuple[float, float]:
    """
    Find optimal α that minimizes ε for given privacy parameters.
    
    Args:
        sigma: Noise multiplier
        q: Sampling rate
        steps: Number of composition steps (rounds)
        delta: Target delta
        alpha_range: Range of α values to search
        
    Returns:
        (optimal_alpha, minimal_epsilon)
    """
    def objective(alpha):
        rdp_per_round = compute_rdp(sigma, q, alpha)
        total_rdp = compose_rdp([rdp_per_round] * steps)
        epsilon = rdp_to_dp(total_rdp, alpha, delta)
        return epsilon
    
    result = minimize_scalar(objective, bounds=alpha_range, method='bounded')
    
    optimal_alpha = result.x
    minimal_epsilon = result.fun
    
    return optimal_alpha, minimal_epsilon


class RDPAccountant:
    """
    Privacy accountant using Rényi Differential Privacy.
    
    Tracks privacy budget across federated learning rounds.
    """
    
    def __init__(self, delta: float = 1e-5, alpha_candidates: List[float] = None):
        """
        Args:
            delta: Target delta for (ε, δ)-DP
            alpha_candidates: List of α values to track (default: [2, 4, 8, 16, 32, 64])
        """
        self.delta = delta
        self.alpha_candidates = alpha_candidates or [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        
        self.rdp_budget = {alpha: 0.0 for alpha in self.alpha_candidates}
        self.steps = 0
        
    def accumulate(self, sigma: float, q: float, num_steps: int = 1):
        """
        Accumulate privacy cost for one or more steps.
        
        Args:
            sigma: Noise multiplier used
            q: Sampling rate
            num_steps: Number of steps (default: 1)
        """
        for alpha in self.alpha_candidates:
            rdp_per_step = compute_rdp(sigma, q, alpha)
            self.rdp_budget[alpha] += rdp_per_step * num_steps
        
        self.steps += num_steps
    
    def get_epsilon(self) -> Tuple[float, float]:
        """
        Get current privacy budget as (ε, δ)-DP.
        
        Returns:
            (epsilon, optimal_alpha)
        """
        epsilons = []
        for alpha in self.alpha_candidates:
            epsilon = rdp_to_dp(self.rdp_budget[alpha], alpha, self.delta)
            epsilons.append((epsilon, alpha))
        
        min_epsilon, optimal_alpha = min(epsilons, key=lambda x: x[0])
        
        return min_epsilon, optimal_alpha
    
    def get_privacy_spent(self) -> dict:
        """
        Get detailed privacy spending report.
        
        Returns:
            Dict with epsilon, delta, optimal_alpha, steps, and per-alpha RDP
        """
        epsilon, optimal_alpha = self.get_epsilon()
        
        return {
            'epsilon': epsilon,
            'delta': self.delta,
            'optimal_alpha': optimal_alpha,
            'steps': self.steps,
            'rdp_budget': dict(self.rdp_budget)
        }
    
    def reset(self):
        """Reset privacy accounting."""
        self.rdp_budget = {alpha: 0.0 for alpha in self.alpha_candidates}
        self.steps = 0


def compute_noise_multiplier(target_epsilon: float, delta: float, 
                            q: float, steps: int,
                            alpha: float = None) -> float:
    """
    Compute required noise multiplier to achieve target (ε, δ)-DP.
    
    Args:
        target_epsilon: Target epsilon
        delta: Target delta
        q: Sampling rate
        steps: Number of composition steps
        alpha: Rényi parameter (if None, searches for optimal)
        
    Returns:
        Required noise multiplier σ
    """
    if alpha is None:
        alpha = 32.0
    
    def objective(sigma):
        rdp_per_round = compute_rdp(sigma, q, alpha)
        total_rdp = compose_rdp([rdp_per_round] * steps)
        epsilon = rdp_to_dp(total_rdp, alpha, delta)
        return abs(epsilon - target_epsilon)
    
    result = minimize_scalar(objective, bounds=(0.1, 10.0), method='bounded')
    
    return result.x


def privacy_amplification_by_sampling(epsilon: float, q: float) -> float:
    """
    Apply privacy amplification by subsampling.
    
    Args:
        epsilon: Base epsilon without amplification
        q: Sampling rate
        
    Returns:
        Amplified epsilon
    """
    if q >= 1.0:
        return epsilon
    
    amplified_epsilon = np.log(1 + q * (np.exp(epsilon) - 1))
    
    return amplified_epsilon
