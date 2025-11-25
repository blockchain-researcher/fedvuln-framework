import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Tuple


def odeint_dopri5(func: Callable, y0: torch.Tensor, t: torch.Tensor, 
                  rtol: float = 1e-5, atol: float = 1e-5, max_steps: int = 1000) -> torch.Tensor:
    """
    Dormand-Prince adaptive 5th-order Runge-Kutta solver (DOPRI5).
    
    Implements adaptive step-size control with embedded 4th-order error estimation
    as specified in the paper for optimal balance between accuracy and efficiency.
    
    Args:
        func: ODE derivative function f(t, y) 
        y0: Initial state [num_nodes, hidden_dim]
        t: Time points [t_start, t_end]
        rtol: Relative tolerance for error control (default: 1e-5)
        atol: Absolute tolerance for error control (default: 1e-5)
        max_steps: Maximum integration steps to prevent infinite loops
        
    Returns:
        Solution tensor [2, num_nodes, hidden_dim] at [t_start, t_end]
    """
    if not torch.isfinite(y0).all():
        raise ValueError("Initial state y0 contains NaN or Inf values")
    
    device = y0.device
    dtype = y0.dtype
    
    t_start, t_end = t[0].item(), t[1].item()
    
    if t_start >= t_end:
        raise ValueError(f"t_start ({t_start}) must be less than t_end ({t_end})")
    
    # Butcher tableau coefficients for DOPRI5
    c = torch.tensor([0.0, 1/5, 3/10, 4/5, 8/9, 1.0, 1.0], device=device, dtype=dtype)
    
    a = [
        [],
        [1/5],
        [3/40, 9/40],
        [44/45, -56/15, 32/9],
        [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
    ]
    
    # 5th-order solution coefficients
    b5 = torch.tensor([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0], 
                      device=device, dtype=dtype)
    
    # 4th-order embedded solution for error estimation
    b4 = torch.tensor([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 
                       187/2100, 1/40], device=device, dtype=dtype)
    
    # Error coefficient
    e = b5 - b4
    
    # Initial step size
    h = min(0.1, (t_end - t_start) / 10)
    
    current_t = t_start
    y = y0.clone()
    
    solutions = [y0]
    
    # Safety factors for step size adaptation
    safety = 0.9
    min_scale = 0.2
    max_scale = 10.0
    
    num_steps = 0
    
    while current_t < t_end and num_steps < max_steps:
        # Ensure we don't step past t_end
        h = min(h, t_end - current_t)
        
        # Compute k stages
        k = []
        try:
            k0 = func(current_t, y)
            if not torch.isfinite(k0).all():
                raise ValueError("ODE function returned NaN or Inf")
            k.append(k0)
            
            for i in range(1, 7):
                y_temp = y.clone()
                for j, a_ij in enumerate(a[i]):
                    y_temp = y_temp + h * a_ij * k[j]
                
                ki = func(current_t + c[i] * h, y_temp)
                if not torch.isfinite(ki).all():
                    raise ValueError("ODE function returned NaN or Inf at stage")
                k.append(ki)
        except Exception as e:
            print(f"Warning: ODE integration error at t={current_t:.4f}, h={h:.6f}: {e}")
            break
        
        # 5th-order solution
        y_new = y.clone()
        for i, b_i in enumerate(b5):
            if b_i != 0:
                y_new = y_new + h * b_i * k[i]
        
        # 4th-order solution for error estimation
        y_err = torch.zeros_like(y)
        for i, e_i in enumerate(e):
            if e_i != 0:
                y_err = y_err + h * e_i * k[i]
        
        # Error estimation
        error_norm = torch.sqrt(torch.mean(y_err ** 2))
        scale = atol + rtol * torch.maximum(torch.abs(y), torch.abs(y_new))
        error_ratio = error_norm / (torch.sqrt(torch.mean(scale ** 2)) + 1e-10)
        
        # Accept or reject step
        if error_ratio <= 1.0 or h <= 1e-10:
            # Accept step
            current_t += h
            y = y_new
            
            if current_t >= t_end:
                solutions.append(y)
                break
        
        # Adapt step size
        if error_ratio > 0:
            h_new = h * safety * (1.0 / error_ratio) ** 0.2
            h = torch.clamp(torch.tensor(h_new, device=device), 
                          min_scale * h, max_scale * h).item()
        else:
            h = h * max_scale
            
        # Ensure minimum step size
        h = max(h, 1e-10)
        
        num_steps += 1
    
    if num_steps >= max_steps:
        print(f"Warning: ODE integration reached max_steps={max_steps}, terminating early")
    
    # Stack initial and final solutions
    if len(solutions) < 2:
        solutions.append(y)
    
    return torch.stack(solutions)

class ODEFunc(nn.Module):
    """
    ODE derivative function f_phi implementing Equations 5-6 from paper.
    
    Models the continuous dynamics of vulnerability indicators through smart contract
    execution flow. The gated aggregation mechanism captures how value and control
    flow between basic blocks during attacks.
    
    Architecture:
        - Gated neighborhood aggregation (Eq 6)
        - Two-layer MLP with GELU activations
        - Layer normalization for training stability
    """
    def __init__(self, hidden_dim: int, edge_index: torch.Tensor):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_index = edge_index
        
        self.W_g = nn.Linear(2 * hidden_dim, hidden_dim)
        self.W_h = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, t: float, h: torch.Tensor) -> torch.Tensor:
        """
        Compute dh/dt for ODE integration.
        
        Args:
            t: Current time (used for time-dependent dynamics if needed)
            h: Node features [num_nodes, hidden_dim]
            
        Returns:
            Time derivative dh/dt [num_nodes, hidden_dim]
        """
        row, col = self.edge_index
        
        aggr = torch.zeros_like(h)
        aggr.index_add_(0, row, h[col])
        
        concat = torch.cat([h, aggr], dim=1)
        
        gate = torch.sigmoid(self.W_g(concat))
        trans = F.gelu(self.W_h(h))
        
        out = gate * trans
        out = self.layer_norm(out)
        
        return out

class NeuralODE(nn.Module):
    """
    Neural ODE module for temporal vulnerability modeling.
    
    Implements continuous-time dynamics via Neural ODEs (Eq 7 in paper) to capture
    temporal vulnerability patterns in smart contract execution flow. Particularly
    effective for reentrancy and MEV attacks (+8.3 pp improvement).
    
    Uses Dormand-Prince adaptive solver as specified in paper for optimal balance
    between accuracy and computational efficiency.
    """
    def __init__(self, hidden_dim: int, integration_time: Tuple[float, float] = (0.0, 5.0),
                 rtol: float = 1e-5, atol: float = 1e-5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.integration_time = torch.tensor(integration_time)
        self.rtol = rtol
        self.atol = atol
        
    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Integrate node representations through continuous time.
        
        Args:
            h: Node features [num_nodes, hidden_dim]
            edge_index: Graph connectivity [2, num_edges]
            
        Returns:
            Evolved node features at time T [num_nodes, hidden_dim]
        """
        func = ODEFunc(self.hidden_dim, edge_index).to(h.device)
        integration_time = self.integration_time.to(h.device)
        
        out = odeint_dopri5(func, h, integration_time, 
                           rtol=self.rtol, atol=self.atol)
        
        return out[-1]
