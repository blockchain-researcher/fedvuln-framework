"""
Logging system for FedVuln with support for DEBUG mode.

Usage:
    LOGLEVEL=DEBUG python main.py
"""

import logging
import sys
import os
from typing import Optional


def setup_logger(name: str = 'fedvuln', level: Optional[str] = None) -> logging.Logger:
    """
    Setup logger with specified level.
    
    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
               If None, reads from LOGLEVEL environment variable (default: INFO)
    
    Returns:
        Configured logger instance
    """
    if level is None:
        level = os.environ.get('LOGLEVEL', 'INFO').upper()
    
    numeric_level = getattr(logging, level, logging.INFO)
    
    logger = logging.getLogger(name)
    logger.setLevel(numeric_level)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    
    return logger


def get_logger(name: str = 'fedvuln') -> logging.Logger:
    """
    Get or create logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger


class TensorLogger:
    """Helper for logging tensor statistics during debugging."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def log_tensor(self, name: str, tensor, level: int = logging.DEBUG):
        """
        Log tensor statistics.
        
        Args:
            name: Tensor identifier
            tensor: Tensor to log
            level: Logging level
        """
        if not self.logger.isEnabledFor(level):
            return
        
        import torch
        
        if isinstance(tensor, torch.Tensor):
            stats = {
                'shape': tuple(tensor.shape),
                'dtype': str(tensor.dtype),
                'device': str(tensor.device),
                'min': tensor.min().item() if tensor.numel() > 0 else None,
                'max': tensor.max().item() if tensor.numel() > 0 else None,
                'mean': tensor.float().mean().item() if tensor.numel() > 0 else None,
                'std': tensor.float().std().item() if tensor.numel() > 1 else None,
                'has_nan': torch.isnan(tensor).any().item(),
                'has_inf': torch.isinf(tensor).any().item()
            }
            self.logger.log(level, f"Tensor '{name}': {stats}")
        else:
            self.logger.log(level, f"Tensor '{name}': not a torch.Tensor (type: {type(tensor)})")
    
    def log_gradient(self, name: str, param, level: int = logging.DEBUG):
        """
        Log gradient statistics for a parameter.
        
        Args:
            name: Parameter name
            param: Parameter with gradients
            level: Logging level
        """
        if not self.logger.isEnabledFor(level):
            return
        
        if hasattr(param, 'grad') and param.grad is not None:
            self.log_tensor(f"{name}.grad", param.grad, level)
        else:
            self.logger.log(level, f"Parameter '{name}' has no gradient")



