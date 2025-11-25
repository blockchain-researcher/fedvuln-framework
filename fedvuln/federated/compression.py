"""
Gradient compression for communication-efficient federated learning.

Implements Top-K sparsification and 8-bit quantization as described in paper,
achieving 67% communication reduction while maintaining accuracy.
"""

import torch
import numpy as np
from typing import Dict, Tuple


class GradientCompressor:
    """
    Gradient compression using Top-K sparsification and quantization.
    
    Paper claims: 67% communication reduction via 8-bit quantization + Top-1% sparsification.
    """
    
    def __init__(self, compression_ratio: float = 0.01, quantization_bits: int = 8):
        """
        Args:
            compression_ratio: Fraction of parameters to keep (0.01 = Top-1%)
            quantization_bits: Bits for quantization (8 = 1 byte per parameter)
        """
        self.compression_ratio = compression_ratio
        self.quantization_bits = quantization_bits
        self.num_levels = 2 ** quantization_bits
        
    def compress(self, state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict, Dict]:
        """
        Compress model parameters using Top-K sparsification and quantization.
        
        Args:
            state_dict: Model parameters {name: tensor}
            
        Returns:
            compressed_data: Compressed parameters with metadata
            metadata: Information for decompression (shapes, scales, indices)
        """
        compressed_data = {}
        metadata = {}
        
        for name, param in state_dict.items():
            original_shape = param.shape
            flat_param = param.flatten()
            
            k = max(1, int(flat_param.numel() * self.compression_ratio))
            
            abs_values = torch.abs(flat_param)
            topk_values, topk_indices = torch.topk(abs_values, k)
            
            selected_values = flat_param[topk_indices]
            
            min_val = selected_values.min().item()
            max_val = selected_values.max().item()
            
            if abs(max_val - min_val) < 1e-8:
                scale = 1.0
                zero_point = min_val
            else:
                scale = (max_val - min_val) / (self.num_levels - 1)
                zero_point = min_val
            
            quantized = torch.clamp(
                torch.round((selected_values - zero_point) / scale),
                0, self.num_levels - 1
            ).to(torch.uint8)
            
            compressed_data[name] = quantized
            metadata[name] = {
                'shape': original_shape,
                'indices': topk_indices,
                'scale': scale,
                'zero_point': zero_point,
                'k': k
            }
        
        return compressed_data, metadata
    
    def decompress(self, compressed_data: Dict, metadata: Dict) -> Dict[str, torch.Tensor]:
        """
        Decompress parameters back to full precision.
        
        Args:
            compressed_data: Compressed parameters
            metadata: Decompression metadata
            
        Returns:
            state_dict: Reconstructed parameters
        """
        state_dict = {}
        
        for name, quantized in compressed_data.items():
            meta = metadata[name]
            
            dequantized = quantized.float() * meta['scale'] + meta['zero_point']
            
            full_param = torch.zeros(torch.prod(torch.tensor(meta['shape'])).item())
            full_param[meta['indices']] = dequantized
            
            state_dict[name] = full_param.reshape(meta['shape'])
        
        return state_dict
    
    def compute_compression_ratio(self, original_size: int, compressed_size: int) -> float:
        """
        Compute actual compression ratio achieved.
        
        Args:
            original_size: Original model size in bytes
            compressed_size: Compressed size in bytes
            
        Returns:
            Compression ratio (e.g., 0.67 = 67% reduction)
        """
        return 1.0 - (compressed_size / original_size)
    
    def estimate_compressed_size(self, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        """
        Estimate compressed vs original size in bytes.
        
        Args:
            state_dict: Model parameters
            
        Returns:
            (original_bytes, compressed_bytes)
        """
        original_bytes = 0
        compressed_bytes = 0
        
        for name, param in state_dict.items():
            original_bytes += param.numel() * 4
            
            k = max(1, int(param.numel() * self.compression_ratio))
            compressed_bytes += k * (self.quantization_bits // 8)
            compressed_bytes += k * 8
        
        return original_bytes, compressed_bytes


def topk_sparsification(tensor: torch.Tensor, ratio: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Top-K sparsification to a tensor.
    
    Args:
        tensor: Input tensor
        ratio: Fraction of elements to keep
        
    Returns:
        (sparse_tensor, indices)
    """
    flat = tensor.flatten()
    k = max(1, int(flat.numel() * ratio))
    
    topk_values, topk_indices = torch.topk(torch.abs(flat), k)
    
    sparse = torch.zeros_like(flat)
    sparse[topk_indices] = flat[topk_indices]
    
    return sparse.reshape(tensor.shape), topk_indices


def quantize_tensor(tensor: torch.Tensor, num_bits: int = 8) -> Tuple[torch.Tensor, float, float]:
    """
    Quantize tensor to specified bit precision.
    
    Args:
        tensor: Input tensor
        num_bits: Quantization bits (default: 8)
        
    Returns:
        (quantized_tensor, scale, zero_point)
    """
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    
    num_levels = 2 ** num_bits
    
    if abs(max_val - min_val) < 1e-8:
        scale = 1.0
        zero_point = min_val
        quantized = torch.zeros_like(tensor, dtype=torch.uint8)
    else:
        scale = (max_val - min_val) / (num_levels - 1)
        zero_point = min_val
        
        quantized = torch.clamp(
            torch.round((tensor - zero_point) / scale),
            0, num_levels - 1
        )
        
        if num_bits == 8:
            quantized = quantized.to(torch.uint8)
        else:
            quantized = quantized.to(torch.int16)
    
    return quantized, scale, zero_point


def dequantize_tensor(quantized: torch.Tensor, scale: float, zero_point: float) -> torch.Tensor:
    """
    Dequantize tensor back to float32.
    
    Args:
        quantized: Quantized tensor
        scale: Quantization scale
        zero_point: Quantization zero point
        
    Returns:
        Dequantized tensor in float32
    """
    return quantized.float() * scale + zero_point
