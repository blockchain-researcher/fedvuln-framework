"""
Reproducibility tracking for FedVuln experiments.

Generates results_meta.json with experiment configuration, metrics, and environment info.
"""

import json
import os
import sys
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import platform


def collect_environment_info() -> Dict[str, Any]:
    """
    Collect environment information for reproducibility.
    
    Returns:
        Dict with Python version, PyTorch version, CUDA info, etc.
    """
    env_info = {
        'python_version': sys.version,
        'pytorch_version': torch.__version__,
        'numpy_version': np.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        'num_gpus': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'platform': platform.platform(),
        'processor': platform.processor(),
        'hostname': platform.node()
    }
    
    if torch.cuda.is_available():
        env_info['gpu_devices'] = [
            {
                'id': i,
                'name': torch.cuda.get_device_name(i),
                'memory_total_gb': torch.cuda.get_device_properties(i).total_memory / 1e9
            }
            for i in range(torch.cuda.device_count())
        ]
    
    return env_info


def collect_config_info(config: Any) -> Dict[str, Any]:
    """
    Extract configuration parameters.
    
    Args:
        config: ExperimentConfig object
        
    Returns:
        Dict with all configuration parameters
    """
    if hasattr(config, 'to_dict'):
        return config.to_dict()
    elif hasattr(config, '__dict__'):
        return {k: v for k, v in config.__dict__.items() if not k.startswith('_')}
    else:
        return {}


def save_results_metadata(
    output_dir: str,
    config: Any,
    metrics: Optional[Dict[str, float]] = None,
    training_stats: Optional[Dict[str, Any]] = None,
    additional_info: Optional[Dict[str, Any]] = None
):
    """
    Save complete experiment metadata for reproducibility.
    
    Args:
        output_dir: Directory to save metadata
        config: Experiment configuration
        metrics: Final evaluation metrics
        training_stats: Training statistics (loss, rounds, etc.)
        additional_info: Any additional information to record
    """
    metadata = {
        'experiment_info': {
            'timestamp': datetime.now().isoformat(),
            'experiment_name': getattr(config, 'experiment_name', 'fedvuln_exp'),
            'seed': getattr(config, 'seed', None)
        },
        'environment': collect_environment_info(),
        'configuration': collect_config_info(config),
        'metrics': metrics or {},
        'training_stats': training_stats or {},
        'additional_info': additional_info or {}
    }
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    metadata_file = output_path / 'results_meta.json'
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"Metadata saved to: {metadata_file}")
    
    return metadata_file


class ExperimentTracker:
    """
    Track experiment progress and generate reproducibility metadata.
    """
    
    def __init__(self, output_dir: str, config: Any):
        """
        Args:
            output_dir: Directory for saving results
            config: Experiment configuration
        """
        self.output_dir = output_dir
        self.config = config
        self.metrics_history = []
        self.training_stats = {
            'rounds': [],
            'losses': [],
            'accuracies': [],
            'communication_bytes': []
        }
        self.start_time = datetime.now()
    
    def log_round(self, round_idx: int, metrics: Dict[str, float]):
        """
        Log metrics for a training round.
        
        Args:
            round_idx: Round number
            metrics: Metrics dictionary
        """
        entry = {
            'round': round_idx,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        self.metrics_history.append(entry)
        
        self.training_stats['rounds'].append(round_idx)
        if 'loss' in metrics:
            self.training_stats['losses'].append(metrics['loss'])
        if 'accuracy' in metrics:
            self.training_stats['accuracies'].append(metrics['accuracy'])
    
    def log_communication(self, bytes_sent: int):
        """
        Log communication volume.
        
        Args:
            bytes_sent: Bytes communicated in this round
        """
        self.training_stats['communication_bytes'].append(bytes_sent)
    
    def finalize(self, final_metrics: Optional[Dict[str, float]] = None):
        """
        Finalize experiment and save all metadata.
        
        Args:
            final_metrics: Final evaluation metrics
        """
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        training_summary = {
            'total_rounds': len(self.training_stats['rounds']),
            'total_duration_seconds': duration,
            'total_communication_gb': sum(self.training_stats['communication_bytes']) / 1e9 if self.training_stats['communication_bytes'] else 0,
            'metrics_history': self.metrics_history
        }
        
        save_results_metadata(
            output_dir=self.output_dir,
            config=self.config,
            metrics=final_metrics,
            training_stats=training_summary
        )
        
        print(f"Experiment completed in {duration:.2f} seconds")
        print(f"Total rounds: {training_summary['total_rounds']}")
        print(f"Total communication: {training_summary['total_communication_gb']:.2f} GB")


def load_experiment_metadata(metadata_file: str) -> Dict[str, Any]:
    """
    Load experiment metadata from JSON file.
    
    Args:
        metadata_file: Path to results_meta.json
        
    Returns:
        Metadata dictionary
    """
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    return metadata


def compare_experiments(metadata_files: list) -> None:
    """
    Compare multiple experiments side-by-side.
    
    Args:
        metadata_files: List of paths to results_meta.json files
    """
    experiments = []
    for file in metadata_files:
        exp = load_experiment_metadata(file)
        experiments.append(exp)
    
    print("\n" + "="*80)
    print("Experiment Comparison")
    print("="*80)
    
    for i, exp in enumerate(experiments):
        print(f"\nExperiment {i+1}:")
        print(f"  Name: {exp['experiment_info'].get('experiment_name', 'N/A')}")
        print(f"  Seed: {exp['experiment_info'].get('seed', 'N/A')}")
        print(f"  Timestamp: {exp['experiment_info'].get('timestamp', 'N/A')}")
        
        if exp.get('metrics'):
            print(f"  Metrics:")
            for key, value in exp['metrics'].items():
                print(f"    {key}: {value}")
        
        if exp.get('training_stats'):
            stats = exp['training_stats']
            print(f"  Training:")
            print(f"    Rounds: {stats.get('total_rounds', 'N/A')}")
            print(f"    Duration: {stats.get('total_duration_seconds', 0):.2f}s")
            print(f"    Communication: {stats.get('total_communication_gb', 0):.2f}GB")



