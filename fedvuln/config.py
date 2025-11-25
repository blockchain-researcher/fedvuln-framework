"""
Configuration system for FedVuln experiments.

Centralizes all hyperparameters and settings matching paper specifications.
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import os


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    in_channels: int = 1247
    hidden_channels: int = 256
    num_classes: int = 2
    num_layers: int = 3
    dropout: float = 0.2
    
    ode_integration_time: Tuple[float, float] = (0.0, 5.0)
    ode_rtol: float = 1e-5
    ode_atol: float = 1e-5


@dataclass
class TrainingConfig:
    """Training hyperparameters from paper."""
    lr: float = 2e-3
    lr_min: float = 1e-5
    weight_decay: float = 5e-4
    batch_size: int = 32
    
    focal_loss_gamma: float = 2.0
    focal_loss_alpha: Optional[float] = None
    
    grad_clip_norm: float = 1.0


@dataclass
class FederatedConfig:
    """Federated learning settings."""
    num_clients: int = 50
    participation_rate: float = 0.2
    rounds: int = 200
    local_epochs: int = 2
    
    dirichlet_alpha: float = 0.008
    
    compression_ratio: float = 0.01
    quantization_bits: int = 8


@dataclass
class PrivacyConfig:
    """Differential privacy parameters."""
    enable_dp: bool = True
    sigma0: float = 0.8
    clip_norm: float = 1.0
    gamma: float = 0.1
    beta: float = 0.9
    
    target_epsilon: float = 1.0
    target_delta: float = 1e-5


@dataclass
class DataConfig:
    """Dataset configuration."""
    dataset_name: str = 'solidifi'
    data_root: str = './data_real'
    contracts_dir: str = './datasets/contracts'
    
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    
    num_workers: int = 4


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    seed: int = 42
    device: str = 'cuda'
    log_interval: int = 10
    save_interval: int = 50
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'federated': self.federated.__dict__,
            'privacy': self.privacy.__dict__,
            'data': self.data.__dict__,
            'seed': self.seed,
            'device': self.device,
            'log_interval': self.log_interval,
            'save_interval': self.save_interval
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'ExperimentConfig':
        """Load from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            federated=FederatedConfig(**config_dict.get('federated', {})),
            privacy=PrivacyConfig(**config_dict.get('privacy', {})),
            data=DataConfig(**config_dict.get('data', {})),
            seed=config_dict.get('seed', 42),
            device=config_dict.get('device', 'cuda'),
            log_interval=config_dict.get('log_interval', 10),
            save_interval=config_dict.get('save_interval', 50)
        )


def get_default_config() -> ExperimentConfig:
    """Get default configuration matching paper specifications."""
    return ExperimentConfig()


def get_centralized_config() -> ExperimentConfig:
    """Configuration for centralized baseline."""
    config = ExperimentConfig()
    config.federated.num_clients = 1
    config.federated.participation_rate = 1.0
    config.federated.rounds = 50
    config.privacy.enable_dp = False
    return config


def get_extreme_noniid_config() -> ExperimentConfig:
    """Configuration for extreme non-IID evaluation (Dirichlet α=0.008)."""
    config = ExperimentConfig()
    config.federated.num_clients = 200
    config.federated.participation_rate = 0.2
    config.federated.dirichlet_alpha = 0.008
    config.federated.rounds = 400
    return config


def get_privacy_config(epsilon: float = 1.0) -> ExperimentConfig:
    """Configuration for privacy evaluation at specific ε."""
    config = ExperimentConfig()
    config.privacy.enable_dp = True
    config.privacy.target_epsilon = epsilon
    return config
