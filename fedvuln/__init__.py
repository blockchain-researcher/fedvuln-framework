"""
FedVuln: Federated Smart Contract Vulnerability Detection

A privacy-preserving federated graph learning framework for collaborative
smart contract vulnerability detection across mutually distrustful organizations.

Key components:
- Structured Tensor Networks with unitary constraints
- Neural ODEs for temporal vulnerability modeling
- Divergence-Aware Aggregation (DAA) for federated training
- Adaptive Differential Privacy for privacy preservation
"""

__version__ = "1.0.0"

from .models.fedvuln import FedVulnModel
from .models.layers import ComplexTensorLayer, ComplexEmbedding
from .models.neural_ode import NeuralODE
from .models.losses import FocalLoss

from .federated.client import Client
from .federated.server import Server
from .federated.aggregation import divergence_aware_aggregation
from .federated.privacy import AdaptiveDP
from .federated.metrics import MetricsTracker, VulnerabilityMetrics
from .federated.compression import GradientCompressor

from .data.dataset import SmartContractDataset
from .data.features import FeatureExtractor

__all__ = [
    "FedVulnModel",
    "ComplexTensorLayer",
    "ComplexEmbedding",
    "NeuralODE",
    "FocalLoss",
    "Client",
    "Server",
    "divergence_aware_aggregation",
    "AdaptiveDP",
    "MetricsTracker",
    "VulnerabilityMetrics",
    "GradientCompressor",
    "SmartContractDataset",
    "FeatureExtractor",
]
