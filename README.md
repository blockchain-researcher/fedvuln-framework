# FedVuln: Scalable and Privacy-Preserving Federated Graph Learning for Smart Contract Vulnerability Detection

## Paper Summary

## Overview

FedVuln enables collaborative vulnerability detection across mutually distrustful organizations without exposing proprietary smart contract code. The framework achieves 82.1% F1-score under extreme non-IID conditions while maintaining strict differential privacy guarantees.

### Key Features

- **Structured Tensor Networks** with unitary constraints (92.3% centralized accuracy, 23% parameter reduction)
- **Neural ODEs** for temporal vulnerability patterns (+8.3pp for reentrancy/MEV)
- **Divergence-Aware Aggregation (DAA)** for robust federated optimization (4.6pp improvement over SCAFFOLD)
- **Adaptive Differential Privacy** with RDP accounting (epsilon=1.0, delta=1e-5)
- **Communication Efficiency**: 67% reduction via 8-bit quantization + Top-1% sparsification
- **3-Tier Feature Extraction**: Automatic fallback from Slither → AST → Bytecode (87.3% / 9.8% / 2.9% coverage)

## Paper Results

| Metric | Value | Condition |
|--------|-------|-----------|
| Centralized Accuracy | 92.3% | Full training data |
| Federated F1-Score | 82.1% | Extreme non-IID (α=0.008), N=200 |
| Privacy-Utility | 86.7% | (ε=1.0, δ=1e-5) |
| Reentrancy Detection | 94.2% recall | Neural ODE enabled |
| Communication Reduction | 67% | vs. FedAvg baseline |
| Rounds to 80% F1 | 140 | vs. FedAvg 233 rounds |

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0.1
- PyTorch Geometric 2.3.0
- CUDA 11.8+ (optional, for GPU acceleration)

### Quick Install

```bash
pip install -r requirements.txt
```

### Optional: Slither for Tier-1 Feature Extraction

```bash
pip install slither-analyzer solc-select
solc-select install 0.8.0
solc-select use 0.8.0
```

## Quick Start

### Example 1: Basic Federated Training

```bash
python examples/quickstart.py
```

This runs a minimal example with:
- 5 clients
- 10 federated rounds
- Compression enabled (Top-1%)
- Non-IID partitioning (α=0.1)

### Example 2: Privacy-Preserving Training

```bash
python examples/privacy_training.py
```

Demonstrates:
- Adaptive Differential Privacy with dynamic noise calibration
- Target (ε=1.0, δ=1e-5) as reported in paper
- 50 clients, 200 rounds
- RDP accounting with optimal α selection

### Example 3: Extreme Non-IID Scenario

```bash
python examples/extreme_noniid.py
```

Reproduces paper's extreme heterogeneity results:
- Dirichlet α=0.008
- 200 clients
- Divergence-Aware Aggregation (DAA)
- Target: 82.1% F1-score

## Dataset Preparation

FedVuln supports any Solidity smart contract dataset. Organize contracts as follows:

```
datasets/contracts/
  ├── contract1.sol
  ├── contract2.sol
  ├── contract3.sol
  ├── ...
  └── labels.csv
```

**labels.csv format:**
```csv
contract,label
contract1.sol,0
contract2.sol,1
contract3.sol,0
```

Where:
- `label=0`: Safe contract
- `label=1`: Vulnerable contract

### Sample Datasets

The paper uses:
1. **SolidiFI-benchmark**: 700 contracts with 7 vulnerability types
2. **SmartBugs-curated**: 1,200 manually verified contracts  
3. **Ethereum-mainnet**: 5,000 production contracts from mainnet

Public datasets available:
- [SmartBugs](https://github.com/smartbugs/smartbugs)
- [SolidiFI](https://github.com/DependableSystemsLab/SolidiFI)

## Command-Line Interface

### Main Training Script

```bash
python main.py [OPTIONS]
```

**Key Options:**
- `--config-preset`: Choose preset (default, centralized, extreme_noniid, privacy)
- `--partition-mode`: Data distribution (centralized, iid, dirichlet)
- `--num-clients N`: Number of federated clients
- `--rounds R`: Training rounds
- `--dirichlet-alpha A`: Non-IID severity (lower = more heterogeneous)
- `--target-epsilon E`: Privacy budget for DP
- `--seed S`: Random seed for reproducibility
- `--save-model`: Save trained model
- `--cpu`: Force CPU execution

### Examples

**Reproduce Paper Table 4 (Extreme Non-IID):**
```bash
python main.py --config-preset extreme_noniid \
               --num-clients 200 \
               --rounds 400 \
               --dirichlet-alpha 0.008 \
               --partition-mode dirichlet
```

**Privacy-Utility Tradeoff Analysis:**
```bash
for eps in 0.5 1.0 2.0; do
  python main.py --config-preset privacy --target-epsilon $eps --save-model
done
```

**Scalability Benchmark:**
```bash
python benchmark.py --scalability --num-clients 10 20 50 100 200
```

## Evaluation

### Model Evaluation

```bash
python evaluation.py --model experiments/model.pt \
                     --dataset datasets/contracts \
                     --batch-size 32
```

### Cross-Dataset Evaluation

```bash
python evaluation.py --model model.pt \
                     --dataset datasets/contracts \
                     --cross-eval
```

### Benchmarking Performance

```bash
python benchmark.py --dataset datasets/contracts \
                    --num-clients 50 \
                    --scalability
```

Measures:
- Forward/backward pass timing
- Memory consumption
- Communication volume
- Scaling efficiency

## Testing

FedVuln includes comprehensive unit and integration tests covering all components.

**Run all tests:**
```bash
pytest tests/ -v
```

**Test specific components:**
```bash
pytest tests/test_models.py -v        # Model architecture
pytest tests/test_federated.py -v     # Federated learning
pytest tests/test_privacy.py -v       # Privacy mechanisms
```

**Test coverage:**
```bash
pytest tests/ --cov=fedvuln --cov-report=html
```

## Architecture

### Core Components

```
FedVuln
├── Models
│   ├── ComplexEmbedding: 1247-dim → 256-dim complex features
│   ├── ComplexTensorLayer: Unitary-constrained message passing
│   ├── NeuralODE: Continuous vulnerability flow modeling
│   └── FocalLoss: Class imbalance handling (γ=2.0)
├── Federated
│   ├── Client: Local training with Adaptive DP-SGD
│   ├── Server: Orchestrates DAA aggregation
│   ├── DAA: Geometric interpolation (∆φ-aware)
│   ├── RDPAccountant: Privacy budget tracking
│   └── GradientCompressor: Top-K + 8-bit quantization
└── Data
    ├── SmartContractDataset: PyG-compatible loader
    └── FeatureExtractor: 3-tier (Slither/AST/Bytecode)
```

### Feature Extraction Pipeline

**Tier 1 (87.3% coverage):** Full semantic analysis via Slither
- 84 features: CFG topology, semantic properties, vulnerability indicators
- F1-score: 94.2%

**Tier 2 (9.8% coverage):** AST-based extraction
- 61 features: Function signatures, syntactic patterns, security indicators
- F1-score: 91.8% (−2.4pp degradation)

**Tier 3 (2.9% coverage):** Bytecode analysis
- 45 features: Opcode patterns, basic block structures
- F1-score: 88.6% (−5.6pp degradation)

All tiers pad to unified 1247-dim vector with tier quality indicator.

## Configuration Presets

Edit `fedvuln/config.py` or use command-line overrides:

| Preset | Clients | Rounds | Alpha | Privacy | Use Case |
|--------|---------|--------|-------|---------|----------|
| `default` | 50 | 200 | 0.008 | Disabled | Standard federated training |
| `centralized` | 1 | 50 | N/A | Disabled | Baseline comparison |
| `extreme_noniid` | 200 | 400 | 0.008 | Disabled | Extreme heterogeneity |
| `privacy` | 50 | 200 | 0.05 | ε=1.0 | DP evaluation |

## Reproducibility

All experiments use fixed seeds (42, 123, 456, 789, 2024) for reproducibility.

**Environment:**
- PyTorch 2.0.1
- PyTorch Geometric 2.3.0
- CUDA 11.8
- Ubuntu 20.04

**Hardware:**
- 4× RTX 3090 GPUs
- 500 simulated clients supported on commodity hardware

**Expected Results:**

| Experiment | Command | Expected F1 | Time (4×RTX3090) |
|------------|---------|-------------|------------------|
| Centralized | `--config-preset centralized` | 91.8% | ~2 hours |
| IID (50 clients) | `--num-clients 50 --partition-mode iid` | 89.7% | ~6 hours |
| Non-IID (α=0.1) | `--dirichlet-alpha 0.1` | 86.8% | ~8 hours |
| Extreme (α=0.008) | `--config-preset extreme_noniid` | 82.1% | ~18 hours |
| Privacy (ε=1.0) | `--config-preset privacy` | 86.7% | ~10 hours |

## Troubleshooting

**Issue: "No dataset found"**
- Ensure contracts are in `datasets/contracts/*.sol`
- Create `labels.csv` with format `contract,label`

**Issue: CUDA out of memory**
- Reduce `batch_size` in config (default: 32 → 16)
- Reduce `hidden_channels` (default: 256 → 128)
- Use fewer clients or lower participation rate

**Issue: Slither import error (Tier 1)**
- Framework automatically falls back to Tier 2 (AST)
- Install Slither: `pip install slither-analyzer solc-select`

**Issue: Slow training**
- Enable compression: already enabled by default in examples
- Reduce `num_layers` in model (default: 3 → 2)
- Use GPU acceleration (automatic if CUDA available)

## Development

**Code Structure:**
```
fedvuln/
  ├── __init__.py           # Package exports
  ├── config.py             # Configuration system
  ├── models/               # Neural network architectures
  │   ├── fedvuln.py       # Main FedVuln model
  │   ├── layers.py        # Tensor network layers
  │   ├── neural_ode.py    # Neural ODE implementation
  │   └── losses.py        # Focal loss
  ├── federated/            # Federated learning
  │   ├── client.py        # Client training
  │   ├── server.py        # Server orchestration
  │   ├── aggregation.py   # DAA algorithm
  │   ├── privacy.py       # Adaptive DP
  │   ├── rdp.py           # RDP accounting
  │   ├── metrics.py       # Evaluation metrics
  │   └── compression.py   # Gradient compression
  ├── data/                 # Data processing
  │   ├── dataset.py       # Dataset class
  │   ├── features.py      # 3-tier extraction
  │   └── partitioning.py  # Non-IID partitioning
  └── utils/                # Utilities
      ├── logger.py        # Logging system
      └── reproducibility.py # Experiment tracking
```

**Adding New Vulnerability Types:**
1. Update `VulnerabilityMetrics.VULNERABILITY_TYPES` in `federated/metrics.py`
2. Add detection patterns to `FeatureExtractor` in `data/features.py`
3. Update `labels.csv` with new vulnerability labels

**Extending to Other Blockchains:**
- Modify `FeatureExtractor` for target bytecode format
- Adjust `TOTAL_DIM` if feature count changes
- Re-tune model hyperparameters for new data distribution

## Citation

If you use FedVuln in your research, please cite our paper.

## License and Usage Terms

**License**: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)

## Acknowledgments

- CICIoT2023 dataset for validation
- SmartBugs and SolidiFI communities for public datasets
- PyTorch and PyTorch Geometric teams

