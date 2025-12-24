# HIV Inhibitor Prediction with Graph Neural Networks

A professional GNN-based molecular property prediction system with automated hyperparameter optimization, experiment tracking, and web-based inference.

## Features

- 🧬 **Graph Neural Network** - TransformerConv-based architecture for molecular graphs
- 🔬 **Automated HPO** - Bayesian optimization with Optuna TPE sampler
- 📊 **Experiment Tracking** - Complete MLflow integration
- ⚡ **Performance Optimized** - Mixed precision training, data caching, early stopping
- 🎯 **Trial Pruning** - Intelligent early stopping for inefficient trials
- 🌐 **Web Dashboard** - Streamlit-based inference interface
- 🛠️ **MLflow Manager** - Professional experiment management tool

---

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment (recommended)
conda env create -f environment.yml
conda activate gnn-hiv
```

Alternative: Manual installation
```bash
conda create -n gnn-hiv python=3.10
conda activate gnn-hiv
conda install -c conda-forge rdkit
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
conda install pyg -c pyg
pip install deepchem mlflow streamlit optuna pandas numpy scikit-learn matplotlib seaborn tqdm
```

### 2. Start MLflow Server

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./artifacts --host 127.0.0.1 --port 5000
```

Access UI at: http://localhost:5000

### 3. Run Hyperparameter Optimization

```bash
python train_optuna.py
```

### 4. Retrain Best Model

Edit `retrain_best.py` line 93 with your best Run ID from MLflow UI:
```python
best_run_id = "your_run_id_here"
```

Then run:
```bash
python retrain_best.py
```

### 5. Start Web Dashboard

```bash
streamlit run dashboard.py
```

Access at: http://localhost:8501

---

## Configuration

All settings are centralized in `config_optuna.py`:

### Training Configuration
```python
class TrainingConfig:
    MAX_EPOCHS = 300
    EARLY_STOPPING_PATIENCE = 10
    USE_AMP = True  # Mixed precision training
    PRINT_EVERY = 30
```

### Hyperparameter Search Space
```python
HYPERPARAMETERS = {
    "batch_size": [128, 256, 512],              # Categorical
    "learning_rate": (0.001, 0.1),              # Continuous (log scale)
    "model_embedding_size": [64, 128, 256],
    # ... more parameters
}
```

### Pruning Configuration
```python
class PruningConfig:
    ENABLE_PRUNING = True
    PRUNER_TYPE = "median"  # median, percentile, hyperband
    PRUNING_METRIC = "test_loss"
    PRUNING_INTERVAL = 20
```

---

## MLflow Experiment Manager

Professional command-line tool for MLflow experiment management:

```bash
# List all experiments
python mlexp.py list

# Show experiment details
python mlexp.py info GNN-HIV-Optuna

# Delete experiment permanently
python mlexp.py delete GNN-HIV-Optuna

# Restore deleted experiment
python mlexp.py restore GNN-HIV-Optuna
```

---

## Project Structure

```
gnn-project/
├── config_optuna.py           # Centralized configuration
├── train_optuna.py            # Training with Optuna HPO
├── retrain_best.py            # Best model retraining
├── model.py                   # GNN architecture
├── dataset_featurizer.py      # Molecular dataset with DeepChem
├── dataset.py                 # PyG dataset example (educational)
├── utils.py                   # Utility functions
├── dashboard.py               # Streamlit web interface
├── mlexp.py                   # MLflow experiment manager
├── oversample_data.py         # Data balancing script
├── environment.yml            # Conda environment spec
├── data/
│   ├── raw/                   # Raw CSV data
│   └── processed/             # Cached molecular graphs
├── artifacts/                 # MLflow model storage
└── mlflow.db                  # MLflow tracking database
```

---

## Training Details

### Monitored Metrics

**Per Epoch (MLflow tracked):**
- `train_loss`, `train_accuracy`, `train_f1`
- `test_loss`, `test_accuracy`, `test_f1`, `test_roc_auc`

**Console Only:**
- Best value and epoch per trial
- Pruning statistics
- Final best hyperparameters

### Optimization Strategy

- **Sampler**: TPE (Tree-structured Parzen Estimator) - Bayesian optimization
- **Pruning**: MedianPruner with configurable thresholds
- **Early Stopping**: 10 epochs patience (configurable)
- **Mixed Precision**: Automatic FP16/FP32 (GPU only)

### Performance Features

- **Data Caching**: Datasets loaded once, reused across trials
- **Persistent Workers**: DataLoader workers stay alive
- **Pin Memory**: Faster GPU transfers
- **Prefetching**: Pipeline optimization
- **cuDNN Autotuning**: Optimal conv kernels

---

## Dataset

HIV dataset for molecular activity prediction.

**Format:**
- CSV with `smiles` (molecular structure) and `HIV_active` (binary label)
- Training: `HIV_train_oversampled.csv` (balanced)
- Testing: `HIV_test.csv`

**Preprocessing:**
Automated on first run using DeepChem featurizer:
- Molecular graph construction
- Node features: Atomic properties (30D)
- Edge features: Bond properties (11D)

---

## Model Architecture

**Graph Transformer Network:**
- TransformerConv layers with multi-head attention
- TopK pooling for graph coarsening
- Global pooling (mean + max)
- Dense layers for classification

**Hyperparameters:**
- Embedding size: 64-256
- Attention heads: 1-3
- Layers: 2-4
- Dropout rate: 0.1-0.3
- TopK ratio: 0.3-0.5

---

## Troubleshooting

### MLflow Experiment Deleted
```bash
# Restore or permanently delete
python mlexp.py restore GNN-HIV-Optuna
# or
python mlexp.py delete GNN-HIV-Optuna
```

### CUDA Out of Memory
Edit `config_optuna.py`:
```python
HYPERPARAMETERS = {
    "batch_size": [64, 128],  # Reduce sizes
    ...
}
```

### Dataset Cache Issues
```bash
rm -rf data/processed/
# Will rebuild on next run
```

---

## Technical Stack

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch 2.x, PyTorch Geometric |
| Chemistry | RDKit, DeepChem |
| HPO | Optuna (TPE sampler) |
| Experiment Tracking | MLflow |
| Web Interface | Streamlit |
| Data Processing | Pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |

---

## Advanced Usage

### Custom Hyperparameter Space

Edit `config_optuna.py`:
```python
HYPERPARAMETERS = {
    "learning_rate": (0.0001, 0.01),  # Narrower range
    "model_layers": [3, 4, 5],        # More layers
    # Add new parameters...
}
```

### Change Optimization Metric

```python
class PruningConfig:
    PRUNING_METRIC = "test_f1"  # F1 instead of loss

class OptunaConfig:
    DIRECTION = "maximize"  # For F1/accuracy
```

### Disable Pruning

```python
class PruningConfig:
    ENABLE_PRUNING = False
```

---

## Citation

```bibtex
@software{hiv_gnn_predictor,
  title = {HIV Inhibitor Prediction with Graph Neural Networks},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/gnn-project}
}
```

---

## License

MIT License

---

**Last Updated**: December 2024  
**Version**: 2.0  
**Python**: 3.10+  
**CUDA**: 11.8+ (recommended)
