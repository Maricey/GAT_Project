# HIV Inhibitor Prediction with Graph Neural Networks

This project implements a Graph Neural Network (GNN) for predicting HIV inhibitor activity using PyTorch Geometric, with MLflow for experiment tracking and Optuna for hyperparameter optimization.

---

## Prerequisites

### Installing RDKit
RDKit is required for molecular structure processing.

**Anaconda (Recommended):**
```bash
conda install -c conda-forge rdkit
```

**Ubuntu/WSL:**
```bash
sudo apt-get install python3-rdkit
```

**Windows/Mac:**
Follow official instructions: https://www.rdkit.org/docs/Install.html

### Installing PyTorch Geometric
Follow the official guide: https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html

**Make sure your CUDA version matches your PyTorch version.**

Example for CUDA 11.8:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
```

### Installing Other Dependencies
```bash
pip install deepchem mlflow streamlit optuna
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Dataset Setup

Place your data files in the `data/` directory:
```
data/
├── HIV_train_oversampled.csv
└── HIV_test.csv
```

**Format**: CSV with `smiles` and `HIV_active` columns.

The dataset will be automatically processed on first run. Cached features will be stored in `data/processed/`.

---

## Configuration

All configurations are centralized in `config.py`.

### Quick Configuration

**Basic Training Settings:**
```python
class TrainingConfig:
    MAX_EPOCHS = 300
    EARLY_STOPPING_PATIENCE = 10
    USE_AMP = True  # Mixed precision training
    PRINT_EVERY = 10  # Print metrics every N epochs
```

**Pruning Settings:**
```python
class PruningConfig:
    ENABLE_PRUNING = True  # Enable/disable pruning
    PRUNER_TYPE = "median"  # "median", "percentile", "hyperband", "none"
    PRUNING_METRIC = "test_loss"  # "test_loss", "test_f1", "test_accuracy"
    PRUNING_INTERVAL = 20  # Check every N epochs
```

**Hyperparameter Search Space:**
```python
HYPERPARAMETERS = {
    "batch_size": [128, 256, 512],
    "learning_rate": (0.001, 0.1),
    "model_embedding_size": [64, 128, 256],
    # ... other parameters
}
```

### Configuration Options

| Setting | Options | Description |
|---------|---------|-------------|
| `ENABLE_PRUNING` | True/False | Enable early stopping of bad trials |
| `PRUNER_TYPE` | median, percentile, hyperband | Pruning strategy |
| `PRUNING_METRIC` | test_loss, test_f1, test_accuracy | Metric to optimize |
| `PRUNING_INTERVAL` | 10, 20, 50 | Epochs between pruning checks |

---

## Training the Model

### 1. Start MLflow Server
**Keep this terminal running:**
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --default-artifact-root ./artifacts \
              --host 127.0.0.1 --port 5000
```

Access MLflow UI at: http://localhost:5000

### 2. Configure Training (Optional)

Edit `config.py` to customize:
- Number of trials: `OptunaConfig.NUM_TRIALS = 100`
- Pruning settings: `PruningConfig.ENABLE_PRUNING = True`
- Training epochs: `TrainingConfig.MAX_EPOCHS = 300`

### 3. Run Hyperparameter Optimization
**In a new terminal:**
```bash
python train_optuna.py
```

**What happens:**
- Datasets are loaded once at startup (cached for all trials)
- Optuna runs N trials with different hyperparameters
- Each trial trains a model and logs metrics to MLflow
- Bad trials are pruned early based on configuration
- Progress bars show training status for each epoch
- Both training and testing metrics are monitored

**Training output example:**
```
Loading datasets...
----------------------------------------------------------------------
Building index cache for train dataset...
✓ Found 71629 valid files
Building index cache for test dataset...
✓ Found 3997 valid files
----------------------------------------------------------------------
✓ Train: 71629 samples | Test: 3997 samples

======================================================================
Trial 0 | Batch: 256 | LR: 0.0234
======================================================================
Trial  0 Epoch   0: 100%|███| 280/280 [00:30<00:00, 9.33it/s, loss=0.4523]
Trial  0 Epoch   1: 100%|███| 280/280 [00:29<00:00, 9.52it/s, loss=0.3912]
Epoch   0 | Train Loss: 0.5234 F1: 0.7123 | Test Loss: 0.4821 F1: 0.7456 Acc: 0.8301
Epoch  10 | Train Loss: 0.3912 F1: 0.8234 | Test Loss: 0.3456 F1: 0.8567 Acc: 0.8923
...
======================================================================
Trial 0 Completed | Best: 0.2756 @ epoch 45
======================================================================
```

**Monitored Metrics:**

- Training: `train_loss`, `train_f1`, `train_accuracy`
- Testing: `test_loss`, `test_f1`, `test_accuracy`, `test_roc_auc`

### 4. Find Best Model in MLflow UI

**Step-by-step:**

1. Open http://localhost:5000
2. Click **Experiments** → Select **GNN-HIV-Optuna-v3**
3. Click column header **best_value** to sort ascending
4. Click on the top run (best performance)
5. Copy the **Run ID** (32-character hex string)
   - Example: `f2e185076fe14e7fbd2a524e036f0a3d`
6. Verify metrics in the **Metrics** tab

---

## Retraining and Registering Best Model

### 1. Configure Run ID
Edit `retrain_best.py`, line 94:
```python
best_run_id = "your_run_id_here"  # Paste your Run ID from MLflow UI
```

### 2. Retrain with Best Parameters
```bash
python retrain_best.py
```

This script will:
- Load best hyperparameters from MLflow
- Retrain the model with those parameters
- Save model to `./artifacts`
- Register as `GraphTransformer` in MLflow Model Registry

**Output example:**

```
Using best parameters...
Best Loss: 0.2756

Training completed!
Best test loss: 0.3871 (Epoch 45)
Model registered to MLflow Model Registry
Model name: GraphTransformer
```

### 3. Verify Registration
In MLflow UI:
1. Click **Models** in sidebar
2. Find **GraphTransformer**
3. Check version number

---

## Dashboard Deployment

You need to start two services:

### 1. MLflow Server
**Terminal 1:**
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --default-artifact-root ./artifacts \
              --host 127.0.0.1 --port 5000
```

### 2. Streamlit Dashboard
**Terminal 2:**
```bash
streamlit run dashboard.py
```

Access the dashboard at: http://localhost:8501

---

## Using the Dashboard

### Input Methods

**Option 1: SMILES String**
1. Expand "Specify SMILES string"
2. Enter molecular SMILES notation
   - Example: `CC(=O)OC1=CC=CC=C1C(=O)O` (Aspirin)
3. Click "Get predictions"

**Option 2: MOL File**
1. Expand "Upload a mol file"
2. Upload `.mol` format file
3. Click "Get predictions"

### Output
- Molecular structure visualization
- Prediction: Yes/No (HIV inhibitor)
- Model information (name, version, URI)

---

## Advanced Configuration

### Pruning Strategies

**Conservative (Recommended):**

```
PruningConfig.ENABLE_PRUNING = True
PruningConfig.PRUNER_TYPE = "median"
PruningConfig.PRUNING_INTERVAL = 20
```

**Aggressive (Fast exploration):**
```
PruningConfig.ENABLE_PRUNING = True
PruningConfig.PRUNER_TYPE = "percentile"
PruningConfig.PRUNING_INTERVAL = 10
PruningConfig.PERCENTILE_PRUNER["percentile"] = 30.0
```

**No Pruning (Complete all trials):**

```
PruningConfig.ENABLE_PRUNING = False
```

### Optimization Metrics

**Use F1-score (for imbalanced data):**

```
PruningConfig.PRUNING_METRIC = "test_f1"
OptunaConfig.DIRECTION = "maximize"
```

**Use Accuracy:**
```
PruningConfig.PRUNING_METRIC = "test_accuracy"
OptunaConfig.DIRECTION = "maximize"
```

**Use Loss (default):**
```
PruningConfig.PRUNING_METRIC = "test_loss"
OptunaConfig.DIRECTION = "minimize"
```

---

## Project Structure
```
gnn-project/
├── data/                      # Dataset directory
│   ├── HIV_train_oversampled.csv
│   ├── HIV_test.csv
│   └── processed/             # Auto-generated cache
├── artifacts/                 # MLflow model storage
├── mlflow.db                  # MLflow metadata
├── config.py                  # Unified configuration file
├── dataset_featurizer.py      # Dataset class
├── model.py                   # GNN architecture
├── train_optuna.py            # Training script with Optuna
├── retrain_best.py            # Best model retraining
├── utils.py                   # Utility functions
└── dashboard.py               # Streamlit interface
```

---

## Troubleshooting

### MLflow Connection Failed
```bash
# Check if port 5000 is in use
lsof -i :5000

# Restart MLflow server
mlflow server --host 127.0.0.1 --port 5000
```

### Model Not Found
```bash
# Register model by retraining
python retrain_best.py
```

### CUDA Out of Memory
Reduce batch size in `config.py`:
```python
HYPERPARAMETERS = {
    "batch_size": [64, 128, 256],  # Reduced from [128, 256, 512]
    # ... other parameters
}
```

### Dataset Loading Issues
```bash
# Clear processed data cache
rm -rf data/processed/

# The dataset will be rebuilt on next run
```

### Training Progress Issues
If you see repeated "Building index cache" messages:
- The dataset is being reloaded multiple times
- This is fixed in the current version by pre-loading datasets
- Make sure you're using the latest `train_optuna.py`

---

## Feature Engineering

Node and edge features based on:
- https://www.researchgate.net/figure/Descriptions-of-node-and-edge-features_tbl1_339424976

### Dataset
HIV dataset from molecular activity prediction tasks.

### GPU Recommendation
**Highly recommended to use GPU with CUDA** for training.
- Training on CPU will be extremely slow
- Inference works fine on CPU

---

## Technical Stack

- **PyTorch** 2.x
- **PyTorch Geometric** (latest)
- **RDKit** for molecular processing
- **DeepChem** for feature extraction
- **MLflow** for experiment tracking
- **Optuna** for hyperparameter optimization (TPE sampler)
- **Streamlit** for web interface

---

## Quick Start
```bash
# 1. Start MLflow (Terminal 1)
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --default-artifact-root ./artifacts \
              --host 127.0.0.1 --port 5000

# 2. Configure settings (optional)
# Edit config.py to adjust:
# - Number of trials
# - Pruning strategy
# - Optimization metric

# 3. Train model (Terminal 2)
python train_optuna.py

# 4. Get best Run ID from http://localhost:5000
# Navigate to Experiments → GNN-HIV-Optuna-v3 → Sort by best_value

# 5. Edit retrain_best.py with your Run ID

# 6. Retrain and register model (Terminal 2)
python retrain_best.py

# 7. Start dashboard (Terminal 3)
streamlit run dashboard.py

# 8. Open http://localhost:8501 and predict!
```

---

## Configuration Examples

### Example 1: Fast Exploration (50 trials, aggressive pruning)
```
# In config.py
OptunaConfig.NUM_TRIALS = 50
PruningConfig.ENABLE_PRUNING = True
PruningConfig.PRUNER_TYPE = "percentile"
PruningConfig.PRUNING_INTERVAL = 10
```

### Example 2: Conservative Search (100 trials, gentle pruning)
```
# In config.py
OptunaConfig.NUM_TRIALS = 100
PruningConfig.ENABLE_PRUNING = True
PruningConfig.PRUNER_TYPE = "median"
PruningConfig.PRUNING_INTERVAL = 20
```

### Example 3: Complete Search (no pruning)
```
# In config.py
OptunaConfig.NUM_TRIALS = 50
PruningConfig.ENABLE_PRUNING = False
```

---

## Citation

If you use this project in your research, please cite:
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

This project is licensed under the MIT License.

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].

---

**Last Updated**: December 2024  
**Version**: 1.0