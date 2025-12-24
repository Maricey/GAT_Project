# %% imports
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,0.0.0.0'
os.environ['no_proxy'] = 'localhost,127.0.0.1,0.0.0.0'
import warnings
warnings.filterwarnings('ignore')

# 拦截TensorFlow日志
import logging
logging.getLogger('tensorflow').disabled = True
logging.getLogger('absl').disabled = True

# 拦截MLflow警告
logging.getLogger('mlflow').setLevel(logging.ERROR)

import torch
from torch_geometric.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score, \
    accuracy_score, precision_score, recall_score, roc_auc_score
import numpy as np
from tqdm import tqdm
from dataset_featurizer import MoleculeDataset
from model import GNN
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def setup_device():
    """初始化并返回设备配置"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 70}")
    print(f"Device Configuration:")
    print(f"{'=' * 70}")
    print(f"Device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")

    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"Current GPU memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

        # 添加性能优化
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        print("WARNING: Running on CPU! Training will be VERY slow.")
    print(f"{'=' * 70}\n")

    return device

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_epoch(epoch, model, train_loader, optimizer, loss_fn, device, scaler):
    all_preds = []
    all_labels = []
    running_loss = 0.0
    step = 0

    for batch in tqdm(
        train_loader,
        desc=f"Epoch {epoch:3d}",
        ncols=80,  # 固定宽度，避免终端宽度变化
        leave=True,  # 保留进度条（每个 epoch 一行）
        position=0,  # 固定位置
        dynamic_ncols=False  # 不动态调整宽度
        ):
        batch = batch.to(device, non_blocking=True)

        # 使用混合精度
        with torch.cuda.amp.autocast():
            pred = model(batch.x.float(),
                         batch.edge_attr.float(),
                         batch.edge_index,
                         batch.batch)
            loss = loss_fn(torch.squeeze(pred), batch.y.float())

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        step += 1
        all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
        all_labels.append(batch.y.cpu().detach().numpy())

    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()
    metrics = calculate_metrics(all_preds, all_labels, epoch, "train")
    return running_loss / step, metrics

def test(epoch, model, test_loader, loss_fn, device):
    all_preds = []
    all_labels = []
    running_loss = 0.0
    step = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device, non_blocking=True)

            # 使用混合精度
            with torch.cuda.amp.autocast():
                pred = model(batch.x.float(),
                             batch.edge_attr.float(),
                             batch.edge_index,
                             batch.batch)
                loss = loss_fn(torch.squeeze(pred), batch.y.float())

            running_loss += loss.item()
            step += 1
            all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
            all_labels.append(batch.y.cpu().detach().numpy())

    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    metrics = calculate_metrics(all_preds, all_labels, epoch, "test")
    log_conf_matrix(all_preds, all_labels, epoch)
    return running_loss / step, metrics

def log_conf_matrix(y_pred, y_true, epoch):
    os.makedirs('data/images', exist_ok=True)
    cm = confusion_matrix(y_pred, y_true)
    classes = ["Inactive", "Active"]
    df_cfm = pd.DataFrame(cm, index=classes, columns=classes)

    plt.figure(figsize=(10, 7))
    sns.heatmap(df_cfm, annot=True, cmap='Blues', fmt='g')
    plt.title(f'Confusion Matrix - Epoch {epoch}')
    plt.savefig(f'data/images/cm_{epoch}.png', dpi=100, bbox_inches='tight')
    mlflow.log_artifact(f"data/images/cm_{epoch}.png", artifact_path="confusion_matrices")
    plt.close()

def calculate_metrics(y_pred, y_true, epoch, type):
    cm = confusion_matrix(y_pred, y_true)
    print(f"\nConfusion matrix ({type}):\n{cm}")

    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    print(f"F1 Score: {f1:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")

    metrics_dict = {
        f"F1-{type}": float(f1),
        f"Accuracy-{type}": float(acc),
        f"Precision-{type}": float(prec),
        f"Recall-{type}": float(rec)
    }

    try:
        roc = roc_auc_score(y_true, y_pred)
        print(f"ROC AUC: {roc:.4f}")
        metrics_dict[f"ROC-AUC-{type}"] = float(roc)
    except:
        metrics_dict[f"ROC-AUC-{type}"] = 0.0
        print(f"ROC AUC: not defined")

    mlflow.log_metrics(metrics_dict, step=epoch)
    return metrics_dict

run_counter = 0
def run_one_training(params, device):
    """单次训练运行"""
    from config import SIGNATURE

    global run_counter
    run_counter += 1
    params = params[0]
    run_name = f"trial_{run_counter:03d}"

    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.set_tags({
            "model_type": "GNN",
            "framework": "PyTorch Geometric",
            "device": str(device)
        })

        mlflow.log_params(params)

        # 数据加载
        train_dataset = MoleculeDataset(root="data/", filename="HIV_train_oversampled.csv")
        test_dataset = MoleculeDataset(root="data/", filename="HIV_test.csv", test=True)
        params["model_edge_dim"] = train_dataset[0].edge_attr.shape[1]

        mlflow.log_params({
            "train_size": len(train_dataset),
            "test_size": len(test_dataset)
        })

        train_loader = DataLoader(
            train_dataset,
            batch_size=params["batch_size"],
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2  # 添加预取
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=params["batch_size"],
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2  # 添加预取
        )

        # 模型初始化
        model_params = {k: v for k, v in params.items() if k.startswith("model_")}
        model = GNN(feature_size=train_dataset[0].x.shape[1], model_params=model_params)
        model = model.to(device)

        num_params = count_parameters(model)
        print(f"\nParameters: {num_params:,}")
        mlflow.log_param("num_params", num_params)

        # 添加混合精度 Scaler
        scaler = torch.cuda.amp.GradScaler()

        # 训练配置
        weight = torch.tensor([params["pos_weight"]], dtype=torch.float32).to(device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=params["learning_rate"],
            momentum=params["sgd_momentum"],
            weight_decay=params["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=params["scheduler_gamma"]
        )

        best_loss = float('inf')
        best_epoch = 0
        early_stopping_counter = 0

        for epoch in range(300):
            if early_stopping_counter > 10:
                print(f"Early stopping at epoch {epoch}")
                break

            model.train()
            train_loss, _ = train_one_epoch(epoch, model, train_loader, optimizer, loss_fn, device, scaler)
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f}")
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("learning_rate", optimizer.param_groups[0]['lr'], step=epoch)

            if epoch % 5 == 0:
                model.eval()
                test_loss, _ = test(epoch, model, test_loader, loss_fn, device)
                print(f"Epoch {epoch:3d} | Test Loss: {test_loss:.4f}")
                mlflow.log_metric("test_loss", test_loss, step=epoch)

                if test_loss < best_loss:
                    best_loss = test_loss
                    best_epoch = epoch
                    early_stopping_counter = 0
                    mlflow.pytorch.log_model(
                        model,
                        artifact_path="model",
                        signature=SIGNATURE,
                        step=epoch
                    )
                    print(f"  ✓ Checkpoint saved")
                else:
                    early_stopping_counter += 1

            scheduler.step()

        mlflow.log_metrics({
            "best_loss": best_loss,
            "best_epoch": best_epoch
        })

        print(f"\nBest test loss: {best_loss:.4f} at epoch {best_epoch}\n")

    return [best_loss]


if __name__ == "__main__":
    # 所有初始化代码
    device = setup_device()

    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("GNN-HIV")
    mlflow.enable_system_metrics_logging()

    print("=" * 70)
    print("Running hyperparameter search with Mango...")
    print("=" * 70)

    from mango import Tuner
    from config import HYPERPARAMETERS


    def objective(params):
        return run_one_training(params, device)


    with mlflow.start_run(run_name="Mango_HPO") as parent_run:
        NUM_TRIALS = 100
        mlflow.set_tags({
            "optimizer": "Mango-Bayesian",
            "n_trials": NUM_TRIALS
        })

        config = {
            "optimizer": "Random",
            "num_iteration": NUM_TRIALS
        }

        tuner = Tuner(HYPERPARAMETERS, objective=objective, conf_dict=config)
        results = tuner.minimize()

        print(f"\n{'=' * 70}")
        print(f"Optimization completed!")
        print(f"Results: {results}")
        print(f"{'=' * 70}")