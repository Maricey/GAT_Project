import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,0.0.0.0'
os.environ['no_proxy'] = 'localhost,127.0.0.1,0.0.0.0'

import warnings

warnings.filterwarnings('ignore')

import logging

logging.getLogger('tensorflow').disabled = True
logging.getLogger('absl').disabled = True
logging.getLogger('mlflow').setLevel(logging.ERROR)

import sys
import torch
from torch_geometric.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
import numpy as np
from tqdm import tqdm

from dataset_featurizer import MoleculeDataset
from model import GNN
import mlflow
import mlflow.pytorch
import optuna

from config_optuna import (
    HYPERPARAMETERS, SIGNATURE,
    TrainingConfig, PruningConfig, OptunaConfig, MLflowConfig, DataConfig
)

# 全局缓存数据集（只加载一次）
_TRAIN_DATASET = None
_TEST_DATASET = None


def setup_device():
    """初始化设备"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 70}")
    print("Device Configuration")
    print(f"{'=' * 70}")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    print(f"{'=' * 70}\n")
    return device


def load_datasets():
    """加载并缓存数据集"""
    global _TRAIN_DATASET, _TEST_DATASET

    if _TRAIN_DATASET is None:
        print("Loading datasets...")
        print("-" * 70)
        _TRAIN_DATASET = MoleculeDataset(root=DataConfig.DATA_ROOT, filename=DataConfig.TRAIN_FILE)
        _TEST_DATASET = MoleculeDataset(root=DataConfig.DATA_ROOT, filename=DataConfig.TEST_FILE, test=True)
        print("-" * 70)
        print(f"✓ Train: {len(_TRAIN_DATASET)} samples | Test: {len(_TEST_DATASET)} samples")
        print()

    return _TRAIN_DATASET, _TEST_DATASET


def create_pruner():
    """创建Pruner"""
    if not PruningConfig.ENABLE_PRUNING:
        return optuna.pruners.NopPruner()

    pruner_map = {
        "median": lambda: optuna.pruners.MedianPruner(**PruningConfig.MEDIAN_PRUNER),
        "percentile": lambda: optuna.pruners.PercentilePruner(**PruningConfig.PERCENTILE_PRUNER),
        "hyperband": lambda: optuna.pruners.HyperbandPruner(**PruningConfig.HYPERBAND_PRUNER),
        "none": lambda: optuna.pruners.NopPruner()
    }

    return pruner_map[PruningConfig.PRUNER_TYPE.lower()]()


def suggest_hyperparameter(trial, param_name, param_range):
    """建议超参数值"""
    if isinstance(param_range, list):
        return trial.suggest_categorical(param_name, param_range)
    else:
        min_val, max_val = param_range
        log_scale = "learning_rate" in param_name
        return trial.suggest_float(param_name, min_val, max_val, log=log_scale)


def train_one_epoch(trial_num, epoch, model, train_loader, optimizer, loss_fn, device, scaler):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(
        train_loader,
        desc=f"Trial {trial_num:2d} Epoch {epoch:3d}",
        ncols=90,
        leave=True,
        position=0,
        dynamic_ncols=False,
        file=sys.stdout
    )

    for batch in pbar:
        batch = batch.to(device, non_blocking=True)

        if TrainingConfig.USE_AMP:
            with torch.cuda.amp.autocast():
                pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
                loss = loss_fn(torch.squeeze(pred), batch.y.float())

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
            loss = loss_fn(torch.squeeze(pred), batch.y.float())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
        all_labels.append(batch.y.cpu().detach().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    # 计算训练集指标
    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    train_metrics = {
        "train_loss": running_loss / len(train_loader),
        "train_accuracy": accuracy_score(all_labels, all_preds),
        "train_f1": f1_score(all_labels, all_preds, zero_division=0)
    }

    return train_metrics


def test(model, test_loader, loss_fn, device):
    """测试模型"""
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device, non_blocking=True)

            if TrainingConfig.USE_AMP:
                with torch.cuda.amp.autocast():
                    pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
                    loss = loss_fn(torch.squeeze(pred), batch.y.float())
            else:
                pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
                loss = loss_fn(torch.squeeze(pred), batch.y.float())

            running_loss += loss.item()
            all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
            all_labels.append(batch.y.cpu().detach().numpy())

    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    # 计算测试集指标
    test_metrics = {
        "test_loss": running_loss / len(test_loader),
        "test_accuracy": accuracy_score(all_labels, all_preds),
        "test_f1": f1_score(all_labels, all_preds, zero_division=0)
    }

    try:
        test_metrics["test_roc_auc"] = roc_auc_score(all_labels, all_preds)
    except:
        test_metrics["test_roc_auc"] = 0.0

    return test_metrics


def get_objective_value(metrics):
    """获取优化目标值"""
    value = metrics[PruningConfig.PRUNING_METRIC]
    return -value if OptunaConfig.DIRECTION == "maximize" else value


def run_one_training(trial, device, train_dataset, test_dataset):
    """单次训练"""
    # 采样超参数
    params = {name: suggest_hyperparameter(trial, name, range_val)
              for name, range_val in HYPERPARAMETERS.items()}

    with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
        mlflow.set_tags({
            "trial_number": trial.number,
            "pruning_metric": PruningConfig.PRUNING_METRIC
        })
        mlflow.log_params(params)

        # 使用传入的数据集（已经加载好的）
        params["model_edge_dim"] = train_dataset[0].edge_attr.shape[1]

        train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True,
                                  num_workers=TrainingConfig.NUM_WORKERS, pin_memory=TrainingConfig.PIN_MEMORY,
                                  persistent_workers=TrainingConfig.PERSISTENT_WORKERS,
                                  prefetch_factor=TrainingConfig.PREFETCH_FACTOR)

        test_loader = DataLoader(test_dataset, batch_size=params["batch_size"], shuffle=False,
                                 num_workers=TrainingConfig.NUM_WORKERS, pin_memory=TrainingConfig.PIN_MEMORY,
                                 persistent_workers=TrainingConfig.PERSISTENT_WORKERS,
                                 prefetch_factor=TrainingConfig.PREFETCH_FACTOR)

        # 初始化模型
        model_params = {k: v for k, v in params.items() if k.startswith("model_")}
        model = GNN(feature_size=train_dataset[0].x.shape[1], model_params=model_params)
        model = model.to(device)

        # 训练配置
        scaler = torch.cuda.amp.GradScaler() if TrainingConfig.USE_AMP else None
        weight = torch.tensor([params["pos_weight"]], dtype=torch.float32).to(device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=params["learning_rate"],
                                    momentum=params["sgd_momentum"], weight_decay=params["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params["scheduler_gamma"])

        # 训练循环
        best_value = float('inf')
        best_epoch = 0
        early_stopping_counter = 0

        print(f"\n{'=' * 70}")
        print(f"Trial {trial.number} | Batch: {params['batch_size']} | LR: {params['learning_rate']:.4f}")
        print(f"{'=' * 70}")

        for epoch in range(TrainingConfig.MAX_EPOCHS):
            if early_stopping_counter > TrainingConfig.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

            # 训练
            train_metrics = train_one_epoch(trial.number, epoch, model, train_loader, optimizer, loss_fn, device,
                                            scaler)

            # 测试
            test_metrics = test(model, test_loader, loss_fn, device)

            # 合并指标
            all_metrics = {**train_metrics, **test_metrics}
            objective_value = get_objective_value(test_metrics)

            # 记录到MLflow
            for name, value in all_metrics.items():
                mlflow.log_metric(name, value, step=epoch)

            # 剪枝检查
            if PruningConfig.ENABLE_PRUNING and epoch % PruningConfig.PRUNING_INTERVAL == 0 and epoch > 0:
                trial.report(objective_value, epoch)
                if trial.should_prune():
                    print(f"[PRUNED] Trial {trial.number} at epoch {epoch}\n")
                    raise optuna.TrialPruned()

            # 打印进度
            if epoch % TrainingConfig.PRINT_EVERY == 0:
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {train_metrics['train_loss']:.4f} F1: {train_metrics['train_f1']:.4f} | "
                      f"Test Loss: {test_metrics['test_loss']:.4f} F1: {test_metrics['test_f1']:.4f} Acc: {test_metrics['test_accuracy']:.4f}")

            # 更新最佳
            if objective_value < best_value:
                best_value = objective_value
                best_epoch = epoch
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1

            scheduler.step()

        mlflow.log_metrics({"best_value": best_value, "best_epoch": best_epoch})

        print(f"{'=' * 70}")
        print(f"Trial {trial.number} Completed | Best: {best_value:.4f} @ epoch {best_epoch}")
        print(f"{'=' * 70}\n")

    return best_value


if __name__ == "__main__":
    device = setup_device()

    # 先加载数据集
    train_dataset, test_dataset = load_datasets()

    mlflow.set_tracking_uri(MLflowConfig.TRACKING_URI)
    
    # 处理被删除的实验
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    
    try:
        exp = client.get_experiment_by_name(MLflowConfig.EXPERIMENT_NAME)
        if exp and exp.lifecycle_stage == "deleted":
            print(f"Restoring deleted experiment: {MLflowConfig.EXPERIMENT_NAME}")
            client.restore_experiment(exp.experiment_id)
    except:
        pass
    
    mlflow.set_experiment(MLflowConfig.EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Optuna_HPO") as parent_run:
        mlflow.set_tags({
            "optimizer": "Optuna-TPE",
            "n_trials": OptunaConfig.NUM_TRIALS,
            "pruner": PruningConfig.PRUNER_TYPE if PruningConfig.ENABLE_PRUNING else "disabled"
        })

        study = optuna.create_study(
            study_name=MLflowConfig.EXPERIMENT_NAME,
            direction=OptunaConfig.DIRECTION,
            sampler=optuna.samplers.TPESampler(**OptunaConfig.TPE_SAMPLER),
            pruner=create_pruner()
        )

        # 优化
        study.optimize(
            lambda trial: run_one_training(trial, device, train_dataset, test_dataset),
            n_trials=OptunaConfig.NUM_TRIALS,
            show_progress_bar=False  # 保留此参数，禁用Optuna进度条避免干扰
        )

        # 输出结果
        print(f"\n{'=' * 70}")
        print("Optimization Completed!")
        print(f"{'=' * 70}")
        print(f"Best trial: {study.best_trial.number}")
        print(f"Best {PruningConfig.PRUNING_METRIC}: {study.best_value:.4f}")

        n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
        print(f"\nStatistics:")
        print(f"  Complete: {n_complete}")
        print(f"  Pruned: {n_pruned}")

        print(f"\nBest Hyperparameters:")
        for k, v in study.best_params.items():
            print(f"  {k}: {v}")
        print(f"{'=' * 70}")

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("final_best_value", study.best_value)