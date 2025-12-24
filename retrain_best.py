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

import torch
from torch_geometric.data import DataLoader
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm
from dataset_featurizer import MoleculeDataset
from model import GNN
import mlflow
import mlflow.pytorch
from config_optuna import SIGNATURE, TrainingConfig, MLflowConfig, DataConfig


# 训练函数定义（放在顶层）
def train_one_epoch(epoch, model, train_loader, optimizer, loss_fn, device, scaler):
    all_preds = []
    all_labels = []
    running_loss = 0.0
    step = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch:3d}", ncols=80, leave=True):
        batch = batch.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
            loss = loss_fn(torch.squeeze(pred), batch.y.float())

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        step += 1
        all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
        all_labels.append(batch.y.cpu().detach().numpy())

    return running_loss / step


def test(epoch, model, test_loader, loss_fn, device):
    all_preds = []
    all_labels = []
    running_loss = 0.0
    step = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device, non_blocking=True)

            with torch.cuda.amp.autocast():
                pred = model(batch.x.float(), batch.edge_attr.float(), batch.edge_index, batch.batch)
                loss = loss_fn(torch.squeeze(pred), batch.y.float())

            running_loss += loss.item()
            step += 1
            all_preds.append(np.rint(torch.sigmoid(pred).cpu().detach().numpy()))
            all_labels.append(batch.y.cpu().detach().numpy())

    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    acc = accuracy_score(all_labels, all_preds)
    print(f"  Test Accuracy: {acc:.4f}")

    return running_loss / step


# ← 关键：所有主要代码放在这里
if __name__ == '__main__':
    # 设置 MLflow
    mlflow.set_tracking_uri(MLflowConfig.TRACKING_URI)
    mlflow.set_experiment(MLflowConfig.EXPERIMENT_NAME)

    # 从 MLflow 获取最佳运行的参数
    client = mlflow.tracking.MlflowClient()

    best_run_id = "f2e185076fe14e7fbd2a524e036f0a3d"
    run = client.get_run(best_run_id)

    # 提取参数
    params = {}
    for key, value in run.data.params.items():
        try:
            if '.' in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except:
            params[key] = value

    print("=" * 70)
    print("使用最佳参数重新训练并保存模型")
    print("=" * 70)
    print(f"\n原始运行 ID: {best_run_id}")
    print(f"Best Loss: {run.data.metrics.get('best_loss'):.4f}")
    print(f"\n使用参数:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    # 设备配置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 开始训练
    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)

    with mlflow.start_run(run_name="best_model_retrain"):
        mlflow.set_tags({
            "model_type": "GNN",
            "framework": "PyTorch Geometric",
            "retrain_from": best_run_id
        })

        mlflow.log_params(params)

        # 加载数据
        print("\n1. 加载数据...")
        train_dataset = MoleculeDataset(root=DataConfig.DATA_ROOT, filename=DataConfig.TRAIN_FILE)
        test_dataset = MoleculeDataset(root=DataConfig.DATA_ROOT, filename=DataConfig.TEST_FILE, test=True)
        params["model_edge_dim"] = train_dataset[0].edge_attr.shape[1]

        train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True,
                                  num_workers=TrainingConfig.NUM_WORKERS, 
                                  pin_memory=TrainingConfig.PIN_MEMORY, 
                                  persistent_workers=TrainingConfig.PERSISTENT_WORKERS, 
                                  prefetch_factor=TrainingConfig.PREFETCH_FACTOR)
        test_loader = DataLoader(test_dataset, batch_size=params["batch_size"], shuffle=False,
                                 num_workers=TrainingConfig.NUM_WORKERS, 
                                 pin_memory=TrainingConfig.PIN_MEMORY, 
                                 persistent_workers=TrainingConfig.PERSISTENT_WORKERS, 
                                 prefetch_factor=TrainingConfig.PREFETCH_FACTOR)

        print(f"   训练集: {len(train_dataset)} 样本")
        print(f"   测试集: {len(test_dataset)} 样本")

        # 初始化模型
        print("\n2. 初始化模型...")
        model_params = {k: v for k, v in params.items() if k.startswith("model_")}
        model = GNN(feature_size=train_dataset[0].x.shape[1], model_params=model_params)
        model = model.to(device)

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   模型参数量: {num_params:,}")

        # 训练设置
        scaler = torch.cuda.amp.GradScaler()
        weight = torch.tensor([params["pos_weight"]], dtype=torch.float32).to(device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=params["learning_rate"],
                                    momentum=params["sgd_momentum"], weight_decay=params["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params["scheduler_gamma"])

        # 训练循环
        print("\n3. 开始训练...")
        best_loss = float('inf')
        best_epoch = 0
        early_stopping_counter = 0

        for epoch in range(TrainingConfig.MAX_EPOCHS):
            if early_stopping_counter > TrainingConfig.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}")
                break

            model.train()
            train_loss = train_one_epoch(epoch, model, train_loader, optimizer, loss_fn, device, scaler)

            mlflow.log_metric("train_loss", train_loss, step=epoch)

            # 每5个epoch测试一次
            if epoch % 5 == 0:
                model.eval()
                test_loss = test(epoch, model, test_loader, loss_fn, device)
                print(f"Epoch {epoch:3d} | Train: {train_loss:.4f} | Test: {test_loss:.4f}")

                mlflow.log_metric("test_loss", test_loss, step=epoch)

                # 保存最佳模型
                if test_loss < best_loss:
                    best_loss = test_loss
                    best_epoch = epoch
                    early_stopping_counter = 0

                    # 保存模型并直接注册
                    mlflow.pytorch.log_model(
                        model,
                        artifact_path="model",
                        signature=SIGNATURE,
                        registered_model_name="GraphTransformer"
                    )
                    print(f"  ✓ 最佳模型已保存并注册 (Epoch {epoch})")
                else:
                    early_stopping_counter += 1

            scheduler.step()

        # 记录最终结果
        mlflow.log_metrics({
            "best_loss": best_loss,
            "best_epoch": best_epoch
        })

        print(f"\n{'=' * 70}")
        print(f"训练完成！")
        print(f"{'=' * 70}")
        print(f"最佳测试损失: {best_loss:.4f} (Epoch {best_epoch})")
        print(f"模型已自动注册到 MLflow Model Registry")
        print(f"模型名称: GraphTransformer")
        print(f"\n可以直接使用 Streamlit 应用了！")