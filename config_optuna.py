"""
统一配置文件
包含所有训练、优化、剪枝、数据、MLflow相关配置
"""

import numpy as np
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, TensorSpec

# ==================== 超参数搜索空间 ====================

# 类别参数：列表 [值1, 值2, 值3]
# 连续参数：元组 (最小值, 最大值)
HYPERPARAMETERS = {
    # 训练超参数
    "batch_size": [128, 256, 512],
    "learning_rate": (0.001, 0.1),
    "weight_decay": (0.00001, 0.0001),
    "sgd_momentum": (0.5, 0.8),
    "scheduler_gamma": (0.5, 0.8),
    "pos_weight": (1.3, 1.5),

    # 模型超参数
    "model_embedding_size": [64, 128, 256],
    "model_attention_heads": [1, 2, 3],
    "model_layers": [2, 3, 4],
    "model_dropout_rate": (0.1, 0.3),
    "model_top_k_ratio": (0.3, 0.5),
    "model_top_k_every_n": [1, 2, 3],
    "model_dense_neurons": [64, 128, 256]
}


# ==================== 训练配置 ====================

class TrainingConfig:
    MAX_EPOCHS = 300
    EARLY_STOPPING_PATIENCE = 10

    # 数据加载
    NUM_WORKERS = 2
    PREFETCH_FACTOR = 2
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True

    # 性能优化
    USE_AMP = True  # 自动混合精度

    # 日志频率
    PRINT_EVERY = 10  # 每10个epoch打印一次


# ==================== 剪枝配置 ====================

class PruningConfig:
    # 是否启用剪枝
    ENABLE_PRUNING = True

    # 剪枝策略: "median", "percentile", "hyperband", "none"
    PRUNER_TYPE = "median"

    # 剪枝评估指标: "test_loss", "test_f1", "test_accuracy", "test_roc_auc"
    PRUNING_METRIC = "test_loss"

    # 剪枝检查频率（每N个epoch检查一次）
    PRUNING_INTERVAL = 20

    # MedianPruner 参数
    MEDIAN_PRUNER = {
        "n_startup_trials": 15,
        "n_warmup_steps": 40,
        "interval_steps": 20
    }

    # PercentilePruner 参数
    PERCENTILE_PRUNER = {
        "percentile": 25.0,
        "n_startup_trials": 20,
        "n_warmup_steps": 50
    }

    # HyperbandPruner 参数
    HYPERBAND_PRUNER = {
        "min_resource": 20,
        "max_resource": 300,
        "reduction_factor": 3
    }


# ==================== Optuna配置 ====================

class OptunaConfig:
    NUM_TRIALS = 100
    DIRECTION = "minimize"

    # TPE Sampler 参数
    TPE_SAMPLER = {
        "seed": 42,
        "n_startup_trials": 15,
        "n_ei_candidates": 24,
        "multivariate": True
    }

    N_JOBS = 1
    TIMEOUT = None


# ==================== MLflow配置 ====================

class MLflowConfig:
    TRACKING_URI = "http://localhost:5000"
    EXPERIMENT_NAME = "GNN-HIV-Optuna-v3"


# ==================== 数据配置 ====================

class DataConfig:
    DATA_ROOT = "data/"
    TRAIN_FILE = "HIV_train_oversampled.csv"
    TEST_FILE = "HIV_test.csv"


# ==================== MLflow模型签名 ====================

input_schema = Schema([
    TensorSpec(np.dtype(np.float32), (-1, 30), name="x"),
    TensorSpec(np.dtype(np.float32), (-1, 11), name="edge_attr"),
    TensorSpec(np.dtype(np.int32), (2, -1), name="edge_index"),
    TensorSpec(np.dtype(np.int32), (-1, 1), name="batch_index")
])

output_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 1))])

SIGNATURE = ModelSignature(inputs=input_schema, outputs=output_schema)


# ==================== 工具函数 ====================

def is_categorical_param(param_name):
    """判断是否为类别参数"""
    return isinstance(HYPERPARAMETERS[param_name], list)


def is_continuous_param(param_name):
    """判断是否为连续参数"""
    return isinstance(HYPERPARAMETERS[param_name], tuple)


def print_config():
    """打印配置信息"""
    print("\n" + "=" * 70)
    print("配置信息")
    print("=" * 70)

    print("\n[训练配置]")
    print(f"  最大轮数: {TrainingConfig.MAX_EPOCHS}")
    print(f"  Early Stopping: {TrainingConfig.EARLY_STOPPING_PATIENCE} epochs")
    print(f"  混合精度: {TrainingConfig.USE_AMP}")

    print("\n[剪枝配置]")
    print(f"  启用: {PruningConfig.ENABLE_PRUNING}")
    if PruningConfig.ENABLE_PRUNING:
        print(f"  策略: {PruningConfig.PRUNER_TYPE}")
        print(f"  指标: {PruningConfig.PRUNING_METRIC}")
        print(f"  频率: 每 {PruningConfig.PRUNING_INTERVAL} epoch")

    print("\n[Optuna配置]")
    print(f"  试验次数: {OptunaConfig.NUM_TRIALS}")
    print(f"  优化方向: {OptunaConfig.DIRECTION}")

    print("\n[MLflow配置]")
    print(f"  URI: {MLflowConfig.TRACKING_URI}")
    print(f"  实验: {MLflowConfig.EXPERIMENT_NAME}")

    print("=" * 70 + "\n")