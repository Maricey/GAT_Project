import numpy as np
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, TensorSpec

# 所有参数都有3个选项（Mango要求相同长度）
HYPERPARAMETERS = {
    "batch_size": [128, 256, 512],  # 5个
    "learning_rate": [0.01, 0.01, 0.01],  # 5个
    "weight_decay": [0.00001, 0.00005, 0.0001],  # 5个
    "sgd_momentum": [0.5, 0.7, 0.8],  # 5个
    "scheduler_gamma": [0.5, 0.7, 0.8],  # 5个
    "pos_weight": [1.3, 1.4, 1.5],  # 5个
    "model_embedding_size": [64, 128, 256],  # 5个
    "model_attention_heads": [1, 2, 3],  # 5个
    "model_layers": [2, 3, 4],  # 5个
    "model_dropout_rate": [0.1, 0.2, 0.3],  # 5个
    "model_top_k_ratio": [0.3, 0.4, 0.5],  # 5个
    "model_top_k_every_n": [1, 2, 3],  # 5个
    "model_dense_neurons": [64, 128, 256]  # 5个
}

BEST_PARAMETERS = {
    "batch_size": 128,
    "learning_rate": 0.01,
    "weight_decay": 0.0001,
    "sgd_momentum": 0.8,
    "scheduler_gamma": 0.8,
    "pos_weight": 1.3,
    "model_embedding_size": 64,
    "model_attention_heads": 3,
    "model_layers": 4,
    "model_dropout_rate": 0.2,
    "model_top_k_ratio": 0.5,
    "model_top_k_every_n": 1,
    "model_dense_neurons": 256
}

input_schema = Schema([
    TensorSpec(np.dtype(np.float32), (-1, 30), name="x"),
    TensorSpec(np.dtype(np.float32), (-1, 11), name="edge_attr"),
    TensorSpec(np.dtype(np.int32), (2, -1), name="edge_index"),
    TensorSpec(np.dtype(np.int32), (-1, 1), name="batch_index")
])

output_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 1))])

SIGNATURE = ModelSignature(inputs=input_schema, outputs=output_schema)