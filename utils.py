from rdkit import Chem
from rdkit.Chem.Draw import MolToImage
import mlflow
import deepchem as dc
import torch
import os

mlflow.set_tracking_uri("http://localhost:5000")
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
os.environ['no_proxy'] = 'localhost,127.0.0.1'


def smiles_to_mol(smiles_string):
    """Loads a rdkit molecule object from a given smiles string."""
    return Chem.MolFromSmiles(smiles_string)


def mol_file_to_mol(mol_file):
    """Checks if the given mol file is valid."""
    return Chem.MolFromMolFile(mol_file)


def draw_molecule(mol):
    """Draws a molecule in SVG format."""
    return MolToImage(mol)


def mol_to_tensor_graph(mol):
    """Convert molecule to a graph representation."""
    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    f = featurizer.featurize(Chem.MolToSmiles(mol))
    data = f[0].to_pyg_graph()
    data["batch_index"] = torch.zeros_like(data["x"][:, 0])
    return data


# 模型缓存类
class _ModelCache:
    model = None
    device = None
    loaded_version = None


def get_model_predictions(payload, model_name="GraphTransformer", model_version=None):
    """加载并使用 PyTorch 模型进行预测（带缓存）"""

    # 只在第一次加载模型
    if _ModelCache.model is None:
        from model import GNN

        client = mlflow.tracking.MlflowClient()

        # 获取模型版本
        if model_version is None:
            model_versions = client.search_model_versions(f"name='{model_name}'")
            if not model_versions:
                raise ValueError(f"Model '{model_name}' not found")
            model_version = max(model_versions, key=lambda x: int(x.version)).version

        model_version_obj = client.get_model_version(model_name, model_version)
        run_id = model_version_obj.run_id

        # 设置设备
        _ModelCache.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 加载模型
        artifact_path = client.download_artifacts(run_id, "model/data/model.pth")
        _ModelCache.model = torch.load(artifact_path, map_location=_ModelCache.device, weights_only=False)
        _ModelCache.model.eval()
        _ModelCache.loaded_version = model_version

        print(f"✓ Model loaded: {model_name} v{model_version}")

    # 预测
    x = payload["x"].to(_ModelCache.device).float()
    edge_attr = payload["edge_attr"].to(_ModelCache.device).float()
    edge_index = payload["edge_index"].to(_ModelCache.device).long()
    batch = payload["batch_index"].to(_ModelCache.device).long()

    with torch.no_grad():
        logits = _ModelCache.model(x, edge_attr, edge_index, batch)

    probability = torch.sigmoid(logits).cpu().item()
    prediction = int(round(probability))

    return prediction