import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import Dataset
import numpy as np
import os
from tqdm import tqdm
import deepchem as dc
from rdkit import Chem


class MoleculeDataset(Dataset):
    def __init__(self, root, filename, test=False, transform=None, pre_transform=None):
        self.test = test
        self.filename = filename
        self._cached_len = None
        self._existing_indices = None
        super(MoleculeDataset, self).__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self):
        return self.filename

    @property
    def processed_file_names(self):
        if self.test:
            return 'processed_test.flag'
        else:
            return 'processed_train.flag'

    def download(self):
        pass

    def process(self):
        self.data = pd.read_csv(self.raw_paths[0]).reset_index()
        featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

        processed_count = 0
        skipped_count = 0

        for index, row in tqdm(self.data.iterrows(), total=self.data.shape[0], desc="Processing"):
            try:
                mol = Chem.MolFromSmiles(row["smiles"])
                # RDKit将文本转换为化学分子对象
                if mol is None:
                    skipped_count += 1
                    continue
                f = featurizer._featurize(mol)
                # DeepChem提取分子的图结构特征
                if f is None:
                    skipped_count += 1
                    continue
                data = f.to_pyg_graph()
                # 转换为PyTorch Geometric的Data对象

                data.y = self._get_label(row["HIV_active"])
                data.smiles = row["smiles"]
                # 添加分类标签和保留原始SMILES
                if self.test:
                    torch.save(data,
                               os.path.join(self.processed_dir,
                                            f'data_test_{index}.pt'))
                else:
                    torch.save(data,
                               os.path.join(self.processed_dir,
                                            f'data_{index}.pt'))
                processed_count += 1
            except:
                skipped_count += 1
                continue

        flag_file = 'processed_test.flag' if self.test else 'processed_train.flag'
        with open(os.path.join(self.processed_dir, flag_file), 'w') as f:
            f.write(f'Processed: {processed_count}, Skipped: {skipped_count}')

        print(f"\nDone! Processed: {processed_count}, Skipped: {skipped_count}")

    def _get_label(self, label):
        label = np.asarray([label])
        return torch.tensor(label, dtype=torch.int64)

    def _build_index_cache(self):
        """构建文件索引缓存（只执行一次）"""
        if self._existing_indices is not None:
            return

        if not hasattr(self, 'data') or self.data is None:
            self.data = pd.read_csv(self.raw_paths[0]).reset_index()

        print(f"Building index cache for {'test' if self.test else 'train'} dataset...")

        self._existing_indices = []

        # 直接循环，不使用 tqdm
        for i in range(self.data.shape[0]):
            if self.test:
                filepath = os.path.join(self.processed_dir, f'data_test_{i}.pt')
            else:
                filepath = os.path.join(self.processed_dir, f'data_{i}.pt')
            if os.path.exists(filepath):
                self._existing_indices.append(i)

        self._cached_len = len(self._existing_indices)
        print(f"✓ Found {self._cached_len} valid files")

    def len(self):
        if self._cached_len is None:
            self._build_index_cache()
        return self._cached_len

    def get(self, idx):
        if self._existing_indices is None:
            self._build_index_cache()

        if idx >= len(self._existing_indices):
            raise IndexError(f"Index {idx} out of range")

        actual_idx = self._existing_indices[idx]

        if self.test:
            data = torch.load(os.path.join(self.processed_dir,
                                           f'data_test_{actual_idx}.pt'),
                              weights_only=False)
        else:
            data = torch.load(os.path.join(self.processed_dir,
                                           f'data_{actual_idx}.pt'),
                              weights_only=False)
        return data