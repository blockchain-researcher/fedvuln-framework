import torch
from torch_geometric.data import Dataset, Data
import os
import glob
import pandas as pd
from typing import List, Optional, Callable
from .features import FeatureExtractor

class SmartContractDataset(Dataset):
    """
    Dataset class for smart contracts.
    Supports SolidiFI, SmartBugs, and Ethereum-mainnet formats.
    """
    
    def __init__(self, root: str, raw_dir: Optional[str] = None, 
                 transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None):
        self.feature_extractor = FeatureExtractor()
        self.labels_df = None
        self._raw_dir = raw_dir
        super().__init__(root, transform, pre_transform)

    @property
    def raw_dir(self) -> str:
        if self._raw_dir is not None:
            return self._raw_dir
        return super().raw_dir
    
    @property
    def raw_file_names(self) -> List[str]:
        return glob.glob(os.path.join(self.raw_dir, "*.sol"))

    @property
    def processed_file_names(self) -> List[str]:
        return [f"data_{i}.pt" for i in range(len(self.raw_file_names))]

    def process(self):
        labels_path = os.path.join(self.raw_dir, 'labels.csv')
        if os.path.exists(labels_path):
            self.labels_df = pd.read_csv(labels_path)
        
        idx = 0
        for raw_path in self.raw_file_names:
            bytecode_path = raw_path.replace(".sol", ".bin")
            if not os.path.exists(bytecode_path):
                bytecode_path = None
                
            x, edge_index, tier = self.feature_extractor.extract(raw_path, bytecode_path)
            y = self._get_label(raw_path)
            
            data = Data(x=x, edge_index=edge_index, y=y, tier=tier)
            
            if self.pre_filter is not None and not self.pre_filter(data):
                continue

            if self.pre_transform is not None:
                data = self.pre_transform(data)

            torch.save(data, os.path.join(self.processed_dir, f'data_{idx}.pt'))
            idx += 1

    def _get_label(self, raw_path: str) -> torch.Tensor:
        """
        Retrieve label for the contract from labels.csv.
        """
        if self.labels_df is not None:
            filename = os.path.basename(raw_path)
            row = self.labels_df[self.labels_df['contract'] == filename]
            if not row.empty:
                label = int(row.iloc[0]['label'])
                return torch.tensor([label], dtype=torch.long)
        return torch.tensor([0], dtype=torch.long)

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(os.path.join(self.processed_dir, f'data_{idx}.pt'), weights_only=False)
        return data
