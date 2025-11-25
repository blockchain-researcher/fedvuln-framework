import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool
from .layers import ComplexEmbedding, ComplexTensorLayer
from .neural_ode import NeuralODE

class FedVulnModel(nn.Module):
    """
    FedVuln Model Architecture.
    Combines Tensor Network Layers and Neural ODE Head.
    """
    def __init__(self, in_channels: int = 1247, hidden_channels: int = 256, num_classes: int = 2, num_layers: int = 3):
        super().__init__()
        
        # 1. Complex Embedding
        self.embedding = ComplexEmbedding(in_channels, hidden_channels)
        
        # 2. Tensor Network Layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(ComplexTensorLayer(hidden_channels, hidden_channels))
            
        # 3. Neural ODE Head
        self.complex_to_real = nn.Linear(2 * hidden_channels, hidden_channels)
        self.ode = NeuralODE(hidden_channels)
        
        # 4. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, num_classes)
        )
        
    def forward(self, x, edge_index, batch=None):
        # x: [num_nodes, in_channels]
        
        # Embed
        x_real, x_imag = self.embedding(x)
        
        # Tensor Layers
        for layer in self.layers:
            x_real, x_imag = layer(x_real, x_imag, edge_index)
            x_real = F.relu(x_real)
            x_imag = F.relu(x_imag)
            
        # Fuse to Real
        x_cat = torch.cat([x_real, x_imag], dim=-1)
        h = self.complex_to_real(x_cat)
        
        # Neural ODE
        h_ode = self.ode(h, edge_index)
        
        # Graph Pooling
        if batch is None:
            graph_emb = h_ode.mean(dim=0, keepdim=True)
        else:
            graph_emb = global_mean_pool(h_ode, batch)
        
        # Classifier
        logits = self.classifier(graph_emb)
        
        return logits
