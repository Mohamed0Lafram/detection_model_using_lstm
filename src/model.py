"""LSTM classifier over pose + visual feature sequences."""
import torch
from torch import nn

from config import CLASSES, N_KPTS


class BehaviorLSTM(nn.Module):
    def __init__(self, vis_dim, hidden=128, layers=2, dropout=0.3, n_classes=len(CLASSES)):
        super().__init__()
        self.vis = nn.Sequential(nn.Linear(vis_dim, 64), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(N_KPTS * 3 + 64, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, pose, vis):          # [B,T,51], [B,T,vis_dim]
        out, _ = self.lstm(torch.cat([pose, self.vis(vis)], dim=-1))
        return self.head(out[:, -1])
