"""The two neural RUL models (PyTorch). Both map a window (L cycles x F features) to one RUL value.

LSTMRegressor        : LSTM baseline, uses the hidden state of the last cycle.
CNNBiLSTMAttention   : Conv1d feature extractor -> BiLSTM -> attention pooling -> dense layers.

The BiLSTM runs backwards only INSIDE the observed window, so it never sees cycles after
the prediction time (Step 5, 5.4.3). The attention here is a simple additive attention
pooling over time steps - a simplification of the temporal self-attention in the literature.
"""
import torch
from torch import nn


class LSTMRegressor(nn.Module):
    def __init__(self, n_features, hidden=96):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # x: (batch, L, F)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # last time step -> RUL


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, n_features, conv_channels=32, hidden=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_features, conv_channels, kernel_size=3, padding=1), nn.ReLU())
        self.bilstm = nn.LSTM(conv_channels, hidden, batch_first=True, bidirectional=True)
        self.attention_score = nn.Linear(2 * hidden, 1)       # one score per time step
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # x: (batch, L, F)
        features = self.conv(x.transpose(1, 2)).transpose(1, 2)   # (batch, L, channels)
        out, _ = self.bilstm(features)                            # (batch, L, 2*hidden)
        weights = torch.softmax(self.attention_score(out), dim=1) # (batch, L, 1), sums to 1 over time
        context = (weights * out).sum(dim=1)                      # weighted sum over time
        return self.head(context).squeeze(-1)


MODEL_CLASSES = {"lstm": LSTMRegressor, "cnn_bilstm_att": CNNBiLSTMAttention}
