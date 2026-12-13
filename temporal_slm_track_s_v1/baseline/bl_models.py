"""Baseline architectures, ported to PyTorch from the paper / official code (see README.md)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn


# ----------------------------------------------------------------------------- DeepLog (CCS'17)
class DeepLog(nn.Module):
    """Stacked LSTM over the one-hot keys of the last h events -> softmax over the next key."""

    def __init__(self, n_keys: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.n_in = n_keys + 2            # 0 = padding, 1..K = TRAIN keys, K+1 = unseen key
        self.lstm = nn.LSTM(self.n_in, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, n_keys)   # next key among the K TRAIN keys

    def forward(self, hist):              # hist: (B, h) key ids
        x = Fn.one_hot(hist, self.n_in).float()
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


# ----------------------------------------------------------------------------- LogRobust (FSE'19)
class LogRobust(nn.Module):
    """Attention-based Bi-LSTM on semantic vectors: a_t = tanh(w . h_t); pred = softmax(W sum_t a_t h_t)."""

    def __init__(self, emb: torch.Tensor, hidden: int = 128, layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.register_buffer("emb", torch.cat([torch.zeros(1, emb.shape[1]), emb], 0))  # 0 = padding
        self.lstm = nn.LSTM(emb.shape[1], hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, codes):             # (B, L)
        mask = codes > 0
        h, _ = self.lstm(self.emb[codes])
        a = torch.tanh(self.att(h)).squeeze(-1) * mask
        return self.out((a.unsqueeze(-1) * h).sum(1))


# ----------------------------------------------------------------------------- NeuralLog (ASE'21)
def sinusoid(max_len: int, d: int) -> torch.Tensor:
    pos = torch.arange(max_len).unsqueeze(1).float()
    i = torch.arange(d).unsqueeze(0).float()
    ang = pos / torch.pow(10000, (2 * (i // 2)) / d)
    ang[:, 0::2] = torch.sin(ang[:, 0::2])
    ang[:, 1::2] = torch.cos(ang[:, 1::2])
    return ang


class KerasMHA(nn.Module):
    """keras.layers.MultiHeadAttention(num_heads, key_dim=embed_dim): every head has size embed_dim."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.k = heads, d
        self.q = nn.Linear(d, heads * d)
        self.kk = nn.Linear(d, heads * d)
        self.v = nn.Linear(d, heads * d)
        self.o = nn.Linear(heads * d, d)

    def forward(self, x):
        B, L, _ = x.shape
        sh = lambda t: t.view(B, L, self.h, self.k).transpose(1, 2)  # noqa: E731
        y = Fn.scaled_dot_product_attention(sh(self.q(x)), sh(self.kk(x)), sh(self.v(x)))
        return self.o(y.transpose(1, 2).reshape(B, L, self.h * self.k))


class NeuralLog(nn.Module):
    """neurallog/models/transformers.py: PositionEmbedding -> 1 TransformerBlock -> GAP -> Dense(32) -> Dense(2)."""

    def __init__(self, emb: torch.Tensor, max_len: int, num_heads: int = 12, ff_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        d = emb.shape[1]
        self.register_buffer("emb", torch.cat([torch.zeros(1, d), emb], 0))   # padding = zero vector (as original)
        self.register_buffer("pe", sinusoid(1024, d))
        self.att = KerasMHA(d, num_heads)
        self.ffn = nn.Sequential(nn.Linear(d, ff_dim), nn.ReLU(), nn.Linear(ff_dim, d))
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.do1, self.do2, self.do3, self.do4 = (nn.Dropout(0.1), nn.Dropout(0.1), nn.Dropout(dropout), nn.Dropout(dropout))
        self.fc1, self.fc2 = nn.Linear(d, 32), nn.Linear(32, 2)

    def forward(self, codes):             # (B, max_len), left padded
        x = self.emb[codes] + self.pe[: codes.shape[1]]
        x = self.ln1(x + self.do1(self.att(x)))
        x = self.ln2(x + self.do2(self.ffn(x)))
        x = self.do3(x.mean(1))           # GlobalAveragePooling1D (no mask, as in the original)
        return self.fc2(self.do4(Fn.relu(self.fc1(x))))


# ----------------------------------------------------------------------------- LogFormer (AAAI'24)
class Adapter(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x):
        return x + self.linear2(Fn.gelu(self.linear1(x)))


class AdapterLayer(nn.Module):
    """model.TransformerEncoderLayer (adapter mode); parameter names match nn.TransformerEncoderLayer."""

    def __init__(self, d, nhead, adapter_size=64, dim_feedforward=3072, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.dropout1, self.dropout, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.adapter1, self.adapter2 = Adapter(d, adapter_size), Adapter(d, adapter_size)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.linear1, self.linear2 = nn.Linear(d, dim_feedforward), nn.Linear(dim_feedforward, d)

    def forward(self, src):
        s2 = self.adapter1(self.dropout1(self.self_attn(src, src, src)[0]))
        src = self.norm1(src + s2)
        s2 = self.adapter2(self.dropout2(self.linear2(self.dropout(Fn.gelu(self.linear1(src))))))
        return self.norm2(src + s2)

    def activate_adapter(self):
        for layer in (self.adapter1, self.adapter2, self.norm1, self.norm2):
            for p in layer.parameters():
                p.requires_grad = True


class LogFormer(nn.Module):
    """model.Model: sinusoidal PE (dropout 0.1) -> TransformerEncoder -> flatten -> Linear(dim*window, 2)."""

    def __init__(self, emb: torch.Tensor, mode: str, window_size: int, num_layers=1, adapter_size=64, nhead=8,
                 dim_feedforward=3072, dropout=0.1):
        super().__init__()
        d = emb.shape[1]
        self.register_buffer("emb", torch.cat([torch.zeros(1, d), emb], 0))
        pe = torch.zeros(5000, d)
        pos = torch.arange(5000).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.pe_drop = nn.Dropout(0.1)
        if mode == "adapter":
            layers = [AdapterLayer(d, nhead, adapter_size, dim_feedforward, dropout) for _ in range(num_layers)]
        else:
            layers = [nn.TransformerEncoderLayer(d, nhead, dim_feedforward, dropout, batch_first=True)
                      for _ in range(num_layers)]
        self.trans_encder = nn.ModuleList(layers)
        self.fc1 = nn.Linear(d * window_size, 2)

    def swap_embeddings(self, emb: torch.Tensor):
        self.emb = torch.cat([torch.zeros(1, emb.shape[1]), emb], 0).to(self.fc1.weight.device)

    def forward(self, codes):             # (B, window_size), right padded with zero vectors (as original)
        x = self.pe_drop(self.emb[codes] + self.pe[:, : codes.shape[1]])
        for layer in self.trans_encder:
            x = layer(x)
        return self.fc1(x.reshape(x.shape[0], -1))

    def train_adapter(self):
        for p in self.parameters():
            p.requires_grad = False
        for layer in self.trans_encder:
            layer.activate_adapter()
        for p in self.fc1.parameters():
            p.requires_grad = True
