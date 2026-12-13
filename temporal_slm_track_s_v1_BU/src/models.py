"""Neural sequence classifiers. All take frozen message embeddings via a lookup table.

- LogRobustNet : BiLSTM + attention over semantic event vectors (LogRobust architecture,
                 Zhang et al. FSE'19) with MiniLM vectors instead of FastText+TF-IDF.
- LogFormerNet : Transformer encoder over semantic event vectors (LogFormer-style encoder,
                 Guo et al. AAAI'24) trained directly on the target system (no cross-system
                 pre-training / adapters).
- OursNet      : Transformer over compressed event runs (MiniLM vector + repeat count + time gap),
                 CLS token fused with window-level features, and a per-event head trained with
                 event-level labels when the dataset has them. Window score = max event probability.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FrozenLookup(nn.Module):
    def __init__(self, emb):
        super().__init__()
        table = torch.zeros(emb.shape[0] + 1, emb.shape[1])
        table[1:] = torch.as_tensor(emb)
        self.register_buffer("table", table)  # index 0 = padding

    def forward(self, codes):
        return self.table[codes]


class LogRobustNet(nn.Module):
    def __init__(self, emb, hidden=128, layers=2, dropout=0.1, **_):
        super().__init__()
        self.lookup = FrozenLookup(emb)
        self.lstm = nn.LSTM(emb.shape[1], hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, codes, num, mask, win=None):
        x = self.lookup(codes)
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=codes.shape[1])
        a = self.att(torch.tanh(h)).squeeze(-1).masked_fill(~mask, -1e4)
        ctx = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return self.out(ctx).squeeze(-1)


class _Encoder(nn.Module):
    def __init__(self, d_model, layers, heads, dropout, max_len):
        super().__init__()
        self.pos = nn.Embedding(max_len + 1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        pos = torch.arange(x.shape[1], device=x.device)
        return self.norm(self.enc(x + self.pos(pos)[None], src_key_padding_mask=~mask))


class LogFormerNet(nn.Module):
    def __init__(self, emb, max_len, d_model=128, layers=2, heads=4, dropout=0.1, **_):
        super().__init__()
        self.lookup = FrozenLookup(emb)
        self.proj = nn.Linear(emb.shape[1], d_model)
        self.enc = _Encoder(d_model, layers, heads, dropout, max_len)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, codes, num, mask, win=None):
        h = self.enc(self.proj(self.lookup(codes)), mask)
        m = mask.unsqueeze(-1).float()
        return self.out((h * m).sum(1) / m.sum(1).clamp(min=1)).squeeze(-1)


class OursNet(nn.Module):
    def __init__(self, emb, max_len, n_win, d_model=192, layers=3, heads=6, dropout=0.1, **_):
        super().__init__()
        self.lookup = FrozenLookup(emb)
        self.proj = nn.Linear(emb.shape[1], d_model)
        self.num_proj = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.enc = _Encoder(d_model, layers, heads, dropout, max_len + 1)
        self.win = nn.Sequential(nn.LayerNorm(n_win), nn.Linear(n_win, d_model), nn.GELU())
        self.out = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model, 1))
        # per-event head: "is THIS event anomalous", trained with event labels when they exist
        self.ev_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.last_event_logits = None

    def forward(self, codes, num, mask, win):
        x = self.proj(self.lookup(codes)) + self.num_proj(num)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1)
        m = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        h = self.enc(x, m)
        mf = mask.unsqueeze(-1).float()
        mean = (h[:, 1:] * mf).sum(1) / mf.sum(1).clamp(min=1)
        self.last_event_logits = self.ev_head(h[:, 1:]).squeeze(-1)
        return self.out(torch.cat([h[:, 0], mean, self.win(win)], 1)).squeeze(-1)


def build(name, emb, cfg, max_len, n_win):
    if name == "logrobust":
        return LogRobustNet(emb, **cfg)
    if name == "logformer":
        return LogFormerNet(emb, max_len, **cfg)
    if name.startswith("ours"):
        return OursNet(emb, max_len, n_win, **cfg)
    raise ValueError(name)
