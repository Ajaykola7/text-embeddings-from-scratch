"""A transformer that turns a passage into one vector, trained so that the two halves of a story get close vectors.

Training is by contrast (InfoNCE; Oord et al., 2018): in a batch of story halves, each first half must pick its own
second half from all the second halves in the batch, and the other way round. With `nested` sizes the same must
hold for the first 32, 64, ... numbers of the vector on their own (Matryoshka representation learning; Kusupati et
al., 2022), so that the vector can be cut short later.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import LENGTH, PAD


class Encoder(nn.Module):
    def __init__(self, vocabulary, width=192, layers=3, heads=4, length=LENGTH):
        super().__init__()
        self.settings = {"vocabulary": vocabulary, "width": width, "layers": layers, "heads": heads, "length": length}
        self.words = nn.Embedding(vocabulary, width, padding_idx=PAD)
        self.places = nn.Parameter(0.02 * torch.randn(length, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        """One vector per row: the mean of the output over the words that are there, not yet scaled to length 1."""
        real = tokens != PAD
        x = self.norm(self.layers(self.words(tokens) + self.places[:tokens.shape[1]], src_key_padding_mask=~real))
        return (x * real[:, :, None]).sum(1) / real.sum(1, keepdim=True).clamp(min=1)


class Embedder(nn.Module):
    def __init__(self, vocabulary, temperature=0.05, nested=(), **sizes):
        super().__init__()
        self.encoder = Encoder(vocabulary, **sizes)
        self.sharpness = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.nested = tuple(nested)

    def embed(self, tokens, size=None):
        """Vectors of length 1; with `size`, only the first `size` numbers of each, scaled to length 1 again."""
        out = self.encoder(tokens)
        return F.normalize(out if size is None else out[:, :size], dim=1)

    def contrast(self, first, second):
        scale = self.sharpness.exp().clamp(max=100.0)
        own = torch.arange(len(first), device=first.device)
        table = scale * F.normalize(first, dim=1) @ F.normalize(second, dim=1).T
        return 0.5 * (F.cross_entropy(table, own) + F.cross_entropy(table.T, own))

    def loss(self, first_tokens, second_tokens):
        first, second = self.encoder(first_tokens), self.encoder(second_tokens)
        sizes = self.nested or (first.shape[1],)
        return sum(self.contrast(first[:, :size], second[:, :size]) for size in sizes) / len(sizes)


def save(model, path, **extra):
    torch.save({"state": model.state_dict(), "settings": model.encoder.settings, "nested": list(model.nested), **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    settings = dict(stored["settings"])
    model = Embedder(settings.pop("vocabulary"), nested=stored["nested"], **settings)
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
