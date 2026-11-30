"""
char_cnn.py: character-level CNN for URLs (model 4). Training only.

The model is exported twice:
  char_cnn.pt    PyTorch weights (to retrain / fine-tune later)
  char_cnn.onnx  for the Flask app, run with onnxruntime (see
                 url_features.onnx_cnn_proba), so the app doesn't need PyTorch.
                 That also avoids a macOS crash when PyTorch and LightGBM are
                 loaded in the same process (they bundle clashing OpenMP libraries).
"""
import numpy as np
import torch
from torch import nn

from url_features import CNN_MAX_LEN, CNN_VOCAB_SIZE, encode_chars

encode = encode_chars


class CharCNN(nn.Module):
    def __init__(self, vocab_size=CNN_VOCAB_SIZE, emb_dim=32, n_filters=128,
                 kernel_sizes=(3, 4, 5, 6), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, k) for k in kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(n_filters * len(kernel_sizes), 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def forward(self, x):                                  # x: (batch, CNN_MAX_LEN) char ids
        e = self.embedding(x).transpose(1, 2)              # (batch, emb_dim, CNN_MAX_LEN)
        h = torch.cat([torch.relu(conv(e)).amax(dim=2) for conv in self.convs], dim=1)
        return self.head(self.dropout(h)).squeeze(1)       # logits; sigmoid -> P(phishing)


@torch.no_grad()
def predict_proba(model, urls, batch_size: int = 2048, device: str = "cpu") -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(urls), batch_size):
        x = torch.from_numpy(encode(urls[i:i + batch_size])).to(device)
        probs.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)


def save(model: CharCNN, path, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def export_onnx(model: CharCNN, path) -> None:
    model = model.to("cpu").eval()
    dummy = torch.zeros(1, CNN_MAX_LEN, dtype=torch.int64)
    torch.onnx.export(model, (dummy,), str(path), input_names=["chars"], output_names=["logits"],
                      dynamic_axes={"chars": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)


def load(path, device: str = "cpu") -> CharCNN:
    ckpt = torch.load(path, map_location=device)
    model = CharCNN(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
