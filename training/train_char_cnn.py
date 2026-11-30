"""
Model 4: character-level CNN (PyTorch).

Each character becomes a small learned vector. Convolutions of width 3-6 slide
over the URL and pick up patterns on their own, with no hand-made features.
Keeps the epoch with the best validation ROC-AUC. Use a GPU (Colab: Runtime →
Change runtime type → T4 GPU); on CPU it works, but slowly.

    python train_char_cnn.py [--epochs 4] [--batch-size 512]
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import char_cnn
from common import ARTIFACTS_DIR, EVAL_SPLITS, SANITY_URLS, SEED, Timer, load_splits, save_predictions

NAME = "char_cnn"
CONFIG = dict(emb_dim=32, n_filters=128, kernel_sizes=[3, 4, 5, 6], dropout=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "" if device == "cuda" else "(slow: use a GPU if you can)")

    splits = load_splits()
    val_urls, y_val = splits["val"]["url"].tolist(), splits["val"]["y"].to_numpy()
    loader = DataLoader(TensorDataset(torch.from_numpy(char_cnn.encode(splits["train"]["url"].tolist())),
                                      torch.tensor(splits["train"]["y"].to_numpy(), dtype=torch.float32)),
                        batch_size=args.batch_size, shuffle=True)

    model = char_cnn.CharCNN(**CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_state = -1.0, None
    with Timer() as t:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(xb)
            val_auc = roc_auc_score(y_val, char_cnn.predict_proba(model, val_urls, device=device))
            print(f"epoch {epoch}: train loss {total / len(loader.dataset):.4f} | val ROC-AUC {val_auc:.4f}")
            if val_auc > best_auc:
                best_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    char_cnn.save(model, ARTIFACTS_DIR / f"{NAME}.pt", CONFIG)
    char_cnn.export_onnx(model, ARTIFACTS_DIR / f"{NAME}.onnx")

    # Check the ONNX copy (what the Flask app uses) gives the same answers as PyTorch.
    import onnxruntime as ort
    from url_features import onnx_cnn_proba
    session = ort.InferenceSession(str(ARTIFACTS_DIR / f"{NAME}.onnx"))
    sanity_torch = char_cnn.predict_proba(model, SANITY_URLS)
    sanity_onnx = onnx_cnn_proba(session, SANITY_URLS)
    assert np.allclose(sanity_torch, sanity_onnx, atol=1e-4), "ONNX export doesn't match PyTorch"

    probs = {k: char_cnn.predict_proba(model, splits[k]["url"].tolist()) for k in EVAL_SPLITS}
    save_predictions(NAME, splits, probs, sanity_onnx, t.seconds,
                     versions={"onnxruntime": ort.__version__, "numpy": np.__version__},
                     params={**vars(args), **CONFIG, "best_val_auc": best_auc, "device": device,
                             "torch": torch.__version__})


if __name__ == "__main__":
    main()
