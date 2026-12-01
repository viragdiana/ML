"""
smoke_test.py - testeaza intregul pipeline din lab4-stefi.py cu un model si o bucla de
antrenare PROVIZORII. Partea B le inlocuieste cu cele reale (aceleasi semnaturi).
"""
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import importlib

# Numele fisierului are cratima (lab4-stefi.py), deci "from lab4-stefi import ..." nu merge in Python.
# importlib accepta orice nume de fisier ca string.
lab4 = importlib.import_module("lab4-stefi")
compare_cpu_gpu = lab4.compare_cpu_gpu
compare_model_sizes = lab4.compare_model_sizes
load_flowers = lab4.load_flowers
run_cv_experiment = lab4.run_cv_experiment


def build_model(config, in_shape, num_classes):
    c, h, w = in_shape
    return nn.Sequential(
        nn.Conv2d(c, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4), nn.Flatten(),
        nn.Linear(8 * (h // 4) * (w // 4), num_classes))


def train_fn(model, train_loader, val_loader, config, device):
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    for _ in range(config["epochs"]):
        for split, loader in (("train", train_loader), ("val", val_loader)):
            training = split == "train"
            model.train(training)
            total, preds, ys = 0.0, [], []
            with torch.set_grad_enabled(training):
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    loss = loss_fn(out, y)
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += loss.item() * len(y)
                    preds.append(out.argmax(1).cpu())
                    ys.append(y.cpu())
            ys, preds = torch.cat(ys), torch.cat(preds)
            hist[f"{split}_loss"].append(total / len(ys))
            hist[f"{split}_f1"].append(f1_score(ys, preds, average="macro"))
    return hist


if __name__ == "__main__":
    data = load_flowers()
    config = {"lr": 1e-3, "epochs": 2, "batch_size": 32, "augment": True}

    run_cv_experiment("smoke", build_model, train_fn, config, data=data, folds=[0, 1])
    compare_model_sizes()
    compare_cpu_gpu({"smoke_small": config}, build_model, train_fn, epochs=2, data=data)
