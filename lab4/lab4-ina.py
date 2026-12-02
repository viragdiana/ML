"""
lab4-ina.py - Partea B (L4, Bildverarbeitung mit PyTorch): modele si antrenare

Contine:
  1. DEFAULT_CONFIG               - toti hiperparametrii, cu valori implicite
  2. build_model                  - modelul configurabil (0-6 conv, cu/fara pooling, 1-3 hidden,
                                    activari, Batch Normalization, dropout 0-0.5, recurenta GRU/LSTM)
  3. train_fn                     - bucla de antrenare: early stopping, loss si macro-F1 train/val pe
                                    epoca, learning rate, regularizare L1 si L2
  4. count_params / print_shapes  - numarul de parametri si dimensiunile tensorilor (cel mai bun model)
  5. CPU_GPU_EXPERIMENTS          - cele 4 experimente alese pentru comparatia CPU vs GPU (partea A)

CONTRACT cu partea A (lab4-stefi.py) - aceleasi semnaturi:
  build_model(config, in_shape, num_classes) -> torch.nn.Module
  train_fn(model, train_loader, val_loader, config, device) -> dict cu liste pe epoca:
      train_loss, val_loss, train_f1, val_f1   (+ lr, epoch_time_sec)
  plus, pentru partea C: best_epoch, best_val_f1, stopped_early,
      val_idx / val_true / val_pred / val_prob = predictiile pe validare ale celui mai bun model
      (indicii sunt pozitiile pozelor in data["images"], pentru matricea de confuzie si pozele gresite).

Dupa train_fn, modelul are greutatile din EPOCA CEA MAI BUNA (nu din ultima), deci modelul salvat
de run_cv_experiment este cel bun.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

# =============================================================== 1. configuratia implicita
DEFAULT_CONFIG = {
    # ---- arhitectura
    "n_conv": 3,              # 0-6 straturi de convolutie
    "conv_channels": 32,      # canale in primul strat conv; se dubleaza la fiecare strat (max. max_channels)
    "max_channels": 256,
    "kernel_size": 3,
    "pooling": "max",         # "max" | "avg" | "stride" (conv cu pas 2, fara pooling) | "none"
    "head": "flatten",        # "flatten" (toate pozitiile) | "gap" (global average pooling)
    "hidden": [128],          # 1-3 straturi ascunse, cu numarul de neuroni al fiecaruia
    "activation": "relu",     # "relu" | "leaky_relu" | "elu" | "gelu" | "tanh"
    "batch_norm": True,
    "dropout": 0.3,           # 0-0.5, in straturile ascunse
    "conv_dropout": 0.0,      # Dropout2d dupa fiecare bloc conv (0 = oprit)
    "recurrent": None,        # None | "gru" | "lstm": randurile hartii de features devin o secventa
    "rnn_hidden": 64,
    "rnn_bidirectional": False,
    # ---- antrenare
    "optimizer": "adam",      # "adam" | "adamw" | "sgd"
    "lr": 1e-3,
    "l1": 0.0,                # factor L1 (adaugat la loss)
    "l2": 0.0,                # factor L2 (weight decay, doar pe greutati, nu pe bias / BatchNorm)
    "batch_size": 32,
    "epochs": 40,             # numar maxim de epoci
    "patience": 7,            # early stopping: oprire dupa `patience` epoci fara imbunatatire; None = oprit
    "min_delta": 1e-4,        # imbunatatirea minima care conteaza
    "scheduler": None,        # None | "plateau" (lr/2 cand val_f1 stagneaza) | "cosine"
    "label_smoothing": 0.0,
    "augment": True,          # citit de partea A (get_fold_loaders)
    "img_size": 64,           # doar informativ (rezolutia pozelor), ca experimentele la rezolutii diferite
                              # sa aiba id-uri diferite; modelul o citeste din in_shape
}

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


def full_config(config):
    """Configuratia completa: valorile implicite, suprascrise de cele date."""
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Hiperparametri necunoscuti: {unknown}")
    cfg = {**DEFAULT_CONFIG, **config}
    if not 0 <= cfg["n_conv"] <= 6:
        raise ValueError("n_conv trebuie sa fie intre 0 si 6")
    if not 0 <= cfg["dropout"] <= 0.5 or not 0 <= cfg["conv_dropout"] <= 0.5:
        raise ValueError("dropout trebuie sa fie intre 0 si 0.5")
    if cfg["activation"] not in ACTIVATIONS:
        raise ValueError(f"activare necunoscuta: {cfg['activation']}")
    return cfg


# ================================================================ 2. modelul configurabil
class RowRNN(nn.Module):
    """Recurenta peste imagine: fiecare rand al hartii de features (C x W valori) este un pas
    de timp, iar GRU/LSTM citeste randurile de sus in jos. Intoarce starea finala."""

    def __init__(self, kind, input_size, hidden, bidirectional):
        super().__init__()
        rnn_cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn_cls(input_size, hidden, batch_first=True, bidirectional=bidirectional)

    def forward(self, x):                       # x: B x C x H x W
        b, c, h, w = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b, h, c * w)   # B x H x (C*W)
        out, _ = self.rnn(seq)
        return out[:, -1, :]                    # iesirea dupa ultimul rand


class FlowerNet(nn.Module):
    """features (convolutii) -> [recurenta] -> head (flatten / GAP) -> straturi ascunse -> clase."""

    def __init__(self, cfg, in_shape, num_classes):
        super().__init__()
        c, h, w = in_shape
        act = ACTIVATIONS[cfg["activation"]]

        # ---- blocurile de convolutie
        layers, ch_in, size = [], c, min(h, w)
        for i in range(cfg["n_conv"]):
            ch_out = min(cfg["conv_channels"] * 2 ** i, cfg["max_channels"])
            downsample = size >= 2               # nu micsoram sub 1x1
            stride = 2 if (cfg["pooling"] == "stride" and downsample) else 1
            layers.append(nn.Conv2d(ch_in, ch_out, cfg["kernel_size"], stride=stride,
                                    padding=cfg["kernel_size"] // 2, bias=not cfg["batch_norm"]))
            if cfg["batch_norm"]:
                layers.append(nn.BatchNorm2d(ch_out))
            layers.append(act())
            if cfg["pooling"] in ("max", "avg") and downsample:
                layers.append(nn.MaxPool2d(2) if cfg["pooling"] == "max" else nn.AvgPool2d(2))
            if cfg["conv_dropout"] > 0:
                layers.append(nn.Dropout2d(cfg["conv_dropout"]))
            if downsample and cfg["pooling"] != "none":
                size //= 2
            ch_in = ch_out
        self.features = nn.Sequential(*layers)

        # ---- recurenta sau head
        self.features.eval()                                  # BatchNorm nu accepta batch de 1 in modul train
        with torch.no_grad():
            fmap = self.features(torch.zeros(1, c, h, w))      # dimensiunea reala dupa convolutii
        self.features.train()
        _, fc, fh, fw = fmap.shape
        if cfg["recurrent"]:
            self.head = RowRNN(cfg["recurrent"], fc * fw, cfg["rnn_hidden"], cfg["rnn_bidirectional"])
            n_feat = cfg["rnn_hidden"] * (2 if cfg["rnn_bidirectional"] else 1)
        elif cfg["head"] == "gap":
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            n_feat = fc
        else:
            self.head = nn.Flatten()
            n_feat = fc * fh * fw

        # ---- straturile ascunse (fully connected)
        mlp = []
        for n in cfg["hidden"]:
            mlp.append(nn.Linear(n_feat, n, bias=not cfg["batch_norm"]))
            if cfg["batch_norm"]:
                mlp.append(nn.BatchNorm1d(n))
            mlp.append(act())
            if cfg["dropout"] > 0:
                mlp.append(nn.Dropout(cfg["dropout"]))
            n_feat = n
        mlp.append(nn.Linear(n_feat, num_classes))            # stratul de iesire (fara dropout)
        self.classifier = nn.Sequential(*mlp)

    def forward(self, x):
        return self.classifier(self.head(self.features(x)))


def build_model(config, in_shape, num_classes):
    """CONTRACT: build_model(config, in_shape, num_classes) -> nn.Module."""
    return FlowerNet(full_config(config), in_shape, num_classes)


# ================================================== 3. antrenare (early stopping, L1, L2, lr)
def _weights(model):
    """Greutatile care se regularizeaza: matricile / filtrele (dim >= 2), fara bias si BatchNorm."""
    return [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]


def _make_optimizer(model, cfg):
    decay = _weights(model)
    decay_ids = {id(p) for p in decay}
    no_decay = [p for p in model.parameters() if p.requires_grad and id(p) not in decay_ids]
    groups = [{"params": decay, "weight_decay": cfg["l2"]},
              {"params": no_decay, "weight_decay": 0.0}]
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(groups, lr=cfg["lr"])
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=cfg["lr"])
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=cfg["lr"], momentum=0.9, nesterov=True)
    raise ValueError(f"optimizer necunoscut: {cfg['optimizer']}")


def _run_epoch(model, loader, loss_fn, device, optimizer=None, l1=0.0):
    """O trecere prin loader. Cu optimizer -> antrenare, fara -> evaluare.
    Loss-ul raportat este cross-entropy curat (fara termenul L1), ca train si val sa fie comparabile."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets, probs = 0.0, [], [], []
    weights = _weights(model) if (training and l1 > 0) else []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            if training and len(y) < 2:
                continue                                 # BatchNorm nu poate antrena pe o singura poza
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                objective = loss + l1 * sum(w.abs().sum() for w in weights) if weights else loss
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds.append(out.argmax(1).cpu())
            targets.append(y.cpu())
            if not training:
                probs.append(torch.softmax(out.float(), 1).cpu())
    targets, preds = torch.cat(targets).numpy(), torch.cat(preds).numpy()
    return {"loss": total_loss / len(targets),
            "f1": f1_score(targets, preds, average="macro", zero_division=0),
            "y": targets, "pred": preds,
            "prob": torch.cat(probs).numpy() if probs else None}


def train_fn(model, train_loader, val_loader, config, device):
    """CONTRACT: train_fn(model, train_loader, val_loader, config, device) -> history (dict).

    Early stopping pe val macro-F1 (metrica pe care o optimizam): daca val_f1 nu creste cu cel putin
    min_delta timp de `patience` epoci, antrenarea se opreste, iar modelul revine la greutatile
    celei mai bune epoci. train_f1 este calculat pe batch-urile augmentate, in modul train
    (cu dropout), deci este o estimare pesimista a performantei pe train.
    """
    cfg = full_config(config)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = _make_optimizer(model, cfg)
    scheduler = None
    if cfg["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                               patience=max(1, (cfg["patience"] or 6) // 3))
    elif cfg["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": [],
               "lr": [], "epoch_time_sec": []}
    best = {"f1": -1.0, "epoch": -1, "state": None, "val": None}
    wait = 0
    for epoch in range(cfg["epochs"]):
        t0 = time.perf_counter()
        tr = _run_epoch(model, train_loader, loss_fn, device, optimizer, cfg["l1"])
        va = _run_epoch(model, val_loader, loss_fn, device)
        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_f1"].append(tr["f1"])
        history["val_f1"].append(va["f1"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["epoch_time_sec"].append(time.perf_counter() - t0)

        if va["f1"] > best["f1"] + cfg["min_delta"]:
            best = {"f1": va["f1"], "epoch": epoch,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                    "val": va}
            wait = 0
        else:
            wait += 1

        if scheduler is not None:
            scheduler.step(va["f1"]) if cfg["scheduler"] == "plateau" else scheduler.step()
        if cfg["patience"] is not None and wait >= cfg["patience"]:
            break

    model.load_state_dict(best["state"])                     # greutatile celei mai bune epoci
    val_idx = getattr(val_loader.dataset, "indices", None)    # Subset din partea A, shuffle=False
    history.update({
        "best_epoch": best["epoch"] + 1,                       # numarat de la 1
        "best_val_f1": best["f1"],
        "epochs_run": len(history["val_f1"]),
        "stopped_early": len(history["val_f1"]) < cfg["epochs"],
        "val_idx": [int(i) for i in val_idx] if val_idx is not None else None,
        "val_true": best["val"]["y"].tolist(),
        "val_pred": best["val"]["pred"].tolist(),
        "val_prob": np.round(best["val"]["prob"], 4).tolist(),
    })
    return history


# =========================================== 4. numar de parametri si dimensiunile tensorilor
def count_params(model):
    """(total, antrenabili)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_shapes(model, in_shape, batch_size=1):
    """Afiseaza, strat cu strat, dimensiunea tensorului care iese din fiecare strat (activari)
    si dimensiunile matricilor / vectorilor de parametri (greutati si bias)."""
    rows, hooks = [], []

    def hook(module, inp, out):
        out = out[0] if isinstance(out, tuple) else out
        n = sum(p.numel() for p in module.parameters(recurse=False))
        if isinstance(module, nn.GRU) or isinstance(module, nn.LSTM):
            n = sum(p.numel() for p in module.parameters())
        rows.append((module._name, type(module).__name__, tuple(inp[0].shape), tuple(out.shape), n))

    for name, m in model.named_modules():
        leaf = len(list(m.children())) == 0 or isinstance(m, (nn.GRU, nn.LSTM))
        if leaf and not isinstance(m, RowRNN) and name:
            m._name = name
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(batch_size, *in_shape, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    print(f"{'strat':28s} {'tip':18s} {'intrare':>20s} {'iesire':>20s} {'parametri':>11s}")
    for name, kind, i, o, n in rows:
        print(f"{name:28s} {kind:18s} {str(i):>20s} {str(o):>20s} {n:>11,}")

    print(f"\n{'tensor de parametri':40s} {'dimensiune':>22s} {'elemente':>11s}")
    for name, p in model.named_parameters():
        print(f"{name:40s} {str(tuple(p.shape)):>22s} {p.numel():>11,}")
    total, trainable = count_params(model)
    print(f"\nTotal parametri: {total:,} (antrenabili: {trainable:,}) | "
          f"marime float32: {total * 4 / 1024 ** 2:.2f} MB")
    return rows


# ======================================== 5. experimentele pentru CPU vs GPU (partea A, pas 11)
# Patru modele DIFERITE ca marime si structura, ca sa vedem cum depinde castigul GPU de arhitectura.
CPU_GPU_EXPERIMENTS = {
    "mic_2conv_bn":      {"n_conv": 2, "conv_channels": 16, "hidden": [64], "batch_norm": True},
    "adanc_6conv_bn":    {"n_conv": 6, "conv_channels": 32, "hidden": [256, 128], "batch_norm": True},
    "adanc_6conv_fara_bn": {"n_conv": 6, "conv_channels": 32, "hidden": [256, 128], "batch_norm": False},
    "mlp_fara_conv":     {"n_conv": 0, "hidden": [512, 256, 128], "batch_norm": True},
}
