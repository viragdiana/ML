"""
lab4-stefi.py - Partea A (L4, Bildverarbeitung mit PyTorch)

Contine:
  1. set_seed / get_device
  2. incarcarea Flowers + downscaling + cache      -> load_flowers
  3. augmentare (doar pe train)                    -> FlowersDataset
  4. 5-fold cross validation, acelasi seed         -> get_fold_loaders
  5. logging in JSON + CSV                         -> log_run
  6. salvarea modelelor + comparatie marime disc   -> save_model, compare_model_sizes
  7. rularea unui experiment pe toate fold-urile   -> run_cv_experiment   (folosit de B)
  8. comparatia CPU vs GPU                         -> compare_cpu_gpu

CONTRACT cu partea B (trebuie sa fie la fel in codul lui B):
  build_model_fn(config, in_shape, num_classes) -> torch.nn.Module
  train_fn(model, train_loader, val_loader, config, device) -> dict cu liste pe epoca:
        {"train_loss": [...], "val_loss": [...], "train_f1": [...], "val_f1": [...]}
  config["epochs"] = nr maxim de epoci
  config["patience"] = rabdare pentru early stopping (None = early stopping oprit)
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import v2

# ----------------------------------------------------------------- setari
SEED = 42                       # ACELASI seed peste tot -> experimente comparabile
IMG_SIZE = 64                   # downscaling: toate pozele devin 64x64
N_SPLITS = 5                    # 5-fold cross validation
DATA_DIR = Path("data/flowers")  # data/flowers/<nume_clasa>/*.jpg
CACHE_DIR = Path("cache")
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------- 1. seed si device
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer=None):
    """prefer = 'cpu' / 'cuda' / 'mps' sau None (alege automat cel mai bun)."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device):
    """Asteapta ca GPU-ul sa termine, altfel masuratorile de timp sunt gresite."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ---------------------------------------- 2. incarcare + downscaling
def load_flowers(data_dir=DATA_DIR, img_size=IMG_SIZE, cache_dir=CACHE_DIR):
    """
    Citeste toate pozele o singura data, le redimensioneaza la img_size x img_size
    si le tine ca tensori uint8 in RAM. Salveaza si un cache pe disc, ca la
    rularile urmatoare sa nu mai citim mii de .jpg.
    """
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"flowers_{img_size}.pt"
    if cache_file.exists():
        return torch.load(cache_file)

    data_dir = Path(data_dir)
    classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    if not classes:
        raise FileNotFoundError(f"Nu am gasit foldere de clase in {data_dir}")

    images, labels = [], []
    for idx, cls in enumerate(classes):
        for p in sorted((data_dir / cls).iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            try:
                img = Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            except Exception as e:  # poza corupta
                print(f"Sar peste {p}: {e}")
                continue
            images.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))  # C x H x W, uint8
            labels.append(idx)
        print(f"  clasa '{cls}' incarcata")

    data = {"images": torch.stack(images), "labels": torch.tensor(labels), "classes": classes}
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_file)
    print(f"{len(labels)} poze, {len(classes)} clase, salvate in {cache_file}")
    return data


# ---------------------------------------------------- 3. augmentare
class FlowersDataset(Dataset):
    """Dataset peste tensorii din memorie. augment=True doar pentru train."""

    def __init__(self, images, labels, augment=False):
        self.images = images
        self.labels = labels
        size = images.shape[-1]
        self.augment = (
            v2.Compose([
                v2.RandomHorizontalFlip(),
                v2.RandomRotation(15),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                v2.RandomResizedCrop(size, scale=(0.8, 1.0), antialias=True),
            ])
            if augment else None
        )
        self.normalize = v2.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.augment is not None:
            x = self.augment(x)
        x = self.normalize(x.float() / 255.0)
        return x, self.labels[i]


# ------------------------------------------- 4. 5-fold cross validation
def get_fold_loaders(data, fold, n_splits=N_SPLITS, seed=SEED, batch_size=32,
                     augment=True, num_workers=0):
    """
    Intoarce (train_loader, val_loader) pentru fold-ul `fold` (0..n_splits-1).
    Cu acelasi seed, impartirea in fold-uri este IDENTICA in toate experimentele.
    StratifiedKFold pastreaza proportia claselor in fiecare fold.
    num_workers=0 -> fara probleme pe Windows.
    """
    labels = data["labels"].numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = list(skf.split(np.zeros(len(labels)), labels))[fold]

    train_ds = Subset(FlowersDataset(data["images"], data["labels"], augment=augment), train_idx)
    val_ds = Subset(FlowersDataset(data["images"], data["labels"], augment=False), val_idx)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader


# ------------------------------------------------------- 5. logging
def _append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def log_run(exp_id, fold, config, history, n_params, train_time, device,
            model_path=None, model_size_mb=None):
    """
    - results/runs/<exp_id>_fold<k>.json : tot istoricul (pentru plots - partea C)
    - results/summary.csv               : un rand per (experiment, fold)
    """
    runs_dir = RESULTS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "exp_id": exp_id, "fold": fold, "device": str(device), "config": config,
        "n_params": n_params, "train_time_sec": train_time,
        "model_path": str(model_path) if model_path else None,
        "model_size_mb": model_size_mb, "history": history,
    }
    with open(runs_dir / f"{exp_id}_fold{fold}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)

    _append_csv(RESULTS_DIR / "summary.csv", {
        "exp_id": exp_id, "fold": fold, "device": str(device),
        "epochs_run": len(history["val_loss"]),
        "best_val_f1": round(max(history["val_f1"]), 4),
        "final_val_f1": round(history["val_f1"][-1], 4),
        "final_val_loss": round(history["val_loss"][-1], 4),
        "train_time_sec": round(train_time, 2),
        "n_params": n_params,
        "model_size_mb": round(model_size_mb, 3) if model_size_mb else "",
        "config": json.dumps(config, default=str),
    })


# --------------------------------------- 6. salvare + marime modele
def save_model(model, exp_id, fold):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{exp_id}_fold{fold}.pt"
    torch.save(model.state_dict(), path)
    return path, path.stat().st_size / 1024 ** 2


def compare_model_sizes():
    """Afiseaza modelele salvate, de la cel mai mic la cel mai mare (MB)."""
    files = sorted(MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_size)
    print(f"{'model':45s} {'MB':>8s}")
    for p in files:
        print(f"{p.name:45s} {p.stat().st_size / 1024 ** 2:8.3f}")
    return [(p.name, p.stat().st_size / 1024 ** 2) for p in files]


# ------------------------- 7. un experiment complet, 5 fold-uri (pt. B)
def run_cv_experiment(exp_id, build_model_fn, train_fn, config, data=None, device=None,
                      folds=range(N_SPLITS), save_folds=(0,), seed=SEED):
    """
    Pentru fiecare fold: loader-e -> model nou -> antrenare -> masurare timp ->
    salvare model -> logging. Intoarce lista de rezultate si printeaza media.
    save_folds = la care fold-uri salvam modelul (implicit doar fold 0, ca sa
    nu umplem discul cu 5 x nr_experimente fisiere).
    """
    data = data if data is not None else load_flowers()
    device = device if device is not None else get_device()
    in_shape = tuple(data["images"].shape[1:])
    n_classes = len(data["classes"])

    results = []
    for fold in folds:
        set_seed(seed)  # aceeasi initializare + aceeasi augmentare la fiecare rulare
        train_loader, val_loader = get_fold_loaders(
            data, fold, seed=seed, batch_size=config.get("batch_size", 32),
            augment=config.get("augment", True))
        model = build_model_fn(config, in_shape, n_classes).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        _sync(device)
        t0 = time.perf_counter()
        history = train_fn(model, train_loader, val_loader, config, device)
        _sync(device)
        train_time = time.perf_counter() - t0

        model_path, size_mb = (save_model(model, exp_id, fold) if fold in save_folds
                               else (None, None))
        log_run(exp_id, fold, config, history, n_params, train_time, device,
                model_path, size_mb)
        results.append({"fold": fold, "best_val_f1": max(history["val_f1"]),
                        "train_time_sec": train_time})
        print(f"[{exp_id}] fold {fold}: best val macro-F1 = {results[-1]['best_val_f1']:.4f}, "
              f"timp = {train_time:.1f}s")

    f1s = [r["best_val_f1"] for r in results]
    print(f"[{exp_id}] MEDIE macro-F1 = {np.mean(f1s):.4f} +- {np.std(f1s):.4f}")
    return results


# ------------------------------------------------ 8. CPU vs GPU
def compare_cpu_gpu(experiments, build_model_fn, train_fn, epochs=5, fold=0, data=None):
    """
    experiments = {"nume_exp": config, ...}  -> 3-4 experimente DIFERITE (alese cu B).
    Antreneaza fiecare experiment pe CPU si pe GPU, cu acelasi nr. fix de epoci
    (fara early stopping, altfel durata nu mai e comparabila) si scrie
    results/cpu_vs_gpu.csv, cu configuratia modelului in fiecare rand.
    """
    data = data if data is not None else load_flowers()
    accel = get_device()
    if accel.type == "cpu":
        print("Nu exista GPU/MPS pe aceasta masina - ruleaza functia pe Colab/Azure sau "
              "pe un laptop cu GPU.")
        return None

    in_shape = tuple(data["images"].shape[1:])
    n_classes = len(data["classes"])

    # incalzire GPU (initializarea CUDA dureaza si nu vrem sa intre in timpul masurat)
    a = torch.randn(256, 256, device=accel)
    _ = a @ a
    _sync(accel)

    rows = []
    for name, config in experiments.items():
        cfg = {**config, "epochs": epochs, "patience": None}
        for device in (torch.device("cpu"), accel):
            set_seed(SEED)
            train_loader, val_loader = get_fold_loaders(
                data, fold, batch_size=cfg.get("batch_size", 32), augment=cfg.get("augment", True))
            model = build_model_fn(cfg, in_shape, n_classes).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            _sync(device)
            t0 = time.perf_counter()
            history = train_fn(model, train_loader, val_loader, cfg, device)
            _sync(device)
            total = time.perf_counter() - t0
            row = {"experiment": name, "device": str(device), "epochs": epochs,
                   "total_time_sec": round(total, 2),
                   "sec_per_epoch": round(total / epochs, 2),
                   "final_val_f1": round(history["val_f1"][-1], 4),
                   "n_params": n_params, "config": json.dumps(cfg, default=str)}
            _append_csv(RESULTS_DIR / "cpu_vs_gpu.csv", row)
            rows.append(row)
            print(f"{name:25s} {str(device):6s} {total:8.1f}s  ({total / epochs:.2f}s/epoca)")
    return rows

