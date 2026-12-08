"""
run_grid.py - Partea B: grila de experimente (grid search in etape) + scriptul care o ruleaza.

Grid search complet peste toti hiperparametrii ar avea zeci de mii de combinatii, asa ca grila este
impartita in ETAPE. Fiecare etapa este un grid search complet (itertools.product) peste cativa
hiperparametri, pornind de la cea mai buna configuratie gasita in etapele anterioare
(dupa media macro-F1 pe cele 5 fold-uri):

  1 arch     - numar de convolutii (0/2/4/6) x pooling (max / conv cu pas 2 / fara) x straturi ascunse (1/2/3)
  2 act_bn   - activare (5) x Batch Normalization (da/nu)
  3 width    - canale conv (16/32/64) x neuroni in straturile ascunse
  4 head     - flatten vs global average pooling x cu/fara augmentare
  5 reg      - dropout (0/0.25/0.5) x L2 x L1
  6 lr       - learning rate x batch size x scheduler
  7 rnn      - recurenta (fara / GRU / LSTM) x marimea starii
  final      - (bonus, la cerere) cel mai bun model antrenat mai mult: cosine lr, label smoothing,
               flatten vs GAP, de preferat la rezolutie 128: --stages final --img-size 128

Fiecare experiment = 5-fold cross validation cu acelasi seed (run_cv_experiment din partea A),
deci toate experimentele sunt comparabile. Rezultatele: results/summary.csv, results/runs/*.json,
results/models/*.pt, iar tabelul agregat: results/grid_results.csv.

Pe Colab (T4) o epoca dureaza ~5 s, deci toata grila x 5 fold-uri ~ 11-12 ore. Recomandat, in 2 faze:
  python run_grid.py --folds 0          # faza 1: toate experimentele pe fold 0 (~2-3 ore)
  python run_grid.py --top 8            # faza 2: cele mai bune 8 completate pe toate cele 5 fold-uri
  python run_grid.py --stages final --img-size 128 --folds 0   # faza 3 (bonus), apoi din nou --top
Toate experimentele folosesc acelasi fold 0 (acelasi seed), deci sunt comparabile intre ele, iar
configuratiile finale sunt evaluate cu 5-fold cross validation.

Rulare (din folderul ML):
  python lab4/run_grid.py --dry-run               # afiseaza grila si numarul de parametri, fara antrenare
  python lab4/run_grid.py                         # toate etapele, 5 fold-uri (peste noapte)
  python lab4/run_grid.py --stages arch act_bn    # doar anumite etape
  python lab4/run_grid.py --folds 0               # varianta rapida, un singur fold (pentru test)

Scriptul se poate opri oricand (Ctrl+C, curent, Colab deconectat): la repornire sare peste
experimentele deja terminate. Erorile unui experiment sunt scrise in results/errors.log si
grila merge mai departe.
"""
import argparse
import csv
import hashlib
import importlib
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
A = importlib.import_module("lab4-stefi")      # partea A: date, CV, logging
B = importlib.import_module("lab4-ina")        # partea B: model + antrenare

# configuratia de pornire (etapa 1 porneste de aici)
BASE = {
    "n_conv": 3, "conv_channels": 32, "pooling": "max", "head": "flatten", "hidden": [128],
    "activation": "relu", "batch_norm": True, "dropout": 0.3, "lr": 1e-3, "l1": 0.0, "l2": 0.0,
    "batch_size": 32, "epochs": 40, "patience": 7, "augment": True,
}

# etapele grilei: {hiperparametru: lista de valori}; produsul cartezian = experimentele etapei
STAGES = {
    "arch": {
        "n_conv": [0, 2, 4, 6],
        "pooling": ["max", "stride", "none"],   # stride = conv cu pas 2 in loc de pooling
        "hidden": [[128], [256, 128], [256, 128, 64]],
    },
    "act_bn": {
        "activation": ["relu", "leaky_relu", "elu", "gelu", "tanh"],
        "batch_norm": [True, False],
    },
    "width": {
        "conv_channels": [16, 32, 64],
        "hidden": "WIDTH",        # se completeaza din cel mai bun numar de straturi ascunse
    },
    "head": {
        "head": ["flatten", "gap"],
        "augment": [True, False],
    },
    "reg": {
        "dropout": [0.0, 0.25, 0.5],
        "l2": [0.0, 1e-4, 1e-3],
        "l1": [0.0, 1e-5],
    },
    "lr": {
        "lr": [3e-4, 1e-3, 3e-3],
        "batch_size": [32, 64],
        "scheduler": [None, "plateau"],
    },
    "rnn": {
        "recurrent": [None, "gru", "lstm"],
        "rnn_hidden": [64, 128],
    },
    # etapa pentru bonus: cea mai buna configuratie, antrenata mai mult si mai fin
    # (se ruleaza separat, de preferat cu --img-size 128: python run_grid.py --stages final --img-size 128)
    "final": {
        "head": ["flatten", "gap"],
        "scheduler": ["cosine"],
        "label_smoothing": [0.0, 0.1],
        "epochs": [60],
        "patience": [12],
    },
}
DEFAULT_STAGES = [s for s in STAGES if s != "final"]   # "final" doar la cerere

MAX_PARAMS = 40_000_000     # configuratiile mai mari sunt sarite (memorie / timp), cu motivul scris
RESULTS = A.RESULTS_DIR


def exp_id_for(stage, cfg):
    """Id determinist: aceeasi configuratie -> acelasi id (necesar pentru reluare)."""
    h = hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return f"{stage}_{h}"


def read_summary():
    path = RESULTS / "summary.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate():
    """Un rand per experiment: media si deviatia macro-F1 pe fold-uri, timp, parametri."""
    rows = {}
    for r in read_summary():
        if r["exp_id"].rsplit("_", 1)[0] not in STAGES:      # doar experimentele grilei (nu smoke etc.)
            continue
        rows.setdefault(r["exp_id"], []).append(r)
    out = []
    for exp_id, rs in rows.items():
        f1 = np.array([float(r["best_val_f1"]) for r in rs])
        out.append({
            "exp_id": exp_id, "stage": exp_id.rsplit("_", 1)[0], "n_folds": len(rs),
            "mean_val_f1": round(f1.mean(), 4), "std_val_f1": round(f1.std(), 4),
            "mean_train_time_sec": round(np.mean([float(r["train_time_sec"]) for r in rs]), 1),
            "mean_epochs": round(np.mean([int(r["epochs_run"]) for r in rs]), 1),
            "n_params": int(rs[0]["n_params"]),
            "model_size_mb": next((r["model_size_mb"] for r in rs if r["model_size_mb"]), ""),
            "config": rs[0]["config"],
        })
    return sorted(out, key=lambda r: -r["mean_val_f1"])


def best_config(stages_done, n_folds):
    """Cea mai buna configuratie din etapele terminate (doar experimente cu toate fold-urile)."""
    cands = [r for r in aggregate() if r["stage"] in stages_done and r["n_folds"] >= n_folds]
    if not cands:
        return dict(BASE)
    cfg = json.loads(cands[0]["config"])
    return {k: v for k, v in cfg.items() if k in B.DEFAULT_CONFIG}


def expand(stage, base):
    grid = dict(STAGES[stage])
    if grid.get("hidden") == "WIDTH":                    # aceeasi adancime, latimi diferite
        depth = len(base["hidden"])
        grid["hidden"] = [[n // 2 ** i for i in range(depth)] for n in (128, 256, 512)]
    keys = list(grid)
    configs, seen = [], set()
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = {**base, **dict(zip(keys, values))}
        if cfg["n_conv"] == 0:
            cfg["pooling"] = "max"                       # fara convolutii, pooling nu conteaza
        if not cfg.get("recurrent"):
            cfg["rnn_hidden"] = B.DEFAULT_CONFIG["rnn_hidden"]   # fara recurenta, nu conteaza
        key = json.dumps(cfg, sort_keys=True, default=str)
        if key not in seen:                              # fara experimente duplicate
            seen.add(key)
            configs.append(cfg)
    return configs


def report_best(row, in_shape, n_classes):
    """Cel mai bun model: dimensiunile tuturor tensorilor + numarul de parametri,
    afisate si salvate in results/best_model_shapes.txt."""
    import contextlib
    import io
    cfg = {k: v for k, v in json.loads(row["config"]).items() if k in B.DEFAULT_CONFIG}
    if cfg.get("img_size", in_shape[-1]) != in_shape[-1]:
        in_shape = (in_shape[0], cfg["img_size"], cfg["img_size"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"Cel mai bun model: {row['exp_id']} | macro-F1 {row['mean_val_f1']} +- "
              f"{row['std_val_f1']} pe {row['n_folds']} fold-uri\nconfig: {row['config']}\n")
        B.print_shapes(B.build_model(cfg, in_shape, n_classes), in_shape)
    print("\n" + buf.getvalue())
    (RESULTS / "best_model_shapes.txt").write_text(buf.getvalue(), encoding="utf-8")


def n_params_of(cfg, in_shape, n_classes):
    return sum(p.numel() for p in B.build_model(cfg, in_shape, n_classes).parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=DEFAULT_STAGES)
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(A.N_SPLITS)))
    ap.add_argument("--epochs", type=int, default=None, help="suprascrie numarul maxim de epoci")
    ap.add_argument("--data-dir", default=str(A.DATA_DIR))
    ap.add_argument("--img-size", type=int, default=A.IMG_SIZE)
    ap.add_argument("--device", default=None, help="cpu / cuda / mps (implicit: cel mai bun)")
    ap.add_argument("--top", type=int, default=0,
                    help="faza 2: completeaza cele mai bune N experimente pe toate cele 5 fold-uri")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = A.load_flowers(data_dir=args.data_dir, img_size=args.img_size)
    in_shape, n_classes = tuple(data["images"].shape[1:]), len(data["classes"])
    device = A.get_device(args.device)
    print(f"{len(data['labels'])} poze, {n_classes} clase, {in_shape} | device: {device} | "
          f"fold-uri: {args.folds}")

    done = {(r["exp_id"], int(r["fold"])) for r in read_summary()}

    if args.top:                                         # faza 2: top N pe toate fold-urile
        folds = list(range(A.N_SPLITS))
        top = aggregate()[:args.top]
        print(f"\n===== top {len(top)} experimente, completate pe fold-urile {folds}")
        for r in top:
            todo = [f for f in folds if (r["exp_id"], f) not in done]
            print(f"{r['exp_id']}: macro-F1 {r['mean_val_f1']:.4f} pe {r['n_folds']} fold-uri, "
                  f"de rulat: {todo}")
            if todo and not args.dry_run:
                cfg = {k: v for k, v in json.loads(r["config"]).items() if k in B.DEFAULT_CONFIG}
                size = cfg.get("img_size", A.IMG_SIZE)          # fiecare experiment la rezolutia lui
                d = data if size == args.img_size else A.load_flowers(data_dir=args.data_dir,
                                                                      img_size=size)
                A.run_cv_experiment(r["exp_id"], B.build_model, B.train_fn, cfg, data=d,
                                    device=device, folds=todo)
                done.update((r["exp_id"], f) for f in todo)
        args.stages = []                                 # nu mai rulam etapele grilei
    stages_done = []
    t_start = time.time()
    for stage in STAGES:
        if stage not in args.stages:
            stages_done.append(stage)                    # etapa rulata anterior, ii folosim rezultatele
            continue
        base = best_config(stages_done, len(args.folds))
        configs = [{**c, "img_size": args.img_size} for c in expand(stage, base)]
        print(f"\n===== etapa '{stage}': {len(configs)} experimente, pornind de la "
              f"{json.dumps({k: base[k] for k in STAGES[stage] if k in base}, default=str)}")
        for i, cfg in enumerate(configs, 1):
            if args.epochs:
                cfg = {**cfg, "epochs": args.epochs}
            exp_id = exp_id_for(stage, cfg)
            changed = {k: cfg[k] for k in STAGES[stage]}
            try:
                n_par = n_params_of(cfg, in_shape, n_classes)
            except Exception as e:
                print(f"[{stage} {i}/{len(configs)}] {exp_id} -> configuratie invalida: {e}")
                continue
            tag = f"[{stage} {i}/{len(configs)}] {exp_id} {json.dumps(changed, default=str)} " \
                  f"{n_par:,} parametri"
            if n_par > MAX_PARAMS:
                print(f"{tag} -> SARIT (peste {MAX_PARAMS:,} parametri)")
                continue
            h = exp_id.rsplit("_", 1)[-1]
            same = [e for (e, f) in done if "_" in e and e.rsplit("_", 1)[-1] == h]
            prev = next((e for e in same if all((e, f) in done for f in args.folds)), None)
            if prev:                                     # aceeasi configuratie, rulata deja (si in alta etapa)
                print(f"{tag} -> deja facut ({prev})")
                continue
            todo = [f for f in args.folds if (exp_id, f) not in done]
            print(tag)
            if args.dry_run:
                continue
            try:
                A.run_cv_experiment(exp_id, B.build_model, B.train_fn, cfg, data=data,
                                    device=device, folds=todo)
                done.update((exp_id, f) for f in todo)
            except Exception:
                RESULTS.mkdir(parents=True, exist_ok=True)
                with open(RESULTS / "errors.log", "a", encoding="utf-8") as f:
                    f.write(f"\n{exp_id} {json.dumps(cfg, default=str)}\n{traceback.format_exc()}")
                print(f"  EROARE la {exp_id} (vezi results/errors.log), continui")
        stages_done.append(stage)

    if args.dry_run:
        return
    table = aggregate()
    if table:
        with open(RESULTS / "grid_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print(f"\nGata in {(time.time() - t_start) / 60:.1f} min. Top 5 (results/grid_results.csv):")
        for r in table[:5]:
            print(f"  {r['exp_id']:16s} macro-F1 {r['mean_val_f1']:.4f} +- {r['std_val_f1']:.4f}  "
                  f"{r['n_params']:>11,} param  {r['mean_train_time_sec']:7.1f}s/fold")
        A.compare_model_sizes()
        full = [r for r in table if r["n_folds"] >= A.N_SPLITS]   # de preferat evaluat pe toate fold-urile
        report_best((full or table)[0], in_shape, n_classes)


if __name__ == "__main__":
    main()
