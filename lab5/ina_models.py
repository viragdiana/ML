"""
ina_models.py - Partea B (L5): XGBoost si CNN 1D pentru traficul orar.

Foloseste exact protocolul lui Stefi din utils.py:
  - aceeasi serie `seg` (select_segment), acelasi split, aceleasi zile de test si de validare;
  - acelasi mod de testare: test_blocks(day, h) -> blocuri consecutive de h ore,
    iar la fiecare bloc modelul vede doar istoricul REAL de dinaintea blocului;
  - acelasi format de iesire: Series cu 24 de ore pe zi, pentru evaluate_model / plot_forecasts.

Ce se stie dinainte despre orele prezise (si deci e voie sa folosim): ora, ziua saptamanii
si daca ziua e libera (is_free_day: weekend sau sarbatoare). Vremea viitoare NU o folosim,
pentru ca in realitate nu o cunoastem in momentul predictiei.
"""
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from xgboost import XGBRegressor

from utils import test_blocks

# Procesele paralele (joblib) trebuie sa poata importa ina_models.py si utils.py din lab5.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_HERE, os.environ.get("PYTHONPATH")) if p)

# Placa video NVIDIA daca exista (PC), altfel CPU (Mac, laptop). Codul e acelasi peste tot.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CPU = os.cpu_count() or 1

LOOKBACK = 168                 # o saptamana de istoric, ca la Stefi (make_windows)
HORIZONS = (1, 6, 24)
MAX_STEP = max(HORIZONS)       # cel mai departe prezicem 24 de ore inainte
DAY_COL = "day_off"            # tipul zilei folosit de modele (vezi add_day_off)


# Sarbatori la care oamenii chiar nu merg la serviciu. In date, Columbus Day, Veterans Day,
# Washingtons Birthday, Martin Luther King Jr Day si State Fair au trafic de zi lucratoare
# (la ora 7: ~3600-6800 vehicule, aproape ca intr-o zi lucratoare obisnuita, ~6100), iar cele de mai
# jos au trafic de duminica (~600-2000). Vezi analiza din notebook.
MAJOR_HOLIDAYS = {"New Years Day", "Memorial Day", "Independence Day", "Labor Day",
                  "Thanksgiving Day", "Christmas Day"}


def holiday_names(path="../data/Metro_Interstate_Traffic_Volume.csv"):
    """Numele sarbatorii pentru fiecare zi (in date apare doar pe prima ora a zilei)."""
    raw = pd.read_csv(path, usecols=["holiday", "date_time"])
    raw = raw[raw["holiday"].notna()]
    day = pd.to_datetime(raw["date_time"]).dt.normalize()
    return pd.Series(raw["holiday"].values, index=day).groupby(level=0).first()


def add_day_off(seg, path="../data/Metro_Interstate_Traffic_Volume.csv"):
    """Adauga coloana day_off = weekend sau sarbatoare MAJORA (zi in care chiar nu se lucreaza).
    is_free_day al lui Stefi ramane neschimbat."""
    names = holiday_names(path)
    major = names[names.isin(MAJOR_HOLIDAYS)].index
    out = seg.copy()
    out["day_off"] = (out.index.dayofweek >= 5) | out.index.normalize().isin(major)
    return out


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_day(forecast_block, day, h):
    """Aplica protocolul lui Stefi: ziua e acoperita de blocuri de h ore,
    iar forecast_block(origin, h) prezice cele h ore care incep la `origin`."""
    parts = [pd.Series(np.clip(forecast_block(start, h), 0, None), index=hours)
             for start, hours in test_blocks(day, h)]
    return pd.concat(parts)


def predict_days(forecast_block, days, horizons=HORIZONS):
    """days = {tip_zi: Timestamp} -> {tip_zi: {h: Series cu 24 de ore}} (formatul lui evaluate_model)."""
    return {zi: {h: predict_day(forecast_block, d, h) for h in horizons} for zi, d in days.items()}


def predict_period(forecast_block, start, end, horizons=HORIZONS):
    """Predictii zi cu zi pe o perioada intreaga -> {h: Series orara}.
    Folosit pentru a da partii C predictiile pe validare (pentru antrenarea ensemble-ului)."""
    out = {}
    for h in horizons:
        out[h] = pd.concat([predict_day(forecast_block, d, h)
                            for d in pd.date_range(start, end, freq="D")])
    return out


def val_mae(forecast_block, y, days, horizons=HORIZONS):
    """MAE mediu peste zilele de validare si orizonturi (acelasi criteriu ca val_score la SARIMAX)."""
    errs = []
    for d in days:
        actual = y.loc[str(pd.Timestamp(d).date())]
        for h in horizons:
            p = predict_day(forecast_block, d, h)
            errs.append(np.mean(np.abs(p.reindex(actual.index).values - actual.values)))
    return float(np.mean(errs))


def matched_profile(seg):
    """Pentru fiecare ora t: traficul de la aceeasi ora, dintr-o zi DE ACELASI TIP (libera/lucratoare).
    = acum o saptamana, daca acum o saptamana ziua a fost de acelasi tip ca ziua lui t;
      altfel, ultima zi de acel tip, vazuta cel tarziu ieri (t-24).
    Ex.: 4 iulie (miercuri, sarbatoare) -> miercurea trecuta a fost zi lucratoare, deci se ia
    ultima zi libera (duminica). Foloseste doar ore <= t-24, deci e trecut pentru orice
    predictie cu orizont de cel mult 24 de ore."""
    y = seg["traffic_volume"]
    free = seg[DAY_COL].astype(float)
    hour_of = y.index.hour
    last = {f: y.where(free == f).groupby(hour_of).ffill().shift(24) for f in (0.0, 1.0)}
    same_type = free.shift(168) == free
    return y.shift(168).where(same_type, last[1.0].where(free == 1, last[0.0]))


# ============================================================ XGBOOST
#
# Strategie DIRECTA: cate un model pentru fiecare pas k = 1..24
# ("cu cat trafic va fi la k ore dupa origine"). Un bloc de h ore foloseste modelele 1..h,
# deci acelasi model pentru pasul k serveste si la h=6 si la h=24.

LAGS = (1, 2, 3, 4, 5, 6, 12, 24, 48, 72, 96, 120, 144, 168)


def xgb_features(seg, k):
    """Tabel de trasaturi pentru pasul k. Randul cu indexul s = originea blocului
    (prima ora prezisa); tinta este ora t = s + (k-1) ore.
    Toate trasaturile de trafic folosesc doar orele < s (trecutul)."""
    y = seg["traffic_volume"]
    free = seg[DAY_COL].astype(float)
    t = seg.index + pd.Timedelta(hours=k - 1)          # ora tinta pentru fiecare origine
    X = pd.DataFrame(index=seg.index)

    # 1) trafic recent, inainte de origine
    for lag in LAGS:
        X[f"lag_{lag}"] = y.shift(lag)
    past = y.shift(1)
    X["mean_24"] = past.rolling(24).mean()
    X["mean_168"] = past.rolling(168).mean()
    X["std_24"] = past.rolling(24).std()

    # 2) aceeasi ora ca tinta, ieri si acum o saptamana (t-24 si t-168 sunt tot in trecut)
    X["same_hour_1d"] = y.shift(24 - k + 1)
    X["same_hour_1w"] = y.shift(168 - k + 1)
    X["free_1d"] = free.shift(24 - k + 1)               # ieri a fost zi libera?
    X["free_1w"] = free.shift(168 - k + 1)

    # 3) aceeasi ora, in ultima zi LIBERA si in ultima zi LUCRATOARE de dinainte
    #    (de exemplu, pentru o sarbatoare de miercuri: cum a fost duminica trecuta la ora asta)
    hour_of = y.index.hour
    for name, f in (("last_free", 1), ("last_work", 0)):
        g = y.where(free == f).groupby(hour_of).ffill()  # ultima valoare de acel tip, la aceeasi ora
        X[f"same_hour_{name}"] = g.shift(24 - k + 1)     # vazuta cel tarziu cu o zi inainte de tinta
    # "acum o saptamana, dar din acelasi tip de zi" (vezi matched_profile)
    X["same_hour_match"] = matched_profile(seg).shift(-(k - 1))

    # 4) calendarul orei tinta (se stie dinainte)
    X["hour"] = t.hour
    X["dow"] = t.dayofweek
    X["month"] = t.month
    X["free"] = free.shift(-(k - 1))                     # ziua tinta e libera?
    X["free_now"] = free                                 # ziua originii e libera?

    target = y.shift(-(k - 1))
    return X, target


class XGBForecaster:
    """24 de modele XGBoost (unul pe pas). forecast_block(origin, h) -> h valori.

    residual=True: modelul invata diferenta fata de `same_hour_match` (aceeasi ora din ultima
    zi de acelasi tip), iar predictia = same_hour_match + diferenta. Astfel forma zilei vine din
    ziua potrivita (de exemplu duminica pentru o sarbatoare), iar arborii doar o corecteaza."""

    def __init__(self, seg, params=None, steps=MAX_STEP, seed=42, residual=True):
        self.residual = residual
        self.seg = seg
        self.params = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=5,
                           tree_method="hist", random_state=seed, n_jobs=-1)
        self.params.update(params or {})
        self.steps = steps
        self.feats = {k: xgb_features(seg, k) for k in range(1, steps + 1)}
        self.models = {}

    def fit(self, train_end, n_jobs=None):
        """Antreneaza pe originile al caror tinta este <= train_end (fara date din viitor).
        Cele 24 de modele (cate unul pe pas) sunt independente, deci le antrenam in paralel,
        fiecare pe un singur fir: pe date mici e mult mai rapid decat un model dupa altul,
        fiecare pe toate nucleele."""
        train_end = pd.Timestamp(train_end)
        n_jobs = n_jobs or min(len(self.feats), N_CPU)
        params = dict(self.params, n_jobs=1) if n_jobs > 1 else self.params

        def one(k):
            X, target = self.feats[k]
            t = X.index + pd.Timedelta(hours=k - 1)
            ok = (t <= train_end) & target.notna() & X.notna().all(axis=1)
            m = XGBRegressor(**params)
            base = X["same_hour_match"] if self.residual else 0
            m.fit(X[ok], (target - base)[ok])
            return k, m

        # fire de executie (threads): XGBoost elibereaza GIL-ul in timpul antrenarii
        self.models = dict(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(k) for k in self.feats))
        return self

    def forecast_block(self, origin, h):
        out = []
        for k in range(1, h + 1):
            row = self.feats[k][0].loc[[origin]]
            base = row["same_hour_match"].iloc[0] if self.residual else 0.0
            out.append(base + self.models[k].predict(row)[0])
        return np.array(out)

    def importance(self, k=1, top=10):
        m = self.models[k]
        return (pd.Series(m.feature_importances_, index=self.feats[k][0].columns)
                .sort_values(ascending=False).head(top))


# ============================================================ CNN 1D
#
# Intrare: ultimele 168 de ore, cu 4 canale:
#   trafic (normalizat), sin si cos ale orei, is_free_day.
# In plus, un vector cu ce se stie despre cele h ore prezise: is_free_day al fiecarei ore
# si sin/cos ale orei de start, plus profilul "aceeasi ora, zi de acelasi tip" (matched_profile)
# pentru fiecare ora prezisa. Iesire: cele h ore, toate deodata (o retea pe orizont).

def cnn_inputs(seg, mean, std):
    """Seriile pe care le foloseste CNN-ul, ca array-uri aliniate cu seg.index."""
    hour = seg.index.hour.values
    return {
        "y": ((seg["traffic_volume"].values - mean) / std).astype(np.float32),
        "sin": np.sin(2 * np.pi * hour / 24).astype(np.float32),
        "cos": np.cos(2 * np.pi * hour / 24).astype(np.float32),
        "free": seg[DAY_COL].values.astype(np.float32),
        "match": ((matched_profile(seg).values - mean) / std).astype(np.float32),
    }


def cnn_windows(arr, positions, h):
    """Pentru fiecare pozitie p (index-ul primei ore prezise):
    X_seq = cele 168 de ore dinainte (4 canale), X_fut = calendarul celor h ore, Y = tinta."""
    p = np.asarray(positions)
    idx = p[:, None] + np.arange(-LOOKBACK, 0)[None, :]
    fut = p[:, None] + np.arange(h)[None, :]
    X_seq = np.stack([arr["y"][idx], arr["sin"][idx], arr["cos"][idx], arr["free"][idx]], axis=1)
    X_fut = np.concatenate([arr["free"][fut], arr["match"][fut],
                            arr["sin"][p][:, None], arr["cos"][p][:, None]], axis=1)
    Y = arr["y"][fut]
    return X_seq, X_fut.astype(np.float32), Y


class CNN1D(nn.Module):
    def __init__(self, h, channels=32, kernel=5, n_conv=3, dropout=0.2):
        super().__init__()
        layers, c_in = [], 4
        for i in range(n_conv):
            c_out = channels * 2 ** min(i, 2)
            layers += [nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)          # rezumatul tiparelor gasite in saptamana
        self.last = nn.Linear(LOOKBACK, 32)         # ultimele ore conteaza direct (nivelul curent)
        self.head = nn.Sequential(
            nn.Linear(c_in + 32 + 2 * h + 2, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, h))

    def forward(self, x_seq, x_fut):
        z = self.gap(self.conv(x_seq)).squeeze(-1)
        r = torch.relu(self.last(x_seq[:, 0, :]))
        return self.head(torch.cat([z, r, x_fut], dim=1))


class CNNForecaster:
    """Cate o retea CNN pentru fiecare orizont h. forecast_block(origin, h) -> h valori."""

    def __init__(self, seg, params=None, seed=42, device=None):
        self.seg = seg
        self.params = dict(channels=32, kernel=5, n_conv=3, dropout=0.2,
                           lr=1e-3, batch_size=128, epochs=40, patience=6)
        self.params.update(params or {})
        self.seed = seed
        self.device = device or DEVICE
        self.models = {}
        self.history = {}

    def _positions(self, start, end, h):
        """Pozitiile p (prima ora prezisa) cu istoric complet si tinta intre start si end."""
        ix = self.seg.index
        p = np.arange(LOOKBACK, len(ix) - h + 1)
        first, last = ix[p], ix[p + h - 1]
        return p[(first >= pd.Timestamp(start)) & (last <= pd.Timestamp(end))]

    def fit(self, train_end, stop_start=None, stop_end=None, horizons=HORIZONS, verbose=False,
            fixed_epochs=None):
        """Antreneaza pe tinte <= train_end.
        - cu stop_start/stop_end: early stopping pe ferestrele din acea perioada (folosit la tuning);
        - cu fixed_epochs={h: n}: exact n epoci, fara early stopping (modelul final, reantrenat pe
          train + val cu numarul de epoci gasit la tuning).
        Normalizarea foloseste doar media si deviatia datelor de antrenare."""
        y = self.seg["traffic_volume"]
        tr = y.loc[:train_end]
        self.mean, self.std = float(tr.mean()), float(tr.std())
        self.arr = cnn_inputs(self.seg, self.mean, self.std)
        P = self.params
        for h in horizons:
            set_seed(self.seed)
            # toate ferestrele incap in memoria placii video: le mutam o singura data
            to_dev = lambda a: torch.from_numpy(a).to(self.device)
            Xs, Xf, Y = map(to_dev, cnn_windows(self.arr, self._positions(y.index[0], train_end, h), h))
            if fixed_epochs is None:
                vXs, vXf, vY = map(to_dev, cnn_windows(self.arr, self._positions(stop_start, stop_end, h), h))
            n_epochs = fixed_epochs[h] if fixed_epochs else P["epochs"]

            model = CNN1D(h, P["channels"], P["kernel"], P["n_conv"], P["dropout"]).to(self.device)
            opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
            loss_fn = nn.L1Loss()                     # optimizam direct eroarea absoluta (MAE)
            g = torch.Generator().manual_seed(self.seed)
            best, best_state, bad, hist = np.inf, None, 0, []
            for ep in range(n_epochs):
                t0 = time.time()
                model.train()
                perm = torch.randperm(len(Y), generator=g).to(self.device)
                tot = torch.zeros((), device=self.device)   # suma pe placa, fara sincronizare la fiecare batch
                for i in range(0, len(Y), P["batch_size"]):
                    b = perm[i:i + P["batch_size"]]
                    opt.zero_grad()
                    loss = loss_fn(model(Xs[b], Xf[b]), Y[b])
                    loss.backward()
                    opt.step()
                    tot += loss.detach() * len(b)
                tot = tot.item()
                if fixed_epochs is not None:
                    hist.append({"epoch": ep + 1, "train_mae": tot / len(Y) * self.std,
                                 "sec": time.time() - t0})
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    continue
                model.eval()
                with torch.no_grad():
                    vl = loss_fn(model(vXs, vXf), vY).item()
                hist.append({"epoch": ep + 1, "train_mae": tot / len(Y) * self.std,
                             "val_mae": vl * self.std, "sec": time.time() - t0})
                if verbose:
                    print(f"h={h} ep {ep + 1}: train MAE {hist[-1]['train_mae']:.0f}, "
                          f"val MAE {hist[-1]['val_mae']:.0f}")
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= P["patience"]:
                        break
            model.load_state_dict(best_state)          # pastram epoca cea mai buna
            model.eval()
            self.models[h] = model
            self.history[h] = pd.DataFrame(hist)
        return self

    def best_epochs(self):
        """Epoca cu cel mai mic val MAE, pentru fiecare orizont (dupa un fit cu early stopping)."""
        return {h: int(hist.loc[hist["val_mae"].idxmin(), "epoch"]) for h, hist in self.history.items()}

    def forecast_block(self, origin, h):
        p = self.seg.index.get_loc(origin)
        Xs, Xf, _ = cnn_windows(self.arr, [p], h)
        with torch.no_grad():
            out = self.models[h](torch.from_numpy(Xs).to(self.device),
                                 torch.from_numpy(Xf).to(self.device)).cpu().numpy()[0]
        return out * self.std + self.mean

    def n_params(self, h):
        return sum(p.numel() for p in self.models[h].parameters())

    def to(self, device):
        """Muta retelele pe alt dispozitiv (cpu / cuda)."""
        self.device = device
        for m in self.models.values():
            m.to(device)
        return self


# ============================================================ CNN: rulare in paralel
#
# Fiecare retea (o configuratie x un orizont) se antreneaza independent, deci le pornim
# in procese separate (joblib). Pe PC toate procesele folosesc placa video; fara placa,
# isi impart nucleele procesorului. Rezultatele sunt aceleasi ca la rularea una dupa alta,
# pentru ca fiecare retea porneste cu acelasi seed.

def _workers(n_tasks, device, n_jobs=None):
    if n_jobs:
        return max(1, min(n_tasks, n_jobs))
    cap = 6 if device == "cuda" else max(1, N_CPU // 4)   # pe GPU: max 6 procese (memorie)
    return max(1, min(n_tasks, cap))


def _fit_cnn_job(seg, params, h, train_end, stop_start, stop_end, fixed_epochs,
                 val_days, seed, device, threads):
    """O singura retea (o configuratie, un orizont), rulata intr-un proces separat."""
    torch.set_num_threads(threads)
    t0 = time.time()
    m = CNNForecaster(seg, params=params, seed=seed, device=device)
    m.fit(train_end, stop_start, stop_end, horizons=(h,), fixed_epochs=fixed_epochs)
    score = None
    if val_days is not None:
        score = val_mae(m.forecast_block, seg["traffic_volume"], val_days, horizons=(h,))
    return m.to("cpu"), score, time.time() - t0


def _run_cnn_jobs(seg, configs, horizons, train_end, stop_start=None, stop_end=None,
                  fixed_epochs=None, val_days=None, seed=42, device=None, n_jobs=None):
    """Antreneaza toate perechile (configuratie, orizont) in paralel.
    Intoarce, pentru fiecare configuratie: (CNNForecaster cu toate orizonturile, {h: scor}, secunde)."""
    device = device or DEVICE
    jobs = [(i, h) for i in range(len(configs)) for h in horizons]
    n = _workers(len(jobs), device, n_jobs)
    threads = max(1, N_CPU // n)
    out = Parallel(n_jobs=n, backend="loky")(
        delayed(_fit_cnn_job)(seg, configs[i], h, train_end, stop_start, stop_end, fixed_epochs,
                              val_days, seed, device, threads)
        for i, h in jobs)
    merged = []
    for i in range(len(configs)):
        parts = {h: res for (j, h), res in zip(jobs, out) if j == i}
        base = parts[horizons[0]][0]
        for h in horizons:                       # punem orizonturile intr-un singur forecaster
            base.models[h] = parts[h][0].models[h]
            base.history[h] = parts[h][0].history[h]
        merged.append((base.to(device), {h: parts[h][1] for h in horizons},
                       sum(parts[h][2] for h in horizons)))
    return merged


def fit_cnn(seg, params, train_end, stop_start=None, stop_end=None, fixed_epochs=None,
            horizons=HORIZONS, seed=42, device=None, n_jobs=None):
    """Ca CNNForecaster(seg, params).fit(...), dar cu orizonturile antrenate in paralel."""
    m, _, _ = _run_cnn_jobs(seg, [params], tuple(horizons), train_end, stop_start, stop_end,
                            fixed_epochs, None, seed, device, n_jobs)[0]
    return m


def tune_cnn(seg, grid, train_end, stop_start, stop_end, val_days, horizons=HORIZONS,
             seed=42, device=None, n_jobs=None):
    """Tuning in paralel: toate configuratiile x toate orizonturile deodata.
    Criteriul e acelasi ca inainte: MAE mediu pe zilele de validare si pe orizonturi.
    Intoarce (tabelul de tuning, configuratia aleasa, modelul ei antrenat doar pe train)."""
    horizons = tuple(horizons)
    res = _run_cnn_jobs(seg, grid, horizons, train_end, stop_start, stop_end, None,
                        val_days, seed, device, n_jobs)
    rows = []
    for g, (m, scores, sec) in zip(grid, res):
        rows.append({**g, "val_MAE": round(float(np.mean(list(scores.values()))), 1),
                     "epoci": m.best_epochs(), "parametri_h24": m.n_params(max(horizons)),
                     "sec": round(sec)})
    best_i = int(np.argmin([r["val_MAE"] for r in rows]))
    return pd.DataFrame(rows).sort_values("val_MAE"), grid[best_i], res[best_i][0]