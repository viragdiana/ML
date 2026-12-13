"""
dia_models.py - Part C (L5): LSTM and the ensemble (bonus).

I use the same protocol as Stefi (utils.py) and Ina (ina_models.py):
  - the same series `seg`, the same split, the same validation and test days;
  - the same test blocks (test_blocks): every block only sees the real history before it;
  - the same output format: {day type: {h: Series with 24 hours}}, for evaluate_model / plot_forecasts.

The LSTM gets exactly the same inputs as Ina's CNN (cnn_inputs / cnn_windows), so the only
difference between the two models is the architecture: recurrent instead of convolutional.

Like the CNN, it runs on the GPU when there is an NVIDIA card (PC) and on the CPU otherwise
(Mac, laptop), and the independent networks are trained in parallel.
"""
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

import ina_models as im          # also puts lab5 on PYTHONPATH for the parallel processes
from ina_models import DEVICE, N_CPU, HORIZONS, DAY_COL
from utils import compute_metrics, sarimax_forecast


# LSTM

class LSTMNet(nn.Module):
    """LSTM over the last 168 hours (the same 4 channels as the CNN), without any convolution.
    The last hidden state is the summary of the whole week. Next to it I put the same information
    about the h predicted hours as in the CNN (day type, matched profile, sin/cos of the start hour),
    and a small dense layer gives all h hours at once."""

    def __init__(self, h, hidden=64, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=4, hidden_size=hidden, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + 2 * h + 2, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, h))

    def forward(self, x_seq, x_fut):
        # cnn_windows gives (N, 4 channels, 168 hours), the LSTM wants (N, 168 hours, 4 channels)
        _, (h_n, _) = self.lstm(x_seq.transpose(1, 2).contiguous())
        return self.head(torch.cat([h_n[-1], x_fut], dim=1))


class LSTMForecaster(im.CNNForecaster):
    """One LSTM per horizon h. forecast_block(origin, h) -> h values.

    I inherit from Ina's CNNForecaster, so the windows, the normalization (only with train),
    forecast_block, best_epochs and the move between cpu/cuda are exactly the same.
    Only the network and the training loop are mine (the loop has gradient clipping in addition)."""

    def __init__(self, seg, params=None, seed=42, device=None):
        super().__init__(seg, None, seed, device)
        self.params = dict(hidden=64, num_layers=1, dropout=0.2, lr=1e-3, batch_size=128,
                           epochs=40, patience=6, clip=1.0)
        self.params.update(params or {})

    def _build(self, h):
        P = self.params
        return LSTMNet(h, P["hidden"], P["num_layers"], P["dropout"])

    def fit(self, train_end, stop_start=None, stop_end=None, horizons=HORIZONS, verbose=False,
            fixed_epochs=None):
        """Same as CNNForecaster.fit: targets <= train_end; with stop_start/stop_end early stopping
        on the windows from that period (tuning); with fixed_epochs={h: n} exactly n epochs
        (the final model, retrained on train + val)."""
        y = self.seg["traffic_volume"]
        tr = y.loc[:train_end]
        self.mean, self.std = float(tr.mean()), float(tr.std())
        self.arr = im.cnn_inputs(self.seg, self.mean, self.std)
        P = self.params
        for h in horizons:
            im.set_seed(self.seed)
            # all windows fit into the memory of the GPU, so I move them only once
            to_dev = lambda a: torch.from_numpy(a).to(self.device)
            Xs, Xf, Y = map(to_dev, im.cnn_windows(self.arr, self._positions(y.index[0], train_end, h), h))
            vXs = vXf = vY = None                     # only used for early stopping
            if fixed_epochs is None:
                vXs, vXf, vY = map(to_dev, im.cnn_windows(self.arr, self._positions(stop_start, stop_end, h), h))
            n_epochs = fixed_epochs[h] if fixed_epochs else P["epochs"]

            model = self._build(h).to(self.device)
            opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
            loss_fn = nn.L1Loss()                     # directly the absolute error (MAE)
            g = torch.Generator().manual_seed(self.seed)
            best, best_state, bad, hist = np.inf, None, 0, []
            for ep in range(n_epochs):
                t0 = time.time()
                model.train()
                perm = torch.randperm(len(Y), generator=g).to(self.device)
                tot = torch.zeros((), device=self.device)
                for i in range(0, len(Y), P["batch_size"]):
                    b = perm[i:i + P["batch_size"]]
                    opt.zero_grad()
                    loss = loss_fn(model(Xs[b], Xf[b]), Y[b])
                    loss.backward()
                    # LSTMs going through 168 steps sometimes get very large gradients,
                    # so I limit their norm to keep the training stable
                    nn.utils.clip_grad_norm_(model.parameters(), P["clip"])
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
            model.load_state_dict(best_state)          # I keep the best epoch
            model.eval()
            self.models[h] = model
            self.history[h] = pd.DataFrame(hist)
        return self


# LSTM: parallel training
#
# Every network (one configuration x one horizon) is independent, so I start them in separate
# processes (joblib), like Ina's CNN. On the PC all processes use the GPU; without a GPU they
# share the CPU cores. Every network starts with the same seed, so the result does not depend
# on the order in which they run.

def _fit_job(cls, seg, params, h, train_end, stop_start, stop_end, fixed_epochs,
             val_days, seed, device, threads):
    """A single network (one configuration, one horizon), in its own process."""
    torch.set_num_threads(threads)
    t0 = time.time()
    m = cls(seg, params=params, seed=seed, device=device)
    m.fit(train_end, stop_start, stop_end, horizons=(h,), fixed_epochs=fixed_epochs)
    score = None
    if val_days is not None:
        score = im.val_mae(m.forecast_block, seg["traffic_volume"], val_days, horizons=(h,))
    return m.to("cpu"), score, time.time() - t0


def _run_jobs(cls, seg, configs, horizons, train_end, stop_start=None, stop_end=None,
              fixed_epochs=None, val_days=None, seed=42, device=None, n_jobs=None):
    """Trains all pairs (configuration, horizon) in parallel and puts the horizons of every
    configuration back into one forecaster. Returns [(forecaster, {h: score}, seconds)]."""
    device = device or DEVICE
    jobs = [(i, h) for i in range(len(configs)) for h in horizons]
    n = im._workers(len(jobs), device, n_jobs)
    threads = max(1, N_CPU // n)
    out = Parallel(n_jobs=n, backend="loky", verbose=5)(
        delayed(_fit_job)(cls, seg, configs[i], h, train_end, stop_start, stop_end, fixed_epochs,
                          val_days, seed, device, threads)
        for i, h in jobs)
    merged = []
    for i in range(len(configs)):
        parts = {h: res for (j, h), res in zip(jobs, out) if j == i}
        base = parts[horizons[0]][0]
        for h in horizons:
            base.models[h] = parts[h][0].models[h]
            base.history[h] = parts[h][0].history[h]
        merged.append((base.to(device), {h: parts[h][1] for h in horizons},
                       sum(parts[h][2] for h in horizons)))
    return merged


def tune_lstm(seg, grid, train_end, stop_start, stop_end, val_days, horizons=HORIZONS,
              seed=42, device=None, n_jobs=None):
    """Tuning in parallel: all configurations x all horizons at once.
    Criterion: mean MAE on the validation days and horizons (the same as for the other models).
    Returns (tuning table, chosen configuration, its model trained only on train)."""
    horizons = tuple(horizons)
    res = _run_jobs(LSTMForecaster, seg, grid, horizons, train_end, stop_start, stop_end, None,
                    val_days, seed, device, n_jobs)
    rows = []
    for g, (m, scores, sec) in zip(grid, res):
        rows.append({**g, "val_MAE": round(float(np.mean(list(scores.values()))), 1),
                     "epochs": m.best_epochs(), "params_h24": m.n_params(max(horizons)),
                     "sec": round(sec)})
    best_i = int(np.argmin([r["val_MAE"] for r in rows]))
    return pd.DataFrame(rows).sort_values("val_MAE"), grid[best_i], res[best_i][0]


def fit_lstm(seg, params, train_end, stop_start=None, stop_end=None, fixed_epochs=None,
             horizons=HORIZONS, seed=42, device=None, n_jobs=None):
    """Like LSTMForecaster(seg, params).fit(...), but with the horizons trained in parallel."""
    m, _, _ = _run_jobs(LSTMForecaster, seg, [params], tuple(horizons), train_end, stop_start,
                        stop_end, fixed_epochs, None, seed, device, n_jobs)[0]
    return m


# SARIMAX on a whole period
#
# For the ensemble I need the SARIMAX predictions on every day of the validation period.
# These are ~4,400 forecasts, so I split the days into groups and every group runs in its own
# process. SARIMAX cannot run on the GPU (every step depends on the one before), so here the
# parallelism over the CPU cores is the only thing that helps.

def _sarimax_chunk(res, y, exog, days, horizons):
    warnings.filterwarnings("ignore")             # statsmodels warns at every apply()
    return {h: pd.concat([sarimax_forecast(res, y, exog, d, h) for d in days]) for h in horizons}


def sarimax_period(res, y, exog, start, end, horizons=HORIZONS, n_jobs=None):
    """Predictions day by day from start to end with fixed parameters -> {h: hourly Series},
    the same format as predict_period from ina_models."""
    days = list(pd.date_range(start, end, freq="D"))
    n = n_jobs or min(len(days), N_CPU)
    size = int(np.ceil(len(days) / n))
    chunks = [days[i:i + size] for i in range(0, len(days), size)]
    # max_nbytes=None: joblib normally gives big arrays to the processes as read-only memory,
    # but statsmodels cannot rebuild the fitted model from read-only memory, so I let it copy them
    out = Parallel(n_jobs=len(chunks), backend="loky", max_nbytes=None)(
        delayed(_sarimax_chunk)(res, y, exog, c, horizons) for c in chunks)
    return {h: pd.concat([o[h] for o in out]).sort_index() for h in horizons}


# ENSEMBLE (bonus)
#
# Stacking: the meta-model gets the predictions of the four base models for one hour and
# learns how to combine them. It is trained on the VALIDATION period, on predictions made by
# base models trained only on train, so on data the base models have not seen.

BASE_MODELS = ("SARIMAX", "XGBoost", "CNN", "LSTM")

META = {
    # linear: weighted sum of the 4 predictions + a constant, with positive weights
    "ridge": dict(est=Ridge(positive=True), extra=False,
                  grid={"alpha": [1e-2, 1e2, 1e4, 1e6, 1e8]}),
    # non-linear: gradient boosting, which also sees the hour and the day type, so it can learn
    # WHEN to trust which model
    "gb": dict(est=HistGradientBoostingRegressor(loss="absolute_error", random_state=42), extra=True,
               grid={"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1],
                     "max_iter": [200, 500], "min_samples_leaf": [20, 50]}),
}


def by_horizon(preds):
    """{day type: {h: Series}} -> {h: Series} (the test days one after another)."""
    horizons = next(iter(preds.values())).keys()
    return {h: pd.concat([preds[zi][h] for zi in preds]).sort_index() for h in horizons}


def meta_frame(base, h, seg, models=BASE_MODELS):
    """base = {model: {h: hourly Series}} -> X (one column per model + hour + day_off) and the real y."""
    X = pd.concat({m: base[m][h] for m in models}, axis=1)
    X["hour"] = X.index.hour
    X["day_off"] = seg[DAY_COL].reindex(X.index).astype(float).values
    return X, seg["traffic_volume"].reindex(X.index)


def fit_meta(kind, X, y, models=BASE_MODELS, n_splits=4):
    """Chooses the hyperparameters of the meta-model with TimeSeriesSplit (the validation fold is
    always after the training folds, so no information from the future) and the MAE criterion.
    The grid search runs in parallel on all cores (n_jobs=-1)."""
    spec = META[kind]
    cols = list(models) + (["hour", "day_off"] if spec["extra"] else [])
    gs = GridSearchCV(clone(spec["est"]), spec["grid"], cv=TimeSeriesSplit(n_splits),
                      scoring="neg_mean_absolute_error", n_jobs=-1)
    gs.fit(X[cols], y)
    return gs.best_estimator_, cols, gs.best_params_


class StackingEnsemble:
    """One meta-model for every horizon, because the quality of the base models changes a lot
    with the horizon (for example XGBoost vs SARIMAX at 1h and at 24h)."""

    def __init__(self, kind, models=BASE_MODELS):
        self.kind, self.models = kind, tuple(models)
        self.est, self.cols, self.best_params = {}, None, {}

    def fit(self, base_val, seg, horizons=HORIZONS, end=None):
        for h in horizons:
            X, y = meta_frame(base_val, h, seg, self.models)
            if end is not None:
                X, y = X.loc[:end], y.loc[:end]
            self.est[h], self.cols, self.best_params[h] = fit_meta(self.kind, X, y, self.models)
        return self

    def predict(self, base, seg):
        """base = {model: {h: hourly Series}} -> {h: Series}."""
        out = {}
        for h, est in self.est.items():
            X, _ = meta_frame(base, h, seg, self.models)
            out[h] = pd.Series(np.clip(est.predict(X[self.cols]), 0, None), index=X.index)
        return out

    def predict_days(self, test_preds, seg, days):
        """test_preds = {model: {day type: {h: Series}}} -> {day type: {h: Series with 24 hours}}."""
        base = {m: by_horizon(test_preds[m]) for m in self.models}
        pred = self.predict(base, seg)
        return {zi: {h: p.loc[str(pd.Timestamp(d).date())] for h, p in pred.items()}
                for zi, d in days.items()}

    def weights(self):
        """Only for Ridge: the weight of every model and the constant, for every horizon."""
        return pd.DataFrame({f"{h}h": list(est.coef_) + [est.intercept_] for h, est in self.est.items()},
                            index=list(self.models) + ["constant"])


def holdout_comparison(base_val, seg, split_end, horizons=HORIZONS, models=BASE_MODELS):
    """Honest comparison on the validation period: the meta-models are trained until split_end and
    evaluated after it, next to the base models and their simple average. Returns one row per
    (horizon, model) with MAE, RMSE, WAPE and R2."""
    rows = []
    for h in horizons:
        X, y = meta_frame(base_val, h, seg, models)
        late = X.index > pd.Timestamp(split_end)
        preds = {m: X.loc[late, m].values for m in models}
        preds["Average"] = X.loc[late, list(models)].mean(axis=1).values
        for kind, name in (("ridge", "Ensemble (Ridge)"), ("gb", "Ensemble (GB)")):
            est, cols, _ = fit_meta(kind, X.loc[~late], y[~late], models)
            preds[name] = np.clip(est.predict(X.loc[late, cols]), 0, None)
        for name, p in preds.items():
            rows.append({"orizont_h": h, "model": name, **compute_metrics(y[late].values, p)})
    return pd.DataFrame(rows)