import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_clean_data(path="../data/Metro_Interstate_Traffic_Volume.csv"):
    df = pd.read_csv(path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time")

    # zilele de sărbătoare: marcăm toată ziua, nu doar rândul cu numele
    holiday_days = set(df.loc[df["holiday"].notna(), "date_time"].dt.normalize())

    # un singur rând pe oră
    df = df.drop_duplicates(subset="date_time", keep="first").set_index("date_time")

    # serie orară completă; orele lipsă devin NaN
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df.index.name = "date_time"

    #pentru diferentierea zilei lucratoare de zi libera 
    df["is_holiday"] = df.index.normalize().isin(holiday_days)
    df["is_weekend"] = df.index.dayofweek >= 5
    df["is_free_day"] = df["is_holiday"] | df["is_weekend"]   # zi liberă
    return df


def find_gaps(df, min_hours=1):
    """Returnează intervalele cu ore lipsă, sortate după lungime."""
    missing = df["traffic_volume"].isna()
    grp = (missing != missing.shift()).cumsum()
    gaps = (df[missing].groupby(grp[missing])
            .apply(lambda g: pd.Series({"start": g.index[0], "end": g.index[-1], "hours": len(g)})))
    return gaps[gaps["hours"] >= min_hours].sort_values("hours", ascending=False)



def select_segment(df, start="2015-10-27 08:00"):
    seg = df.loc[start:].copy()
    seg["was_missing"] = seg["traffic_volume"].isna()   # retinem ce a fost interpolat
    seg["traffic_volume"] = seg["traffic_volume"].interpolate(method="time")
    cols = ["temp", "rain_1h", "snow_1h", "clouds_all", "weather_main"]
    seg[cols] = seg[cols].ffill()
    return seg


def split_by_time(seg, train_end="2017-12-31", val_end="2018-05-31"):
    train = seg.loc[:train_end]
    val = seg.loc[pd.Timestamp(train_end) + pd.Timedelta(days=1): val_end]
    test = seg.loc[pd.Timestamp(val_end) + pd.Timedelta(days=1):]
    return train, val, test


def clean_days(part, free):
    """Zile cu toate cele 24 de ore reale (nu interpolate), si la fel ziua dinainte."""
    day = part.index.normalize()
    real_hours = (~part["was_missing"]).groupby(day).sum()
    full = real_hours == 24
    ok = full & full.shift(1, fill_value=False)
    is_free = part["is_free_day"].groupby(day).first()
    return ok[ok & (is_free == free)].index


#1.9
import numpy as np

def make_windows(series, lookback=168, horizon=1):
    """X[i] = ultimele `lookback` ore, y[i] = urmatoarele `horizon` ore."""
    v = series.values.astype(float)
    n = len(v) - lookback - horizon + 1
    X = np.stack([v[i:i + lookback] for i in range(n)])
    y = np.stack([v[i + lookback:i + lookback + horizon] for i in range(n)])
    first_target = series.index[lookback:lookback + n]
    return X, y, first_target


def test_blocks(day, horizon):
    """Blocuri consecutive de `horizon` ore care acopera ziua de test: lista de (origine, ore_tinta)."""
    day = pd.Timestamp(day).normalize()
    starts = pd.date_range(day, day + pd.Timedelta(hours=23), freq=f"{horizon}h")
    return [(s, pd.date_range(s, periods=horizon, freq="h")) for s in starts]




#2.1
def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    wape = np.sum(np.abs(err)) / np.sum(np.abs(y_true)) * 100
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": mae, "RMSE": rmse, "WAPE_%": wape, "R2": r2}


def evaluate_model(model_name, actuals, preds):
    """actuals = {tip_zi: Series cu 24 de ore reale}
       preds   = {tip_zi: {orizont_h: Series cu 24 de ore prezise}}
       -> DataFrame cu cate un rand pe (tip_zi, orizont)."""
    rows = []
    for day_type, actual in actuals.items():
        for h, pred in preds[day_type].items():
            m = compute_metrics(actual.values, pred.reindex(actual.index).values)
            rows.append({"model": model_name, "zi": day_type, "orizont_h": h, **m})
    return pd.DataFrame(rows)





#2.2
def naive_forecast(series, day, h):
    """Baseline: h=1 -> ora precedenta; h=6 -> ultima valoare vazuta tinuta 6 ore; h=24 -> aceeasi ora de ieri."""
    parts = []
    for start, hours in test_blocks(day, h):
        if h < 24:
            parts.append(pd.Series(series.loc[start - pd.Timedelta(hours=1)], index=hours))
        else:
            parts.append(pd.Series(series.loc[hours - pd.Timedelta(hours=24)].values, index=hours))
    return pd.concat(parts)


def plot_forecasts(model_name, actuals, preds, savepath=None):
    horizons = sorted(next(iter(preds.values())).keys())
    fig, axes = plt.subplots(len(horizons), len(actuals), sharex=True, sharey=True,
                             figsize=(6.5 * len(actuals), 3 * len(horizons)), squeeze=False)
    for j, (day_type, actual) in enumerate(actuals.items()):
        hours = actual.index.hour
        for i, h in enumerate(horizons):
            ax = axes[i][j]
            p = preds[day_type][h].reindex(actual.index)
            ax.plot(hours, actual.values, "k-", lw=2, label="real")
            ax.plot(hours, p.values, "r--", marker="o", ms=3, label=f"predictie {h}h")
            ax.fill_between(hours, actual.values, p.values, color="red", alpha=0.15)
            if 1 < h < 24:
                for b in range(0, 24, h):
                    ax.axvline(b, color="gray", ls=":", lw=0.8)
            mae = np.mean(np.abs(p.values - actual.values))
            ax.set_title(f"{day_type} ({actual.index[0].date()}), orizont {h}h, MAE {mae:.0f}", fontsize=10)
            ax.set_xticks(range(0, 24, 2))
            ax.legend(loc="upper left", fontsize=8)
            if j == 0:
                ax.set_ylabel("traffic_volume")
            if i == len(horizons) - 1:
                ax.set_xlabel("ora din zi")
    fig.suptitle(model_name, fontsize=13)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    plt.show()




