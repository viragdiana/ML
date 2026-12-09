import pandas as pd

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