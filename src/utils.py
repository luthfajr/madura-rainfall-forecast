# src/utils.py: shared settings and helpers for all notebooks
import numpy as np, pandas as pd

# Sites and coordinates (paper, Table 1)
SITES = {
    "bangkalan": (-7.0284, 112.7431), "sampang": (-7.1919, 113.2512),
    "pamekasan": (-7.1620, 113.4847), "sumenep": (-6.9139, 113.9173),
}
NAMES = list(SITES)
WEATHER = ["RH2M", "T2M", "WS2M"]

# Time split. Test = the paper's window. Validation = the same season one year earlier.
FIT_END = "2022-09-30"                        # fit here when choosing settings ...
VAL = slice("2022-10-01", "2022-12-31")       # ... and score here (validation)
TRAIN_END = "2023-09-30"                      # paper's training end: refit here ...
TEST = slice("2023-10-01", "2023-12-31")      # ... and score here once (test)

# Transfer-function input lags from the paper's Table 3: (b, s) per site and input; r = 0 everywhere.
# Input x enters at lags b, b+1, ..., b+s.
TF_ORDERS = {
    "bangkalan": {"RH2M": (1, 0), "T2M": (1, 0), "WS2M": (1, 0)},
    "sampang":   {"RH2M": (2, 0), "T2M": (0, 2), "WS2M": (1, 0)},
    "pamekasan": {"RH2M": (1, 0), "T2M": (0, 2), "WS2M": (2, 0)},
    "sumenep":   {"RH2M": (0, 9), "T2M": (0, 2), "WS2M": (1, 0)},
}


def load_all(path="../data/raw"):
    """Dict site -> daily DataFrame (PRECTOTCORR, RH2M, T2M, WS2M)."""
    return {s: pd.read_csv(f"{path}/{s}.csv", index_col="date", parse_dates=True).asfreq("D")
            for s in SITES}


def tf_lags(b, s, move_same_day=True):
    """Lags used for one input. move_same_day=True moves a same-day start (b = 0) to b = 1."""
    start = max(b, 1) if move_same_day else b
    return list(range(start, start + s + 1))


def tf_design(df, site, move_same_day=True):
    """Lagged weather inputs for one site, following Table 3."""
    cols = {}
    for var, (b, s) in TF_ORDERS[site].items():
        for k in tf_lags(b, s, move_same_day):
            cols[f"{var}_l{k}"] = df[var].shift(k)          # shift(k) = value k days earlier
    return pd.DataFrame(cols, index=df.index)


def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
def mae(y, p):  return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def haversine_km(a, b):
    """Great-circle distance in km between two (lat, lon) points."""
    la1, lo1, la2, lo2 = map(np.radians, (*a, *b))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def inverse_distance_weights(coords):
    """Distance matrix D (km) and row-normalised inverse-distance weights W (zero diagonal)."""
    names = list(coords)
    D = np.array([[haversine_km(coords[i], coords[j]) for j in names] for i in names])
    inv = np.zeros_like(D)
    off = ~np.eye(len(names), dtype=bool)
    inv[off] = 1 / D[off]
    W = inv / inv.sum(axis=1, keepdims=True)
    return pd.DataFrame(D, names, names), pd.DataFrame(W, names, names)


def score_table(actual, preds, window):
    """RMSE and MAE per model and site over a date window. preds: dict name -> DataFrame (sites)."""
    rows = []
    for model, p in preds.items():
        for s in actual.columns:
            a, f = actual.loc[window, s], p.loc[window, s]
            rows.append({"model": model, "site": s, "RMSE": rmse(a, f), "MAE": mae(a, f)})
    return pd.DataFrame(rows)


def save_preds(name, df, path="../reports/preds"):
    import os; os.makedirs(path, exist_ok=True)
    df.to_csv(f"{path}/{name}.csv")


def load_preds(path="../reports/preds"):
    import glob, os
    return {os.path.basename(f)[:-4]: pd.read_csv(f, index_col="date", parse_dates=True)
            for f in sorted(glob.glob(f"{path}/*.csv"))}


# ---------- Plot style: call set_style() once at the top of every notebook ----------
MODEL_COLORS = {"Actual": "black", "Persistence": "#999999", "Climatology": "#8c6d31",
                "TF": "#1f77b4", "TF-ARMA": "#17becf", "GSTARX": "#d62728", "Hybrid": "#2ca02c"}


def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "legend.frameon": False})


def pivot_scores(scores, metric="RMSE", models=None):
    """Wide table: rows = models, columns = (window, site), sites in the usual order."""
    t = scores.pivot_table(index="model", columns=["window", "site"], values=metric)
    windows = [w for w in ["val", "test"] if w in t.columns.get_level_values(0)]
    t = t.reindex(columns=pd.MultiIndex.from_product([windows, NAMES]))
    return t.reindex(models) if models else t