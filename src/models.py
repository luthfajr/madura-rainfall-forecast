# src/models.py: the paper's three stages (transfer function -> GSTARX -> hybrid FFNN), leakage-safe
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from src.utils import NAMES, tf_design

START = "2013-01-15"   # the longest input lag is 10 days, so drop the first two weeks


# ---------- Stage 1: transfer function without a noise model (paper eq. 3) ----------
def tf_stage1(d, Y, fit_end, move_same_day=True):
    """Per site: OLS of rain on lagged weather (Table 3 lags). Fit up to fit_end.
    Returns (yhat for every date from START, dict of fitted models)."""
    yhat, models = {}, {}
    for s in NAMES:
        X = tf_design(d[s], s, move_same_day).loc[START:]
        models[s] = LinearRegression().fit(X.loc[:fit_end], Y[s].loc[START:fit_end])
        yhat[s] = pd.Series(models[s].predict(X), index=X.index)
    return pd.DataFrame(yhat), models


# ---------- Stage 2: GSTAR(1;1) on the stage-1 residuals (paper eq. 6) ----------
def gstar_regressors(U, W, same_day_nbr=False):
    """For each site i: own residual yesterday u_i(t-1), and neighbours' weighted residual
    (W u)_i(t-1). same_day_nbr=True uses (W u)_i(t) instead: a LEAK, for the demo only."""
    V = pd.DataFrame(U.values @ W.T, index=U.index, columns=U.columns)  # row t = W u(t)
    own = U.shift(1)
    nbr = V if same_day_nbr else V.shift(1)
    return own, nbr


def fit_gstar(U, W, method="gls", same_day_nbr=False):
    """Estimate phi0 (own lag) and phi1 (spatial lag) per site, no intercept.
    method='ols': one regression per site. method='gls': feasible GLS / SUR, which also
    uses the correlation of the errors across sites (the paper's 'GSTAR-GLS').
    Returns a DataFrame with phi0, phi1 and their t-values."""
    own, nbr = gstar_regressors(U, W, same_day_nbr)
    ok = own.notna().all(axis=1) & nbr.notna().all(axis=1)
    y = U[ok].values
    Z = [np.column_stack([own[ok].iloc[:, i], nbr[ok].iloc[:, i]]) for i in range(U.shape[1])]
    N, T = len(Z), len(y)
    # Step 1: OLS per site
    b = [np.linalg.lstsq(Z[i], y[:, i], rcond=None)[0] for i in range(N)]
    E = np.column_stack([y[:, i] - Z[i] @ b[i] for i in range(N)])
    S = E.T @ E / T                                       # error covariance across sites
    if method == "ols":
        se = [np.sqrt(np.diag(S[i, i] * np.linalg.inv(Z[i].T @ Z[i]))) for i in range(N)]
        beta, se = np.array(b), np.array(se)
    else:
        # Step 2: GLS on the stacked system, weighting by the inverse error covariance
        Si = np.linalg.inv(S)
        A = np.block([[Si[i, j] * Z[i].T @ Z[j] for j in range(N)] for i in range(N)])
        c = np.concatenate([sum(Si[i, j] * Z[i].T @ y[:, j] for j in range(N)) for i in range(N)])
        beta = np.linalg.solve(A, c).reshape(N, 2)
        se = np.sqrt(np.diag(np.linalg.inv(A))).reshape(N, 2)
    return pd.DataFrame({"phi0": beta[:, 0], "phi1": beta[:, 1],
                         "t_phi0": beta[:, 0] / se[:, 0], "t_phi1": beta[:, 1] / se[:, 1]},
                        index=U.columns)


def predict_gstar(U, W, params, same_day_nbr=False):
    """One-step-ahead residual forecasts u_hat(t) for every date (uses data up to t-1)."""
    own, nbr = gstar_regressors(U, W, same_day_nbr)
    return own * params["phi0"].values + nbr * params["phi1"].values


# ---------- Stage 3: hybrid, FFNN on the residuals (paper section 2.3, Figure 3) ----------
def nn_inputs(U, W):
    """8 inputs per day: every site's residual yesterday (4) and its spatial lag yesterday (4)."""
    V = pd.DataFrame(U.values @ W.T, index=U.index, columns=[f"Wu_{c}" for c in U.columns])
    return pd.concat([U.add_prefix("u_"), V], axis=1).shift(1)


def fit_predict_ffnn(U, W, fit_end, pred_idx, hidden, seeds=range(5)):
    """Train on dates <= fit_end, predict residuals for pred_idx; average over seeds."""
    X = nn_inputs(U, W).dropna()
    Xtr, Ttr = X.loc[:fit_end], U.loc[X.index].loc[:fit_end]
    outs = []
    for seed in seeds:
        net = make_pipeline(StandardScaler(),        # scaler is fit on training rows only
                            MLPRegressor(hidden_layer_sizes=(hidden,), activation="relu",
                                         solver="adam", max_iter=50,   # 50 epochs, as in the paper
                                         early_stopping=False, random_state=seed))
        outs.append(net.fit(Xtr, Ttr).predict(X.loc[pred_idx]))
    return pd.DataFrame(np.mean(outs, axis=0), index=pred_idx, columns=U.columns)