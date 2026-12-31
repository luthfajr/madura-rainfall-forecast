# Rainfall forecasting in Madura: re-implementing GSTARX and a hybrid neural network

One-day-ahead daily rainfall forecasts for four sites on Madura Island, Indonesia. This repo
re-implements the transfer function → GSTARX → hybrid FFNN pipeline of Savira et al. (2025) under a
leakage-free protocol, on the paper's own test window, and compares it with simple baselines.

**Main result:** with only information available the day before, every model lands at about
33 / 19 / 16 / 16 mm RMSE (Bangkalan / Sampang / Pamekasan / Sumenep) on Oct–Dec 2023. That beats
persistence clearly and climatology modestly, but it is 20–120× higher than the paper's reported
0.13–1.51 mm. Neither GSTARX nor the hybrid clearly beats a per-site transfer function with ARMA
errors, and no model foresees the two December 2023 storms.

**Full report:** [`reports/madura_rainfall_report.pdf`](reports/madura_rainfall_report.pdf) (15 pages: data, methods with equations, results, a side-by-side comparison with the paper's numbers and figures, and a discussion of its results). Indonesian version: [`reports/madura_rainfall_report_id.pdf`](reports/madura_rainfall_report_id.pdf).

## Credit
Method and setting from Savira, Permata, Alifah, Setiawan & Putra (2025), "Rainfall Forecasting using
Spatio-Temporal and Neural Network. Study Case: Meteorological Data of Madura Island", *CAUCHY*
10(2), 790–804, https://doi.org/10.18860/cauchy.v10i2.35091 (CC BY-SA 4.0). Their code is not
public, so the method is re-implemented from the paper's description, and small differences from the
original are possible. The three images in `data/paper_figures/` are the paper's Figures 4, 6 and 8, extracted
from its PDF; they and the values read from them (`reports/paper_digitised.csv`) are shared under the
same CC BY-SA 4.0 licence.

## Data
- **Source:** NASA POWER daily point API (MERRA-2 based, ½° × ⅝° grid), downloaded 27 Dec 2026, at the paper's Table 1 coordinates.
- **Period:** 2013-01-01 to 2023-12-31 (4017 days per site, no missing values).
- **Variables:** PRECTOTCORR (rain, mm/day), RH2M (relative humidity at 2 m, %), T2M (temperature at 2 m, °C), WS2M (wind speed at 2 m, m/s).
- **Duplicate site:** Pamekasan and Sumenep fall in the same grid cell (centre 7.0°S, 113.75°E), so their data is identical on every day. All 4 sites are kept so the results line up with the paper's tables; notebook 03 checks that dropping Sumenep changes the other sites' RMSE by ≤ 0.07 mm.

## Method

**Time split**

| Period | Dates | Days | Used for |
|---|---|---|---|
| Fit | 2013-01-01 – 2022-09-30 | 3560 | Fitting models while choosing settings |
| Validation | 2022-10-01 – 2022-12-31 | 92 | Choosing settings (same season as the test, one year earlier) |
| Final training | 2013-01-01 – 2023-09-30 | 3925 | Refitting with the chosen settings (the paper's training period) |
| Test | 2023-10-01 – 2023-12-31 | 92 | Scoring once (the paper's test window) |

**Models** (each forecast uses data up to the day before)

| Model | What it does |
|---|---|
| Persistence | Tomorrow's rain = today's rain |
| Climatology | Mean rain for that day of the year in the training data, 31-day smoothed |
| TF (stage 1) | Per site: OLS regression of rain on lagged humidity, temperature and wind, with the paper's Table 3 lags (same-day lags moved one day earlier) |
| TF + ARMA errors | The same regression with ARMA(p, q) errors, p, q ≤ 2 chosen by AIC: ARMA(2,1) at every site |
| GSTARX(1;1) | Models the TF residuals jointly: each site's residual today from its own and its neighbours' residuals yesterday, with inverse-distance weights, estimated by GLS (SUR) |
| Hybrid (TF + FFNN) | TF forecast + a small neural network (1 hidden layer, 2 ReLU neurons chosen on validation, Adam, 50 epochs, 5 seeds averaged) predicting the residuals |

**Where the paper is ambiguous, my readings are:**
- **TF inputs:** used as levels. The paper differences the weather inputs (the "1" in its ARIMA orders such as (2,1,0)) to identify the lags by pre-whitening, but doesn't say whether the final model uses levels or differences.
- **Same-day lags:** inputs with b = 0 in Table 3 are moved to b = 1 and keep the same number of lags.
- **Hybrid inputs:** the paper's "8 input variables, including lagged residuals and spatial weights" is read as the 4 sites' residuals yesterday plus their 4 spatially weighted values yesterday.
- **Hybrid target:** the network predicts the TF residuals, as in the paper's Figure 3. The alternative reading, the GSTARX residuals, is also possible from §2.3.

## Results

**Test window, Oct–Dec 2023: RMSE (mm/day), best of our models per site in bold**

| Model | Bangkalan | Sampang | Pamekasan | Sumenep |
|---|---|---|---|---|
| Persistence | 42.74 | 23.30 | 19.27 | 19.27 |
| Climatology | 34.16 | 19.88 | 16.99 | 16.99 |
| TF (stage 1) | 34.25 | 19.95 | 16.87 | 16.82 |
| TF + ARMA errors | 33.59 | **18.90** | **15.66** | **15.59** |
| GSTARX | **33.43** | 19.04 | 15.72 | 15.75 |
| Hybrid (TF + FFNN) | 33.56 | 18.92 | 15.69 | 15.66 |
| *Paper TF (Table 4)* | *30.41* | *17.65* | *14.74* | *14.87* |
| *Paper GSTARX (Table 6)* | *1.51* | *0.26* | *0.48* | *0.13* |
| *Paper Hybrid (Table 7)* | *1.36* | *0.39* | *0.68* | *0.41* |
| *Test-window std of rain* | *34.81* | *20.70* | *17.85* | *17.85* |

**Test window: MAE (mm/day)**

| Model | Bangkalan | Sampang | Pamekasan | Sumenep |
|---|---|---|---|---|
| Persistence | 11.60 | 7.94 | 6.98 | 6.98 |
| Climatology | 9.53 | 7.58 | 6.98 | 6.98 |
| TF (stage 1) | 7.95 | 5.91 | 5.51 | 5.43 |
| TF + ARMA errors | 9.28 | 6.35 | 5.57 | **5.09** |
| GSTARX | 7.72 | 5.55 | 5.11 | 5.10 |
| Hybrid (TF + FFNN) | **7.60** | **5.30** | **5.10** | 5.10 |

**Validation window, Oct–Dec 2022: RMSE (mm/day)**

| Model | Bangkalan | Sampang | Pamekasan | Sumenep |
|---|---|---|---|---|
| Persistence | 9.48 | 9.19 | 9.46 | 9.46 |
| Climatology | 7.94 | 8.26 | 8.59 | 8.59 |
| TF (stage 1) | **7.02** | 7.10 | 7.73 | 7.58 |
| TF + ARMA errors | 7.41 | **7.04** | **7.50** | **7.57** |
| GSTARX | 7.54 | 7.36 | 7.85 | 7.77 |
| Hybrid (TF + FFNN) | 7.21 | 7.17 | 7.75 | 7.63 |

Full scores: [`reports/results.csv`](reports/results.csv).

![One-day-ahead forecasts in the test window](reports/figures/08_forecasts_test.png)

**Key findings**
- **Our three models are close to each other.** TF + ARMA, GSTARX and the hybrid are within 0.2 mm RMSE of each other at every site on the test window. All beat persistence clearly and climatology modestly. Neither the spatial stage (GSTARX) nor the neural network clearly beats a per-site TF with ARMA errors: GSTARX is 0.16 mm better at Bangkalan, and TF + ARMA is best at the other three sites.
- **Rankings flip between seasons.** On validation the plain TF beats TF + ARMA at Bangkalan (7.02 vs 7.41 mm), while on test TF + ARMA wins (33.59 vs 34.25 mm). With 92 days per window, gaps of a few tenths of a mm are not stable, so no single "best" model can be named from them.
- **Two storm days dominate RMSE.** 1 and 4 Dec 2023 (216.1 and 249.5 mm at Bangkalan) make up 92–97% of the squared error at Bangkalan for every model except persistence. Without those two days, GSTARX's Bangkalan RMSE falls from 33.43 to 5.76 mm (climatology 8.58 mm): the models add skill on ordinary days but cannot foresee the storms one day ahead.
- **Our forecasts lag the storms.** They peak on 2 and 5 Dec at all four sites, the day after the storms (figure below). The paper's Figure 6 shows forecasts on top of the storms on the same day.
- **The paper's forecasts, read from its figures, sit on the storms.** Notebook 05 reads approximate daily values from the paper's Figures 6 and 8 by image processing. These are estimates from the images; the authors did not publish the numbers. Their RMSE against the observed rain is within about 0.05 mm of the paper's Tables 6 and 7 at every site. At Bangkalan they give 216 and 250 mm on 1 and 4 Dec (actual 216.1 and 249.5 mm), where our GSTARX gives 8.8 and 11.0 mm (figure below). The paper's stage-1 forecasts, read from its Figure 4, still lag the storms like ours (77.1 mm on 2 Dec, ours 83.7 mm; RMSE within 0.05 mm of its Table 4), so the lag disappears only at stage 2.

![One-day-ahead forecasts react the day after a storm](reports/figures/07_gstarx_vs_actual.png)

![GSTARX: our forecasts next to the paper's Figure 6 (estimated values)](reports/figures/11_vs_paper_gstarx.png)

## Notes on the original paper
These observations come from re-implementing the paper. Where a cause is suggested, it remains a hypothesis, because the authors' code is not available.

1. **The text contradicts Table 8.** In Table 8 the hybrid has the lower RMSE only at Bangkalan (1.359 vs 1.514), and GSTARX at the other three sites. Yet the abstract says the hybrid improved Sampang, Pamekasan and Sumenep. §3.3 says it improved all four sites. §3.4 says GSTARX is lower at all locations, and the conclusion repeats the abstract's reversed claim.
2. **The GSTARX and hybrid errors could not be reproduced.**
   - The paper's first stage is reproduced: our TF + ARMA is within 5–11% of its Table 4.
   - The paper's GSTARX errors (0.13–1.51 mm) are under 5% of the test window's standard deviation (17.9–34.8 mm), and 20–120× below our GSTARX.
   - Even a deliberately leaky version of our GSTARX, given *same-day* neighbour residuals, only brings the error down to 17.25 / 2.47 / 5.07 / 4.58 mm, still 10–36× above the paper.
   - A possible cause is test-day information entering the residual forecast, for example a residual computed from the day's actual rain.
3. **No forecast lag.** In the paper's Figure 6 the forecasts hit the 1 and 4 Dec storms on the same day, which a forecast made from the previous day's data cannot do. Values read from that figure (notebook 05, estimates) put the Bangkalan forecasts at about 216 and 250 mm on those days, while the paper's own stage-1 forecasts in its Figure 4 peak the day after.
4. **Pamekasan = Sumenep.** The two sites are 55 km apart but in the same MERRA-2 grid cell, so the "four-location" model has three distinct series. Sumenep gives its largest weight (0.50) to Pamekasan, an exact copy of itself, and has the paper's lowest GSTARX RMSE (0.127). That would fit a model that sees same-day information.
5. **Table 2 distances don't match Table 1 coordinates.** Distances between pairs without Sumenep agree within 0.8 km, but the three pairs with Sumenep are 6–10 km shorter in Table 2 than the coordinates give. The paper's W follows correctly from Table 2. Using it instead of ours changes our results by at most 0.003 mm, so the mismatch is a consistency error with no effect on the low errors.
6. **Same-day weather inputs.** Table 3 has b = 0 (same-day input) for four inputs: Sampang T2M, Pamekasan T2M, Sumenep RH2M and Sumenep T2M. Today's weather is not known when forecasting today's rain. In our test the effect is small (for example Sampang validation RMSE 7.10 → 6.42 mm), and in a real forecast those values are not yet available.
7. **Evaluation.**
   - The best model is chosen by its RMSE on the test set (§2.3, §3.4) instead of on a separate validation period.
   - There are no baselines, and RMSE is the only metric.
   - The 92-day test window is dominated by two storm days.
8. **Minor details.**
   - The hybrid's inputs are said to include "spatial weights", which are constants.
   - Table 5 (AICC) lists MA terms for order selection, although GSTAR has no MA part.
   - The paper calls the sites "stations", but the data are gridded reanalysis values.

## Leakage rules
1. **Split by time.** Fit ≤ 30 Sep 2022 → validate on Oct–Dec 2022 → refit ≤ 30 Sep 2023 → test on Oct–Dec 2023, once.
2. **Every input is known by the end of day t−1.**
   - Weather enters at lag ≥ 1: Table 3's b = 0 becomes b = 1, keeping the same number of lags.
   - GSTAR and the hybrid use u(t−1) and W·u(t−1).
   - u(t−1) = y(t−1) − TF prediction for t−1, and both parts are known by the end of day t−1.
3. **Fit everything on training rows only.** That covers the TF regressions, GSTAR coefficients, error covariance, scaler, neural network and climatology.
4. **ARMA forecasts are one step ahead with frozen parameters.** `results.apply(full_series)` keeps the fitted parameters and filters through the data, so each prediction uses only past values.
5. **Choose settings on validation, never on test.** The ARMA order is chosen by AIC on the fit period, and the hidden size by validation RMSE.
6. **No `early_stopping=True` in scikit-learn's MLP.** It holds out a random (shuffled) slice of the training data.
7. **Sanity check.** Forecasts made from the previous day's data react the day after a spike. A forecast that catches a spike on the same day means a leak.

## Limitations
- **Data:** gridded reanalysis with 3 distinct grid cells; rain-gauge records would be closer to ground truth. The weather inputs are the previous day's observations, whereas an operational system would use weather forecasts.
- **Evaluation:** one 92-day test window, in which two storm days dominate RMSE (MAE is also reported). Differences of a few tenths of a mm between models are within season-to-season noise.
- **Faithfulness to the paper:** some details are ambiguous (see "Method"), and the GSTARX order selection (p = 1) and the TF lags are taken from the paper without re-identifying them on this data.
- **Scope:** point forecasts only; no rain/no-rain classification or probabilistic forecasts.

## How to run
Windows, Command Prompt (Python 3.13):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Then run the notebooks in order with **Kernel → Restart & Run All**: `01` → `02` → `03` → `04` → `05`. Notebooks 03–05 read the forecasts saved by the earlier ones in `reports/preds/`. The data is already in `data/raw/`; notebook 01 downloads it only if a file is missing. No GPU is needed; the slowest step (the ARMA order search in 02) takes about 1.5 minutes. On other systems or package versions, the TF + ARMA scores can differ by a few hundredths of a mm (numerical optimiser); all other scores are reproduced exactly.

## Repository structure
```
madura-rainfall-forecast/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                      # 4 CSVs from NASA POWER
│   └── paper_figures/            # the paper's Figures 4, 6 and 8 (CC BY-SA 4.0)
├── notebooks/
│   ├── 01_data_eda.ipynb         # data download, EDA, weather inputs
│   ├── 02_baselines_tf.ipynb     # persistence, climatology, TF, TF + ARMA
│   ├── 03_gstarx.ipynb           # spatial weights, GSTARX(1;1), leakage demo
│   ├── 04_hybrid_comparison.ipynb  # hybrid FFNN, final comparison, figures
│   └── 05_comparison_paper_figures.ipynb  # values read from the paper's figures, side-by-side plots
├── src/
│   ├── data.py                   # download_power()
│   ├── utils.py                  # settings, features, metrics, weights, I/O, plot style
│   ├── models.py                 # TF, GSTARX, hybrid FFNN
│   └── digitise.py               # reads daily values from the paper's figures
└── reports/
    ├── figures/                  # 01–13 PNGs
    ├── preds/                    # forecasts per model (CSV)
    ├── results.csv               # validation and test scores
    ├── paper_digitised.csv       # paper's forecasts read from its figures (estimates)
    ├── madura_rainfall_report.pdf     # written report (English)
    └── madura_rainfall_report_id.pdf  # written report (Indonesian)
```

## Acknowledgement
The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research
Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth
Science Division. Data accessed through the POWER daily API on 2026/12/27.
