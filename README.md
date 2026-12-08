# A new recurrent neural network for forecasting seasonal time series

Code and data for the paper

> Bas, E., Grosan, C., & Egrioglu, E. *A new recurrent neural network for forecasting seasonal time series.*

The repository contains the Python implementation of the proposed recurrent neural network
(trained by particle swarm optimization with the weighted mean square error objective), the
eleven benchmark methods, the complete experimental and statistical evaluation pipeline, and the
30 real-world seasonal time series used in the paper.

## Web application

**https://erole1977.github.io/SRANN/** – interactive version of the proposed network that runs entirely in the
browser. It contains the 30 data sets of the paper and reproduces the published results exactly (the same
random number generator as NumPy – PCG64 with SeedSequence – and the same seeds are used), and it can be applied
to new seasonal time series (paste the data or load a CSV file). The application is the single file `index.html`.

## Contents

| File / folder | Description |
|---|---|
| `SLTANN_CIF_Experiment.py` | Complete experiment: proposed network, ablation variants, benchmarks, statistical tests and Excel report |
| `SLTANN_Data.xlsx` | The 30 time series in the format read by the script (sheet `Series`) |
| `data/csv/` | One CSV file per series (`t`, `period` where available, `value`, `part` = train / validation / test) |
| `data/series_info.csv` | Name, group, seasonal period, length and train / validation / test sizes of every series |
| `requirements.txt` | Python packages |
| `index.html` | Web application (served by GitHub Pages) |

## Data

| Group | Series | Frequency (s) | Training obs.* | Test obs. (h) |
|---|---|---|---|---|
| CIF2016 | ts49–ts72: the 24 real series of the CIF 2016 time series forecasting competition (banking domain) | Monthly (12) | 22–78 | 6 or 12 (official horizons) |
| Classical | AustralianBeer – Australian quarterly beer consumption, 1956:Q1–1994:Q1 | Quarterly (4) | 145 | 8 |
| Classical | LogAirPassengers – logarithm of the Box–Jenkins airline passengers, 1949:M1–1959:M11 | Monthly (12) | 119 | 12 |
| Classical | AnkaraSO2 – Ankara air pollution (SO2), 1994:M3–2005:M4 | Monthly (12) | 122 | 12 |
| Classical | TurkeyElectricity – Turkey electricity consumption, 2002:M1–2013:M12 | Monthly (12) | 132 | 12 |
| Classical | GiresunPressure – Giresun (Turkey) air pressure, 1990:M1–2021:M11 | Monthly (12) | 371 | 12 |
| Classical | GiresunTemperature – Giresun (Turkey) air temperature, 1990:M1–2021:M11 | Monthly (12) | 371 | 12 |

\*including the validation observations: the last *h* training observations form the validation set.

CIF 2016 data: Štěpnička, M., & Burda, M. (2017). On the results and observations of the time
series forecasting competition CIF 2016. *2017 IEEE International Conference on Fuzzy Systems
(FUZZ-IEEE)*, 1–6. The CIF 2016 series have no calendar dates; they are indexed by `t`.

## Methods

* **Proposed** – the proposed recurrent network (WMSE objective, PSO with early stopping and re-starting); lag *p* chosen from 1..*s* on the validation set.
* **Ablation variants** – Proposed-MSE (MSE objective), Proposed-MNM (β = 1, multiplicative neuron part only), Proposed-ES (β = 0, smoothing part only).
* **Statistical** – Naive, seasonal naive, ETS (AICc selection), seasonal ARIMA (KPSS / seasonal-strength differencing, stepwise AICc), Theta.
* **Machine / deep learning** – MLP, SRNN, LSTM, GRU (PyTorch), Pi-Sigma ANN (same PSO), XGBoost.

Two protocols are evaluated: one-step-ahead (actual lagged values, fixed parameters) and
multi-step-ahead (recursive forecasts from the forecast origin). Stochastic methods are run 30
times; the median test error is used per series. Comparisons are series-wise
(wins/ties/losses, sign test, Wilcoxon signed-rank test with Holm adjustment, Friedman /
Nemenyi tests, run-level Mann–Whitney tests) on sMAPE and MASE.

## How to run

**Google Colab** (no installation needed): upload `SLTANN_CIF_Experiment.py` and `SLTANN_Data.xlsx`
to the same folder (preferably in Google Drive) and run

```python
from google.colab import drive; drive.mount('/content/drive')
%run /content/drive/MyDrive/<folder>/SLTANN_CIF_Experiment.py
```

**Local Python**:

```bash
pip install -r requirements.txt
python SLTANN_CIF_Experiment.py
```

Results are written to `SLTANN_Results/SLTANN_Results.xlsx` next to the data file (sheet
`Headline_sMAPE` first; figures in sheet `Figures` and folder `figures`). An interrupted run can
be restarted with the same command; finished series are read from `SLTANN_Results/checkpoints`.
Set `QUICK_TEST = True` at the top of the script for a short check of the whole pipeline.

All settings (number of runs, PSO parameters, methods, data file name) are at the top of the
script. The column `SeedIndex` in `SLTANN_Data.xlsx` fixes the random seeds of each series, so
the published results are reproduced exactly; leave it empty for new series.

## Using your own data

Add a row to sheet `Series` of `SLTANN_Data.xlsx`: `Name`, `Group`, `Period` (seasonal period),
`Horizon` (test length), `TrainLength`, then the training values followed by the test values in
columns `v1, v2, ...`.

## Citation

If you use this code or data, please cite the paper above.
