# -*- coding: utf-8 -*-
"""
SLTANN_CIF_Experiment.py
========================================================================================
Comparison of the proposed seasonal recurrent neural network (SLTANN, "A new recurrent
neural network for forecasting seasonal time series") with statistical, machine
learning and deep learning benchmarks on the CIF 2016 data (72 series) and on the six
data sets of the manuscript. Both ONE-STEP-AHEAD (rolling origin, no re-estimation) and
MULTI-STEP-AHEAD (recursive, from the forecast origin; official CIF protocol) forecasts
are evaluated. The analysis focuses on series-wise success counts (win/tie/loss).

KULLANIM (Google Colab)
-----------------------
1) Bu dosyayi ve "SLTANN_Data.xlsx" dosyasini AYNI klasore yukleyin
   (tercihen Google Drive: kopma olursa ara sonuclar kaybolmaz).
2) Hucrede calistirin:
       %run /content/drive/MyDrive/KLASOR/SLTANN_CIF_Experiment.py
   veya
       !python /content/drive/MyDrive/KLASOR/SLTANN_CIF_Experiment.py
   Drive'i baglamak icin once:  from google.colab import drive; drive.mount('/content/drive')
3) Sonuclar veri dosyasinin yanindaki "SLTANN_Results" klasorune yazilir.
   Ana cikti: SLTANN_Results/SLTANN_Results.xlsx
   Islem yarida kalirsa ayni komutu tekrar calistirin: tamamlanan seriler atlanir.

Ilk denemede QUICK_TEST = True yaparak tum zinciri birkac dakikada kontrol edebilirsiniz.
Ek paket kurulumu gerekmez (numpy, scipy, pandas, statsmodels, scikit-learn, torch,
xgboost, numba, matplotlib, openpyxl Colab'da hazir gelir). Bir paket yoksa ilgili yontem
uyari verilerek atlanir; program durmaz.
========================================================================================
"""

# ======================================================================================
# 0. USER SETTINGS  (Kullanici ayarlari)
# ======================================================================================
DATA_FILE = 'SLTANN_Data.xlsx'        # data file name or full path (veri dosyasi)
OUTPUT_FOLDER_NAME = 'SLTANN_Results'  # created next to the data file
N_RUNS = 30                            # independent runs for stochastic methods
QUICK_TEST = False                     # True -> 4 series, 3 runs, short training (pipeline check)
SERIES_TO_RUN = None                   # None = all series; or e.g. ['ts1', 'ts2', 'AustralianBeer']
N_JOBS = 'auto'                        # parallel series; 'auto' = number of CPU cores; 1 = sequential
BASE_SEED = 12345
ALPHA = 0.05                           # significance level of all tests
USE_NUMBA = True                       # numba acceleration for the proposed network (auto-checked)

# Methods to run (comment out to skip). Proposed-* rows are the ablation variants.
METHODS_TO_RUN = [
    'Proposed',        # proposed network, WMSE objective (manuscript)
    'Proposed-MSE',    # ablation: MSE objective instead of WMSE
    'Proposed-MNM',    # ablation: beta = 1 -> only the multiplicative-neuron part (xi_t)
    'Proposed-ES',     # ablation: beta = 0 -> only the exponential-smoothing part (zeta_t)
    'Naive', 'SNaive', 'ETS', 'ARIMA', 'Theta',
    'MLP', 'SRNN', 'LSTM', 'GRU', 'PS-ANN', 'XGBoost',
]

# ---- Proposed network / PSO settings, exactly as written in the manuscript -------------
PSO_PN = 30                 # pn
PSO_MAXITR = 1000           # maxitr
PSO_VMAPS = 1.0             # vmaps
PSO_IW = (0.4, 0.9)         # [iw1, iw2]           Eq. (10)
PSO_C1 = (1.0, 2.0)         # [c1_initial, c1_final] Eq. (11)  (manuscript, Step 3)
PSO_C2 = (1.0, 2.0)         # [c2_initial, c2_final] Eq. (12)  (manuscript, Step 3)
PSO_RSP = 30                # Rsp : re-starting index (Step 10: restart when rsc > Rsp)
PSO_FIL = 20                # Fil : failure index (Step 11: stop when esc > Fil)
PSO_TOL = 1e-3              # Eq. (14) threshold
INIT_WB = (-1.0, 1.0)       # Step 6: weights and biases ~ U[-1, 1]
INIT_SMOOTH = (0.0, 1.0)    # Step 6: alpha1, alpha2, alpha3, beta ~ U[0, 1]
INIT_VEL = (0.0, 1.0)       # Step 6: velocities ~ U[0, 1]

# ---- Benchmark settings ---------------------------------------------------------------
RNN_EPOCHS = 300            # SRNN / LSTM / GRU (Adam, full batch)
RNN_LR = 0.01
XGB_TREES = 200
MIN_FIT_POINTS = 3          # minimum fitted points for the proposed network (n_fit >= p + s + 3)
# Differencing of the series before the proposed network is applied: (D, d) = seasonal and first
# difference orders. All feasible options are compared on the validation set together with p.
PROPOSED_TRANSFORMS = [(0, 0)]          # manuscript method; e.g. [(0, 0), (1, 0), (1, 1)] to let validation choose
MIN_SAMPLES = 6             # minimum training patterns for lag-based models

# ======================================================================================
# 1. IMPORTS
# ======================================================================================
import os, sys, time, glob, math, pickle, warnings, traceback, builtins, platform
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

warnings.filterwarnings('ignore')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import matplotlib
try:
    matplotlib.use('Agg')
except Exception:
    pass
import matplotlib.pyplot as plt

HAS_TORCH = HAS_XGB = HAS_SM = HAS_SK = HAS_NUMBA = False
try:
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    HAS_TORCH = True
except Exception:
    pass
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    pass
try:
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import kpss
    from statsmodels.tsa.seasonal import STL
    HAS_SM = True
except Exception:
    pass
try:
    from sklearn.neural_network import MLPRegressor
    HAS_SK = True
except Exception:
    pass
try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    pass

PROTOCOLS = ['OneStep', 'MultiStep']
METRICS = ['sMAPE', 'MASE', 'RMSE', 'MAPE']
ANALYSIS_METRICS = ['sMAPE', 'MASE']
CONTROL = 'Proposed'
REAL_GROUPS = ['CIF2016', 'Classical', 'CIF-B', 'Paper']   # groups that hold real-world series (analysis set "Real")
ABLATIONS = ['Proposed-MSE', 'Proposed-MNM', 'Proposed-ES']


# ======================================================================================
# 2. GENERAL HELPERS
# ======================================================================================
def smape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    den = np.abs(a) + np.abs(f)
    r = np.where(den == 0, 0.0, 2.0 * np.abs(a - f) / np.where(den == 0, 1.0, den))
    return 100.0 * float(np.mean(r))


def mape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    if np.any(a == 0):
        return np.nan
    return 100.0 * float(np.mean(np.abs((a - f) / a)))


def rmse(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mase(a, f, y_train, s):
    a, f, y = np.asarray(a, float), np.asarray(f, float), np.asarray(y_train, float)
    m = s if len(y) > s else 1
    scale = np.mean(np.abs(y[m:] - y[:-m]))
    if not np.isfinite(scale) or scale == 0:
        return np.nan
    return float(np.mean(np.abs(a - f)) / scale)


def all_metrics(a, f, y_train, s):
    return {'sMAPE': smape(a, f), 'MASE': mase(a, f, y_train, s), 'RMSE': rmse(a, f), 'MAPE': mape(a, f)}


def sig(z):
    """Logistic function 1/(1+exp(-z)) written without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def minmax(y_fit):
    mn, mx = float(np.min(y_fit)), float(np.max(y_fit))
    sc = mx - mn if mx > mn else 1.0
    return mn, sc


def lagmat(x, p):
    """X[i, j] = x[i + p - 1 - j] (lag j+1), target x[i + p]."""
    x = np.asarray(x, float)
    n = len(x)
    X = np.column_stack([x[p - 1 - j:n - 1 - j] for j in range(p)]) if n > p else np.zeros((0, p))
    return X, x[p:]


def lag_forecasts(predict_fn, hist, fut, p):
    """One-step forecasts (actual lags of the evaluation period are used, no re-estimation)
    and recursive multi-step forecasts from the forecast origin, for lag-input models."""
    full = np.concatenate([hist, fut])
    X, _ = lagmat(full, p)
    one = np.asarray(predict_fn(X[-len(fut):]), float).ravel()
    buf = list(hist)
    multi = []
    for _ in range(len(fut)):
        xin = np.array(buf[-p:][::-1], float)[None, :]
        v = float(np.asarray(predict_fn(xin), float).ravel()[0])
        multi.append(v)
        buf.append(v)
    return one, np.array(multi)


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out


def safe_name(s):
    return ''.join(ch if (ch.isalnum() or ch in '-_.') else '_' for ch in str(s))


# ======================================================================================
# 3. PARTICLE SWARM OPTIMIZATION (manuscript Steps 3-11)
# ======================================================================================
def pso_minimize(fitness, dim, rng, C, init_fn, clip_idx=None):
    """PSO exactly as in the manuscript:
       Eq.(7)-(9) velocity/position update, Eq.(10)-(12) time-varying w, c1, c2,
       Eq.(13) clipping of smoothing/combination parameters to [0,1],
       Step 10 re-starting strategy (rsc > Rsp), Step 11 early stopping (esc > Fil)."""
    pn, maxitr, vmaps = C['pso_pn'], C['pso_maxitr'], C['pso_vmaps']
    iw1, iw2 = C['pso_iw']
    c1i, c1f = C['pso_c1']
    c2i, c2f = C['pso_c2']
    A = init_fn(rng, pn)
    V = rng.uniform(C['init_vel'][0], C['init_vel'][1], (pn, dim))
    f = np.nan_to_num(fitness(A), nan=np.inf, posinf=np.inf)
    pbest, fp = A.copy(), f.copy()
    k = int(np.argmin(f))
    gbest, fg = A[k].copy(), float(f[k])
    rsc = esc = 0
    f_prev = fg
    it = 0
    for it in range(1, maxitr + 1):
        w = (iw1 - iw2) * (maxitr - it) / maxitr + iw2                     # Eq. (10)
        c1 = (c1f - c1i) * it / maxitr + c1i                                # Eq. (11)
        c2 = (c2i - c2f) * (maxitr - it) / maxitr + c2f                     # Eq. (12)
        r1, r2 = rng.random((pn, dim)), rng.random((pn, dim))
        V = w * V + c1 * r1 * (pbest - A) + c2 * r2 * (gbest[None, :] - A)  # Eq. (7)
        V = np.clip(V, -vmaps, vmaps)                                       # Eq. (8)
        A = A + V                                                           # Eq. (9)
        if clip_idx is not None:
            A[:, clip_idx] = np.clip(A[:, clip_idx], 0.0, 1.0)              # Eq. (13)
        rsc += 1                                                            # Step 10
        if rsc > C['pso_rsp']:
            A = init_fn(rng, pn)
            V = rng.uniform(C['init_vel'][0], C['init_vel'][1], (pn, dim))
            rsc = 0
        f = np.nan_to_num(fitness(A), nan=np.inf, posinf=np.inf)            # Step 9
        imp = f <= fp
        pbest[imp], fp[imp] = A[imp], f[imp]
        k = int(np.argmin(f))
        if f[k] < fg:
            gbest, fg = A[k].copy(), float(f[k])
        # Step 11, Eq. (14): relative improvement of the global best fitness
        if fg <= 0 or not np.isfinite(fg):
            rel = 0.0
        else:
            rel = (f_prev - fg) / fg
        esc = esc + 1 if rel < C['pso_tol'] else 0
        f_prev = fg
        if esc > C['pso_fil']:
            break
    return gbest, fg, it


# ======================================================================================
# 4. THE PROPOSED NETWORK (manuscript Eq. 1-3 and 6)
#    parameter vector: [w_1..w_p, b_1..b_p, alpha1, alpha2, alpha3, beta]   (2p + 4)
#    xi_t   = 1 / (1 + exp( prod_j (w_j x_{t-j} + b_j) ))                         Eq.(1)
#    zeta_t = a3(a1 x_{t-1} + (1-a1) xhat_{t-1}) + (1-a3)(a2 x_{t-s} + (1-a2) xhat_{t-s})  Eq.(2)
#    xhat_t = beta xi_t + (1-beta) zeta_t                                         Eq.(3)
#    mode 0: full network, mode 1: beta = 1 (only xi), mode 2: beta = 0 (only zeta)
# ======================================================================================
def _sltann_xhat_np(A, x, p, s, mode):
    """Network outputs for a batch of parameter vectors (P x (2p+4)) on series x.
       The first p+s outputs are set to the observations (start-up values)."""
    A = np.atleast_2d(A)
    P, n, st = A.shape[0], len(x), p + s
    W, B = A[:, :p], A[:, p:2 * p]
    a1, a2, a3, be = A[:, 2 * p], A[:, 2 * p + 1], A[:, 2 * p + 2], A[:, 2 * p + 3]
    if mode == 1:
        be = np.ones(P)
    elif mode == 2:
        be = np.zeros(P)
    xh = np.empty((P, n))
    xh[:, :st] = x[:st]
    if n > st:
        L = np.column_stack([x[st - 1 - j:n - 1 - j] for j in range(p)])     # (T, p)
        z = np.prod(W[:, None, :] * L[None, :, :] + B[:, None, :], axis=2)   # (P, T)
        xi = sig(-z)                                                          # Eq. (1)
        for t in range(st, n):
            zeta = a3 * (a1 * x[t - 1] + (1 - a1) * xh[:, t - 1]) + \
                   (1 - a3) * (a2 * x[t - s] + (1 - a2) * xh[:, t - s])       # Eq. (2)
            xh[:, t] = be * xi[:, t - st] + (1 - be) * zeta                  # Eq. (3)
    return xh


def _sltann_fitness_np(A, x, p, s, mode, weighted):
    """WMSE (Eq. 6) or MSE on the training data; t = 1..n, start-up errors are zero."""
    n, st = len(x), p + s
    xh = _sltann_xhat_np(A, x, p, s, mode)
    e = (xh[:, st:] - x[None, st:]) ** 2
    wts = (np.arange(st, n) + 1.0) / n if weighted else np.ones(n - st)
    return np.sum(e * wts[None, :], axis=1) / n


def _sltann_fitness_loop(A, x, p, s, mode, weighted):
    """Same as _sltann_fitness_np, written with loops for numba compilation."""
    P = A.shape[0]
    n = x.shape[0]
    st = p + s
    out = np.empty(P)
    xh = np.empty(n)
    for k in range(P):
        a1 = A[k, 2 * p]
        a2 = A[k, 2 * p + 1]
        a3 = A[k, 2 * p + 2]
        be = A[k, 2 * p + 3]
        if mode == 1:
            be = 1.0
        elif mode == 2:
            be = 0.0
        for t in range(st):
            xh[t] = x[t]
        acc = 0.0
        for t in range(st, n):
            z = 1.0
            for j in range(p):
                z *= A[k, j] * x[t - 1 - j] + A[k, p + j]
            xi = 0.5 * (1.0 + math.tanh(-0.5 * z))
            zeta = a3 * (a1 * x[t - 1] + (1.0 - a1) * xh[t - 1]) + \
                (1.0 - a3) * (a2 * x[t - s] + (1.0 - a2) * xh[t - s])
            v = be * xi + (1.0 - be) * zeta
            xh[t] = v
            e = (v - x[t]) ** 2
            if weighted:
                acc += e * (t + 1.0) / n
            else:
                acc += e
        out[k] = acc / n
    return out


def get_sltann_fitness():
    """Returns the numba-compiled fitness if it is available and verified, else numpy."""
    cache = getattr(builtins, '_SLTANN_KERNEL_CACHE', None)
    if cache is not None:
        return cache
    f = _sltann_fitness_np
    if USE_NUMBA and HAS_NUMBA:
        try:
            nb = njit(cache=False)(_sltann_fitness_loop)
            rng = np.random.default_rng(0)
            x = rng.random(40)
            A = rng.uniform(-1, 1, (5, 2 * 3 + 4))
            A[:, 6:] = rng.random((5, 4))
            ok = True
            for mode in (0, 1, 2):
                for wt in (True, False):
                    r1 = nb(A, x, 3, 4, mode, wt)
                    r2 = _sltann_fitness_np(A, x, 3, 4, mode, wt)
                    ok = ok and np.allclose(r1, r2, rtol=1e-9, atol=1e-12)
            if ok:
                f = nb
        except Exception:
            f = _sltann_fitness_np
    builtins._SLTANN_KERNEL_CACHE = f
    return f


def _sltann_init_fn(p, C):
    def init(rng, n):
        A = np.empty((n, 2 * p + 4))
        A[:, :2 * p] = rng.uniform(C['init_wb'][0], C['init_wb'][1], (n, 2 * p))
        A[:, 2 * p:] = rng.uniform(C['init_smooth'][0], C['init_smooth'][1], (n, 4))
        return A
    return init


def sltann_forecasts(a, hist, fut, p, s, mode):
    """One-step forecasts over the evaluation period and recursive multi-step forecasts."""
    full = np.concatenate([hist, fut])
    one = _sltann_xhat_np(a, full, p, s, mode)[0, len(hist):]
    a = np.asarray(a, float)
    w, b = a[:p], a[p:2 * p]
    a1, a2, a3, be = a[2 * p], a[2 * p + 1], a[2 * p + 2], a[2 * p + 3]
    if mode == 1:
        be = 1.0
    elif mode == 2:
        be = 0.0
    xs = list(hist)
    xh = list(_sltann_xhat_np(a, np.asarray(hist, float), p, s, mode)[0])
    multi = []
    for _ in range(len(fut)):
        t = len(xs)
        z = np.prod([w[j] * xs[t - 1 - j] + b[j] for j in range(p)])
        xi = float(sig(-z))
        zeta = a3 * (a1 * xs[t - 1] + (1 - a1) * xh[t - 1]) + (1 - a3) * (a2 * xs[t - s] + (1 - a2) * xh[t - s])
        v = be * xi + (1 - be) * zeta
        multi.append(v)
        xs.append(v)     # in the forecast period the unknown observation is replaced by its forecast
        xh.append(v)
    return one, np.array(multi)


def difference_forecasts(base_run, y_fit, y_fut, s, D, d):
    """Applies the network to the differenced series z = (1-B)^d (1-B^s)^D y and transforms the
    forecasts back to the original scale. One-step: the actual past values of the evaluation period
    are used in the back-transformation; multi-step: forecasts replace unknown values recursively."""
    y_fit, y_fut = np.asarray(y_fit, float), np.asarray(y_fut, float)
    n, h = len(y_fit), len(y_fut)
    full = np.concatenate([y_fit, y_fut])
    zs = full[s:] - full[:-s] if D else full.copy()      # seasonal difference (index t <-> t + s*D)
    w = np.diff(zs) if d else zs                          # optional first difference
    w_hist, w_fut = w[:len(w) - h], w[-h:]
    one_w, multi_w = base_run(w_hist, w_fut)
    off = s if D else 0
    # one-step back-transformation (actual lagged values)
    if d:
        zs_one = zs[len(zs) - h - 1:len(zs) - 1] + one_w
    else:
        zs_one = one_w
    y_one = (full[n - s:n - s + h] + zs_one) if D else zs_one
    # multi-step back-transformation (recursive)
    zs_path = list(zs[:len(zs) - h])
    y_path = list(y_fit)
    y_multi = np.empty(h)
    for k in range(h):
        zk = (zs_path[-1] + multi_w[k]) if d else multi_w[k]
        zs_path.append(zk)
        yk = (y_path[n + k - s] + zk) if D else zk
        y_path.append(yk)
        y_multi[k] = yk
    return y_one, y_multi


def make_sltann_runner(mode, weighted):
    def run(y_fit, y_fut, s, cfg, seed, C):
        p = int(cfg['p'])
        D, d = int(cfg.get('D', 0)), int(cfg.get('d', 0))

        def base(z_fit, z_fut):
            mn, sc = minmax(z_fit)
            x = (np.asarray(z_fit, float) - mn) / sc
            xf = (np.asarray(z_fut, float) - mn) / sc
            fit_kernel = get_sltann_fitness()
            fitness = lambda A: fit_kernel(np.ascontiguousarray(A), x, p, s, mode, weighted)
            rng = np.random.default_rng(seed)
            clip_idx = np.arange(2 * p, 2 * p + 4)
            a, _, _ = pso_minimize(fitness, 2 * p + 4, rng, C, _sltann_init_fn(p, C), clip_idx)
            one, multi = sltann_forecasts(a, x, xf, p, s, mode)
            return one * sc + mn, multi * sc + mn
        if D == 0 and d == 0:
            return base(y_fit, y_fut)
        return difference_forecasts(base, y_fit, y_fut, s, D, d)
    return run


def grid_sltann(n_fit, s, C):
    """Lag p (1..s, Step 2) and differencing orders (D, d) are hyper-parameters chosen on the
    validation set; a configuration is feasible if the (differenced) estimation series has at least
    p + s + MIN_FIT_POINTS observations."""
    g = []
    for D, d in C.get('proposed_transforms', [(0, 0)]):
        m = n_fit - D * s - d
        g += [{'p': p, 'D': D, 'd': d} for p in range(1, s + 1) if m >= p + s + C['min_fit_points']]
    return g if g else [{'p': 1, 'D': 0, 'd': 0}]


# ======================================================================================
# 5. BENCHMARK METHODS
#    every runner: run(y_fit, y_fut, s, cfg, seed, C) -> (one_step_forecasts, multi_step_forecasts)
#    y_fit is used for estimation; y_fut (actual values of the evaluation period) is used
#    ONLY as lagged information for one-step forecasts.
# ======================================================================================
# ---- 5.1 Naive and seasonal naive ----------------------------------------------------
def run_naive(y_fit, y_fut, s, cfg, seed, C):
    full = np.concatenate([y_fit, y_fut])
    n = len(y_fit)
    one = full[n - 1:-1]
    multi = np.full(len(y_fut), y_fit[-1])
    return one, multi, 'Naive'


def run_snaive(y_fit, y_fut, s, cfg, seed, C):
    n, h = len(y_fit), len(y_fut)
    if n < s:
        return run_naive(y_fit, y_fut, s, cfg, seed, C)
    full = np.concatenate([y_fit, y_fut])
    one = full[n - s:n - s + h]
    multi = np.array([y_fit[n - s + (k % s)] for k in range(h)])
    return one, multi, f'SNaive(s={s})'


# ---- 5.2 Theta method (Assimakopoulos & Nikolopoulos 2000; Hyndman & Billah 2003) -----
def _seasonal_test(y, s):
    n = len(y)
    if s <= 1 or n < 3 * s:
        return False
    yc = y - y.mean()
    den = np.sum(yc ** 2)
    if den == 0:
        return False
    r = np.array([np.sum(yc[k:] * yc[:n - k]) / den for k in range(1, s + 1)])
    lim = 1.645 * np.sqrt((1 + 2 * np.sum(r[:s - 1] ** 2)) / n)
    return abs(r[s - 1]) > lim


def _mult_seasonal_index(y, s):
    n = len(y)
    if s % 2 == 0:
        wts = np.r_[0.5, np.ones(s - 1), 0.5] / s
    else:
        wts = np.ones(s) / s
    ma = np.convolve(y, wts, mode='valid')
    off = (len(wts) - 1) // 2
    ratios = [[] for _ in range(s)]
    for i, m in enumerate(ma):
        t = i + off
        if m != 0:
            ratios[t % s].append(y[t] / m)
    if any(len(r) == 0 for r in ratios):
        return None
    idx = np.array([np.mean(r) for r in ratios])
    return idx / idx.mean()


def run_theta(y_fit, y_fut, s, cfg, seed, C):
    y = np.asarray(y_fit, float)
    n, h = len(y), len(y_fut)
    full = np.concatenate([y, y_fut])
    seas = None
    if np.all(full > 0) and _seasonal_test(y, s):
        seas = _mult_seasonal_index(y, s)
    si = (lambda t: seas[np.asarray(t) % s]) if seas is not None else (lambda t: np.ones_like(np.asarray(t), float))
    d_all = full / si(np.arange(len(full)))
    d = d_all[:n]
    b0 = 0.5 * np.polyfit(np.arange(n), d, 1)[0]

    def sse(alpha):
        lev, e = d[0], 0.0
        for t in range(1, n):
            e += (d[t] - (lev + b0 * (1 - (1 - alpha) ** t) / alpha)) ** 2
            lev = alpha * d[t] + (1 - alpha) * lev
        return e
    alpha = float(minimize_scalar(sse, bounds=(0.01, 0.99), method='bounded').x)
    lev = d[0]
    for t in range(1, n):
        lev = alpha * d[t] + (1 - alpha) * lev
    multi = np.array([lev + b0 * ((k - 1) + (1 - (1 - alpha) ** n) / alpha) for k in range(1, h + 1)])
    multi = multi * si(np.arange(n, n + h))
    one = np.empty(h)
    lev_r = lev
    for k in range(h):
        m = n + k
        one[k] = (lev_r + b0 * (1 - (1 - alpha) ** m) / alpha) * si(m)
        lev_r = alpha * d_all[m] + (1 - alpha) * lev_r
    return one, multi, f'Theta(alpha={alpha:.3f}, seasonal={seas is not None})'


# ---- 5.3 ETS: automatic selection by AICc (statsmodels ETSModel) ---------------------
def run_ets(y_fit, y_fut, s, cfg, seed, C):
    y = np.asarray(y_fit, float)
    n, h = len(y), len(y_fut)
    pos = bool(np.all(y > 0))
    seas_ok = s > 1 and n >= 2 * s + 2
    cands = []
    for err in (['add', 'mul'] if pos else ['add']):
        for trend, damped in [(None, False), ('add', False), ('add', True)]:
            for seas in [None] + ((['add', 'mul'] if pos else ['add']) if seas_ok else []):
                if err == 'add' and seas == 'mul':
                    continue
                cands.append((err, trend, damped, seas))
    best = None
    for err, trend, damped, seas in cands:
        try:
            mod = ETSModel(y, error=err, trend=trend, damped_trend=damped, seasonal=seas,
                           seasonal_periods=(s if seas else None))
            res = mod.fit(disp=False, maxiter=1000)
            crit = getattr(res, 'aicc', np.nan)
            if not np.isfinite(crit):
                crit = res.aic
            fc = np.asarray(res.forecast(h), float)
            if np.isfinite(crit) and np.all(np.isfinite(fc)) and (best is None or crit < best[0]):
                best = (crit, (err, trend, damped, seas), res, fc)
        except Exception:
            continue
    if best is None:
        o, m, _ = run_snaive(y_fit, y_fut, s, cfg, seed, C)
        return o, m, 'ETS FAILED -> seasonal naive used'
    crit, spec, res, multi = best
    err, trend, damped, seas = spec
    full = np.concatenate([y, y_fut])
    one = None
    try:   # one-step forecasts with the estimated parameters, no re-estimation
        mod_f = ETSModel(full, error=err, trend=trend, damped_trend=damped, seasonal=seas,
                         seasonal_periods=(s if seas else None))
        one = np.asarray(mod_f.smooth(np.asarray(res.params, float)).fittedvalues, float)[-h:]
        if not np.all(np.isfinite(one)):
            one = None
    except Exception:
        one = None
    note = ''
    if one is None:    # fallback: re-estimate at every origin
        one = np.empty(h)
        for k in range(h):
            r = ETSModel(full[:n + k], error=err, trend=trend, damped_trend=damped, seasonal=seas,
                         seasonal_periods=(s if seas else None)).fit(disp=False, maxiter=1000)
            one[k] = float(np.asarray(r.forecast(1))[0])
        note = ' [one-step by re-estimation]'
    name = 'ETS(%s,%s%s,%s)' % (err[0].upper(), 'N' if trend is None else 'A', 'd' if damped else '',
                               'N' if seas is None else seas[0].upper())
    return one, multi, name + note


# ---- 5.4 ARIMA / SARIMA: stepwise automatic selection by AICc (Hyndman-Khandakar style) -
def _kpss_ndiffs(x, max_d=2):
    d = 0
    x = np.asarray(x, float)
    while d < max_d and len(x) > 10:
        try:
            p = kpss(x, regression='c', nlags='auto')[1]
        except Exception:
            break
        if p >= 0.05:
            break
        x = np.diff(x)
        d += 1
    return d


def _seasonal_strength(y, s):
    try:
        r = STL(np.asarray(y, float), period=s, robust=True).fit()
        v = np.var(r.resid)
        vs = np.var(r.seasonal + r.resid)
        return max(0.0, 1.0 - v / vs) if vs > 0 else 0.0
    except Exception:
        return 0.0


def run_arima(y_fit, y_fut, s, cfg, seed, C):
    y = np.asarray(y_fit, float)
    n, h = len(y), len(y_fut)
    D = 1 if (s > 1 and n >= 3 * s and _seasonal_strength(y, s) >= 0.64) else 0
    xd = y[s:] - y[:-s] if D == 1 else y
    d = _kpss_ndiffs(xd)
    seas_terms = s > 1 and n >= 2 * s + 8
    # SARIMAX: the trend polynomial enters the differenced equation -> 'c' = mean (d+D=0) or drift (d+D=1)
    trend = 'c' if d + D <= 1 else None
    fits = {}

    def try_fit(p, q, P, Q):
        key = (p, q, P, Q)
        if key in fits:
            return
        fits[key] = None
        try:
            so = (P, D, Q, s) if (s > 1 and (D == 1 or P + Q > 0)) else (0, 0, 0, 0)
            res = SARIMAX(y, order=(p, d, q), seasonal_order=so, trend=trend,
                          enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)
            crit = getattr(res, 'aicc', np.nan)
            if not np.isfinite(crit):
                crit = res.aic
            if np.isfinite(crit):
                fits[key] = (crit, res, (p, d, q), so)
        except Exception:
            pass

    maxPQ = 1 if seas_terms else 0
    starts = [(2, 2, 1, 1), (0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)]
    for p, q, P, Q in starts:
        try_fit(p, q, min(P, maxPQ), min(Q, maxPQ))
    improved = True
    while improved and len(fits) < 40:
        improved = False
        ok = {k: v for k, v in fits.items() if v is not None}
        if not ok:
            break
        cur = min(ok, key=lambda k: ok[k][0])
        cur_crit = ok[cur][0]
        p, q, P, Q = cur
        neigh = []
        for dp, dq in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
            neigh.append((p + dp, q + dq, P, Q))
        for dP, dQ in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            neigh.append((p, q, P + dP, Q + dQ))
        for k in neigh:
            if 0 <= k[0] <= 3 and 0 <= k[1] <= 3 and 0 <= k[2] <= maxPQ and 0 <= k[3] <= maxPQ:
                try_fit(*k)
                if fits.get(k) is not None and fits[k][0] < cur_crit - 1e-9:
                    improved = True
    ok = {k: v for k, v in fits.items() if v is not None}
    if not ok:
        o, m, _ = run_naive(y_fit, y_fut, s, cfg, seed, C)
        return o, m, 'ARIMA FAILED -> ARIMA(0,1,0) (naive) used'
    crit, res, order, so = min(ok.values(), key=lambda v: v[0])
    multi = np.asarray(res.forecast(steps=h), float)
    full = np.concatenate([y, y_fut])
    one = None
    try:
        one = np.asarray(res.apply(full).fittedvalues, float)[-h:]
    except Exception:
        try:
            one = np.asarray(res.extend(np.asarray(y_fut, float)).fittedvalues, float)[-h:]
        except Exception:
            one = None
    if one is None or not np.all(np.isfinite(one)):
        one = np.empty(h)
        for k in range(h):
            r = SARIMAX(full[:n + k], order=order, seasonal_order=so, trend=trend).fit(disp=False, maxiter=200)
            one[k] = float(np.asarray(r.forecast(1))[0])
    name = f'ARIMA{order}' + (f'{so[:3]}[{s}]' if so[3] else '') + f' trend={trend}'
    return one, multi, name


# ---- 5.5 MLP (scikit-learn, linear output, inputs: lags 1..p) --------------------------
def run_mlp(y_fit, y_fut, s, cfg, seed, C):
    mn, sc = minmax(y_fit)
    x, xf = (np.asarray(y_fit) - mn) / sc, (np.asarray(y_fut) - mn) / sc
    p, hdn = cfg['p'], cfg['h']
    X, Y = lagmat(x, p)
    m = MLPRegressor(hidden_layer_sizes=(hdn,), activation='tanh', solver='lbfgs', max_iter=2000,
                     random_state=int(seed % (2 ** 31 - 1)))
    m.fit(X, Y)
    one, multi = lag_forecasts(m.predict, x, xf, p)
    return one * sc + mn, multi * sc + mn


# ---- 5.6 Pi-Sigma ANN trained by the same PSO --------------------------------------------
def run_psann(y_fit, y_fut, s, cfg, seed, C):
    mn, sc = minmax(y_fit)
    x, xf = (np.asarray(y_fit) - mn) / sc, (np.asarray(y_fut) - mn) / sc
    p, k = cfg['p'], cfg['k']
    X, Y = lagmat(x, p)
    dim = p * k + k

    def out(A, Xm):
        A = np.atleast_2d(A)
        W = A[:, :p * k].reshape(-1, p, k)
        b = A[:, p * k:]
        H = np.einsum('tp,Ppk->Ptk', Xm, W) + b[:, None, :]
        return sig(np.prod(H, axis=2))

    fitness = lambda A: np.mean((out(A, X) - Y[None, :]) ** 2, axis=1)

    def init(rng, nn_):
        return rng.uniform(C['init_wb'][0], C['init_wb'][1], (nn_, dim))
    a, _, _ = pso_minimize(fitness, dim, np.random.default_rng(seed), C, init)
    one, multi = lag_forecasts(lambda Xm: out(a, Xm)[0], x, xf, p)
    return one * sc + mn, multi * sc + mn


# ---- 5.7 SRNN / LSTM / GRU (PyTorch) -------------------------------------------------
if HAS_TORCH:
    class RNNForecaster(nn.Module):
        def __init__(self, cell, hidden):
            super().__init__()
            cls = {'SRNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[cell]
            self.rnn = cls(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.out(o[:, -1, :]).squeeze(-1)


def make_rnn_runner(cell):
    def run(y_fit, y_fut, s, cfg, seed, C):
        mn, sc = minmax(y_fit)
        x, xf = (np.asarray(y_fit) - mn) / sc, (np.asarray(y_fut) - mn) / sc
        p, hdn = cfg['p'], cfg['h']
        X, Y = lagmat(x, p)
        torch.set_num_threads(1)
        torch.manual_seed(int(seed % (2 ** 31 - 1)))
        net = RNNForecaster(cell, hdn)
        opt = torch.optim.Adam(net.parameters(), lr=C['rnn_lr'])
        Xt = torch.tensor(X[:, ::-1].copy(), dtype=torch.float32).unsqueeze(-1)   # chronological order
        Yt = torch.tensor(Y, dtype=torch.float32)
        lossf = nn.MSELoss()
        net.train()
        for _ in range(C['rnn_epochs']):
            opt.zero_grad()
            loss = lossf(net(Xt), Yt)
            loss.backward()
            opt.step()
        net.eval()

        def pf(Xm):
            with torch.no_grad():
                t = torch.tensor(np.asarray(Xm)[:, ::-1].copy(), dtype=torch.float32).unsqueeze(-1)
                return net(t).numpy().astype(float)
        one, multi = lag_forecasts(pf, x, xf, p)
        return one * sc + mn, multi * sc + mn
    return run


# ---- 5.8 XGBoost on first differences (lags of differences as inputs) ----------------
def run_xgb(y_fit, y_fut, s, cfg, seed, C):
    mn, sc = minmax(y_fit)
    x, xf = (np.asarray(y_fit) - mn) / sc, (np.asarray(y_fut) - mn) / sc
    p, dep = cfg['p'], cfg['depth']
    dz = np.diff(x)
    X, Y = lagmat(dz, p)
    m = XGBRegressor(n_estimators=C['xgb_trees'], max_depth=dep, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=1.0, random_state=int(seed % (2 ** 31 - 1)), n_jobs=1, verbosity=0)
    m.fit(X, Y)
    h = len(xf)
    full = np.concatenate([x, xf])
    Xa, _ = lagmat(np.diff(full), p)
    one = full[len(x) - 1:len(full) - 1] + m.predict(Xa[-h:])
    lv, dd, multi = list(x), list(dz), []
    for _ in range(h):
        dh = float(m.predict(np.array(dd[-p:][::-1], float)[None, :])[0])
        v = lv[-1] + dh
        multi.append(v)
        lv.append(v)
        dd.append(dh)
    return np.asarray(one) * sc + mn, np.array(multi) * sc + mn


# ---- 5.9 hyper-parameter grids ---------------------------------------------------------
def lag_grid(s):
    return sorted(set([1, max(1, s // 4), max(1, s // 2), s]))


def grid_lag_models(n_fit, s, C, second, extra=0, lags=None):
    lags = lags if lags is not None else lag_grid(s)
    name, vals = second
    g = [{'p': p, name: v} for p in lags for v in vals if n_fit - extra - p >= C['min_samples']]
    return g if g else [{'p': 1, name: vals[0]}]


METHOD_SPECS = {
    'Proposed':     dict(kind='stoch', run=make_sltann_runner(0, True),  grid=lambda n, s, C: grid_sltann(n, s, C), needs='numpy'),
    'Proposed-MSE': dict(kind='stoch', run=make_sltann_runner(0, False), cfg_from='Proposed', needs='numpy'),
    'Proposed-MNM': dict(kind='stoch', run=make_sltann_runner(1, True),  cfg_from='Proposed', needs='numpy'),
    'Proposed-ES':  dict(kind='stoch', run=make_sltann_runner(2, True),  cfg_from='Proposed', needs='numpy'),
    'Naive':  dict(kind='det', run=run_naive, needs='numpy'),
    'SNaive': dict(kind='det', run=run_snaive, needs='numpy'),
    'ETS':    dict(kind='det', run=run_ets, needs='statsmodels'),
    'ARIMA':  dict(kind='det', run=run_arima, needs='statsmodels'),
    'Theta':  dict(kind='det', run=run_theta, needs='numpy'),
    'MLP':    dict(kind='stoch', run=run_mlp, grid=lambda n, s, C: grid_lag_models(n, s, C, ('h', [2, 4, 8])), needs='sklearn'),
    'PS-ANN': dict(kind='stoch', run=run_psann, grid=lambda n, s, C: grid_lag_models(n, s, C, ('k', [1, 2, 3])), needs='numpy'),
    'SRNN':   dict(kind='stoch', run=make_rnn_runner('SRNN'), grid=lambda n, s, C: grid_lag_models(n, s, C, ('h', [4, 8]), lags=sorted(set([max(2, s // 2), s]))), needs='torch'),
    'LSTM':   dict(kind='stoch', run=make_rnn_runner('LSTM'), grid=lambda n, s, C: grid_lag_models(n, s, C, ('h', [4, 8]), lags=sorted(set([max(2, s // 2), s]))), needs='torch'),
    'GRU':    dict(kind='stoch', run=make_rnn_runner('GRU'),  grid=lambda n, s, C: grid_lag_models(n, s, C, ('h', [4, 8]), lags=sorted(set([max(2, s // 2), s]))), needs='torch'),
    'XGBoost': dict(kind='stoch', run=run_xgb, grid=lambda n, s, C: grid_lag_models(n, s, C, ('depth', [2, 4]), extra=1), needs='xgboost'),
}
AVAILABLE = {'numpy': True, 'statsmodels': HAS_SM, 'sklearn': HAS_SK, 'torch': HAS_TORCH, 'xgboost': HAS_XGB}


# ======================================================================================
# 6. RUNNING ONE SERIES
# ======================================================================================
def _seed(C, sidx, midx, r):
    return int((C['base_seed'] + 1000003 * sidx + 7919 * midx + 101 * r) % (2 ** 31 - 1))


def _check(fc, h):
    fc = np.asarray(fc, float).ravel()
    if fc.shape[0] != h or not np.all(np.isfinite(fc)):
        raise ValueError('non-finite or wrong-length forecasts')
    return fc


def run_method_on_series(mname, ser, C, best_cfg, sidx):
    """Returns rows (metrics), hp row, forecast records, failure messages."""
    spec = METHOD_SPECS[mname]
    midx = list(METHOD_SPECS).index(mname)
    y = ser['y']
    s, h, ntr = ser['s'], ser['h'], ser['ntrain']
    y_tr, y_te = y[:ntr], y[ntr:ntr + h]
    y_fit, y_val = y_tr[:-h], y_tr[-h:]
    rows, fcs, fails = [], [], []
    t0 = time.time()
    hp = {'Series': ser['name'], 'Method': mname}

    def record(run, one, multi, det):
        for proto, fc in (('OneStep', one), ('MultiStep', multi)):
            m = all_metrics(y_te, fc, y_tr, s)
            rows.append(dict(Series=ser['name'], Group=ser['group'], Method=mname, Run=run,
                             Deterministic=det, Protocol=proto, **m))
            fcs.append(dict(Series=ser['name'], Method=mname, Run=run, Protocol=proto, fc=np.asarray(fc, float)))

    if spec['kind'] == 'det':
        one, multi, info = spec['run'](y_tr, y_te, s, None, 0, C)
        record(1, _check(one, h), _check(multi, h), True)
        hp.update(Config=info, ValScore=np.nan, nGrid=0)
        if 'FAILED' in info:
            fails.append(f'{ser["name"]} / {mname}: {info}')
    else:
        if spec.get('cfg_from'):
            cfg = best_cfg.get(spec['cfg_from'])
            if cfg is None:
                cfg = grid_sltann(len(y_fit), s, C)[-1]
            vscore, ng = np.nan, 0
        else:
            grid = spec['grid'](len(y_fit), s, C)
            if C['quick']:
                grid = grid[:: max(1, len(grid) // 3)]
            best, vscore = None, np.inf
            for g in grid:   # validation: model fitted on y_fit, evaluated on y_val (both protocols)
                try:
                    o, m_ = spec['run'](y_fit, y_val, s, g, _seed(C, sidx, midx, 999), C)
                    sc_ = rmse(y_val, _check(o, h)) + rmse(y_val, _check(m_, h))
                except Exception as e:
                    sc_ = np.inf
                if sc_ < vscore:
                    best, vscore = g, sc_
            if best is None:
                best = grid[0]
                fails.append(f'{ser["name"]} / {mname}: all validation fits failed, first config used')
            cfg, ng = best, len(grid)
        best_cfg[mname] = cfg
        hp.update(Config=str(cfg), ValScore=vscore, nGrid=ng)
        for r in range(1, C['n_runs'] + 1):
            try:
                one, multi = spec['run'](y_tr, y_te, s, cfg, _seed(C, sidx, midx, r), C)
                record(r, _check(one, h), _check(multi, h), False)
            except Exception as e:
                fails.append(f'{ser["name"]} / {mname} / run {r}: {type(e).__name__}: {e}')
    hp['Seconds'] = round(time.time() - t0, 2)
    return rows, hp, fcs, fails


def process_series(ser, C, sidx):
    ck = os.path.join(C['ckpt_dir'], safe_name(ser['name']) + '.pkl') if C.get('ckpt_dir') else None
    if ck and os.path.exists(ck):
        try:
            with open(ck, 'rb') as fh:
                d = pickle.load(fh)
            if d.get('signature') == C['signature']:
                d['from_checkpoint'] = True
                return d
        except Exception:
            pass
    t0 = time.time()
    out = dict(name=ser['name'], rows=[], hp=[], fcs=[], fails=[], signature=C['signature'])
    best_cfg = {}
    for mname in C['methods']:
        try:
            rows, hp, fcs, fails = run_method_on_series(mname, ser, C, best_cfg, sidx)
            out['rows'] += rows
            out['hp'].append(hp)
            out['fcs'] += fcs
            out['fails'] += fails
        except Exception as e:
            out['fails'].append(f'{ser["name"]} / {mname}: METHOD FAILED: {type(e).__name__}: {e}')
    out['seconds'] = time.time() - t0
    if ck:
        tmp = ck + '.tmp'
        with open(tmp, 'wb') as fh:
            pickle.dump(out, fh)
        os.replace(tmp, ck)
    out['from_checkpoint'] = False
    return out


def _worker(ser, C, sidx):
    try:
        return process_series(ser, C, sidx)
    except Exception as e:
        return dict(name=ser['name'], rows=[], hp=[], fcs=[], seconds=0, from_checkpoint=False,
                    fails=[f'{ser["name"]}: SERIES FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}'])


# ======================================================================================
# 7. DATA
# ======================================================================================
def locate_data_file(name):
    cands = []
    if os.path.isabs(name):
        cands.append(name)
    try:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    except NameError:
        pass
    cands += [os.path.join(os.getcwd(), name), os.path.join('/content', name),
              os.path.join('/content/drive/MyDrive', name)]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    base = os.path.basename(name)
    for root in ['/content/drive/MyDrive', '/content']:
        if os.path.isdir(root):
            hits = glob.glob(os.path.join(root, '**', base), recursive=True)
            if hits:
                return os.path.abspath(hits[0])
    raise FileNotFoundError(f'Data file "{name}" not found. Put it in the same folder as this script '
                            f'or set DATA_FILE to its full path. Searched: {cands}')


def load_series(path):
    """Sheet "Series": Name, Group, Period, Horizon, TrainLength, optional SeedIndex, v1, v2, ...
    SeedIndex fixes the random seeds of a series independently of its row position, so that the
    published results are reproduced exactly when series are added or removed."""
    df = pd.read_excel(path, sheet_name='Series', header=0)
    vcols = [c for c in df.columns if str(c).startswith('v') and str(c)[1:].isdigit()]
    vcols = sorted(vcols, key=lambda c: int(str(c)[1:]))
    series = []
    for pos, (_, r) in enumerate(df.iterrows()):
        vals = pd.to_numeric(r[vcols], errors='coerce').dropna().to_numpy(float)
        ntr, h = int(r['TrainLength']), int(r['Horizon'])
        if len(vals) < ntr + h:
            raise ValueError(f'Series {r["Name"]}: {len(vals)} values but TrainLength+Horizon = {ntr + h}')
        seed_index = int(r['SeedIndex']) if ('SeedIndex' in df.columns and pd.notna(r['SeedIndex'])) else pos
        series.append(dict(name=str(r['Name']), group=str(r['Group']), s=int(r['Period']), h=h,
                           ntrain=ntr, y=vals[:ntr + h], seed_index=seed_index))
    return series


# ======================================================================================
# 8. STATISTICAL ANALYSIS (series-wise)
# ======================================================================================
def runlevel_p(a, b, b_det):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 1:
        return np.nan
    if b_det or len(b) == 1:            # deterministic competitor: one-sample Wilcoxon on differences
        dlt = a - b[0]
        if np.all(dlt == 0):
            return 1.0
        try:
            return float(stats.wilcoxon(dlt).pvalue)
        except Exception:
            return np.nan
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        return 1.0
    try:                                 # independent runs: Mann-Whitney U (rank-sum) test
        return float(stats.mannwhitneyu(a, b, alternative='two-sided').pvalue)
    except Exception:
        return np.nan


def nemenyi_q(k, alpha):
    try:
        return float(stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2))
    except Exception:
        return float(stats.studentized_range.ppf(1 - alpha, k, 1e6) / np.sqrt(2))


def analyze_set(piv, runs_dict, series, methods, control, metric, alpha):
    """piv: Series x Method medians. runs_dict[(series, method)] -> (array of run values, deterministic)."""
    sub = piv.reindex(index=[x for x in series if x in piv.index], columns=methods).dropna()
    N, k = len(sub), len(methods)
    if N == 0:
        return None
    ranks = sub.rank(axis=1, method='average')
    best_mask = ranks.eq(ranks.min(axis=1), axis=0)
    summ = pd.DataFrame({'Method': methods, 'N_series': N,
                         'Mean': [sub[m].mean() for m in methods],
                         'Median': [sub[m].median() for m in methods],
                         'MeanRank': [ranks[m].mean() for m in methods],
                         'N_best': [int(best_mask[m].sum()) for m in methods]})
    summ = summ.sort_values('MeanRank').reset_index(drop=True)
    fr = dict(N_series=N, k_methods=k)
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    if k >= 3 and N >= 2:
        try:
            chi2, pf = stats.friedmanchisquare(*[sub[m].to_numpy() for m in methods])
            ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else np.inf
            pff = float(stats.f.sf(ff, k - 1, (k - 1) * (N - 1))) if np.isfinite(ff) else 0.0
            fr.update(Friedman_chi2=chi2, Friedman_p=pf, ImanDavenport_F=ff, ImanDavenport_p=pff)
        except Exception:
            pass
    fr['Nemenyi_CD'] = nemenyi_q(k, alpha) * se
    comps = [m for m in methods if m != control]
    zp = []
    for c in comps:
        z = (ranks[c].mean() - ranks[control].mean()) / se
        zp.append(2 * stats.norm.sf(abs(z)))
    zp_h = holm(zp)
    wp = []
    for c in comps:
        dlt = sub[control] - sub[c]
        if np.all(dlt == 0):
            wp.append(1.0)
        else:
            try:
                wp.append(float(stats.wilcoxon(sub[control], sub[c]).pvalue))
            except Exception:
                wp.append(np.nan)
    wp_h = holm(wp)
    # per-series run-level tests, Holm-adjusted within each series across competitors
    cat = {c: {'better': 0, 'ns': 0, 'worse': 0} for c in comps}
    for sname in sub.index:
        a, _ = runs_dict[(sname, control)]
        ps_ = [runlevel_p(a, runs_dict[(sname, c)][0], runs_dict[(sname, c)][1]) for c in comps]
        ph = holm(ps_)
        for c, pv in zip(comps, ph):
            if np.isfinite(pv) and pv < alpha:
                cat[c]['better' if sub.loc[sname, control] < sub.loc[sname, c] else 'worse'] += 1
            else:
                cat[c]['ns'] += 1
    vs = []
    for i, c in enumerate(comps):
        a, b = sub[control].to_numpy(), sub[c].to_numpy()
        tol = 1e-12 * np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
        W = int(np.sum(a < b - tol))
        L = int(np.sum(a > b + tol))
        T = N - W - L
        psign = float(stats.binomtest(W, W + L, 0.5).pvalue) if W + L > 0 else 1.0
        vs.append(dict(Competitor=c, N_series=N, Wins=W, Ties=T, Losses=L,
                       WinRate_pct=100.0 * W / N, SignTest_p=psign,
                       WilcoxonSeries_p=wp[i], WilcoxonSeries_p_Holm=wp_h[i],
                       FriedmanPostHoc_z_p_Holm=zp_h[i],
                       RunTest_SigBetter=cat[c]['better'], RunTest_NoDiff=cat[c]['ns'],
                       RunTest_SigWorse=cat[c]['worse']))
    return dict(summary=summ, friedman=fr, vs=pd.DataFrame(vs), ranks=ranks.mean().sort_values())


def plot_cd(avg_ranks, cd, title, path):
    names, r = list(avg_ranks.index), avg_ranks.to_numpy(float)
    k = len(r)
    lo, hi = 1, k
    fig_h = 1.2 + 0.28 * k
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(0, fig_h)
    ax.axis('off')
    top = fig_h - 0.5
    ax.plot([lo, hi], [top, top], color='k', lw=1)
    for v in range(lo, hi + 1):
        ax.plot([v, v], [top, top + 0.08], color='k', lw=1)
        ax.text(v, top + 0.15, str(v), ha='center', va='bottom', fontsize=9)
    half = (k + 1) // 2
    ax.set_ylim(top - 0.35 - 0.28 * half - 0.1, fig_h)
    for i, (nm, rv) in enumerate(zip(names, r)):
        if i < half:
            y = top - 0.35 - 0.28 * i
            ax.plot([rv, rv, lo - 0.3], [top, y, y], color='k', lw=0.8)
            ax.text(lo - 0.35, y, f'{nm} ({rv:.2f})', ha='right', va='center', fontsize=9)
        else:
            y = top - 0.35 - 0.28 * (k - 1 - i)
            ax.plot([rv, rv, hi + 0.3], [top, y, y], color='k', lw=0.8)
            ax.text(hi + 0.35, y, f'({rv:.2f}) {nm}', ha='left', va='center', fontsize=9)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n_, (i, j) in enumerate(cliques):
        y = top - 0.12 - 0.07 * n_
        ax.plot([r[i] - 0.03, r[j] + 0.03], [y, y], color='tab:red', lw=3)
    ax.plot([lo, lo + cd], [top + 0.55, top + 0.55], color='k', lw=1.5)
    ax.text(lo + cd / 2, top + 0.6, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_title(title, fontsize=10, pad=18)
    fig.subplots_adjust(left=0.22, right=0.78)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_wtl(vs, title, path):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(vs) + 1.2))
    y = np.arange(len(vs))
    ax.barh(y, vs['Wins'], color='#2E7D32', label='Proposed better')
    ax.barh(y, vs['Ties'], left=vs['Wins'], color='#BDBDBD', label='Tie')
    ax.barh(y, vs['Losses'], left=vs['Wins'] + vs['Ties'], color='#C62828', label='Proposed worse')
    ax.set_yticks(y)
    ax.set_yticklabels(vs['Competitor'])
    ax.invert_yaxis()
    ax.set_xlabel('Number of series')
    ax.set_title(title, fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12 - 0.4 / max(1, len(vs))), ncol=3, fontsize=8, frameon=False)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


# ======================================================================================
# 9. SELF TEST (disables a method only if it cannot run in this environment)
# ======================================================================================
def self_test(methods, C):
    rng = np.random.default_rng(1)
    t = np.arange(60)
    y = 50 + 0.3 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1, 60)
    ser = dict(name='selftest', group='T', s=12, h=6, ntrain=54, y=y)
    Ct = dict(C)
    Ct.update(n_runs=1, pso_maxitr=15, rnn_epochs=3, xgb_trees=5, quick=True, ckpt_dir=None)
    ok, msgs, best_cfg = [], [], {}
    for m in methods:
        if not AVAILABLE[METHOD_SPECS[m]['needs']]:
            msgs.append(f'  - {m}: SKIPPED (package "{METHOD_SPECS[m]["needs"]}" not installed)')
            continue
        try:
            rows, hp, _, fails = run_method_on_series(m, ser, Ct, best_cfg, 0)
            if not rows:
                raise RuntimeError('; '.join(fails) or 'no output')
            ok.append(m)
        except Exception as e:
            msgs.append(f'  - {m}: SKIPPED ({type(e).__name__}: {e})')
    return ok, msgs


# ======================================================================================
# 10. MAIN
# ======================================================================================
def build_config():
    data_path = locate_data_file(DATA_FILE)
    out_dir = os.path.join(os.path.dirname(data_path), OUTPUT_FOLDER_NAME + ('_QUICK' if QUICK_TEST else ''))
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    C = dict(data_path=data_path, out_dir=out_dir, ckpt_dir=ckpt_dir,
             n_runs=3 if QUICK_TEST else int(N_RUNS), quick=bool(QUICK_TEST), base_seed=BASE_SEED,
             pso_pn=PSO_PN, pso_maxitr=200 if QUICK_TEST else PSO_MAXITR, pso_vmaps=PSO_VMAPS,
             pso_iw=PSO_IW, pso_c1=PSO_C1, pso_c2=PSO_C2, pso_rsp=PSO_RSP, pso_fil=PSO_FIL,
             pso_tol=PSO_TOL, init_wb=INIT_WB, init_smooth=INIT_SMOOTH, init_vel=INIT_VEL,
             rnn_epochs=60 if QUICK_TEST else RNN_EPOCHS, rnn_lr=RNN_LR,
             xgb_trees=50 if QUICK_TEST else XGB_TREES,
             min_fit_points=MIN_FIT_POINTS, min_samples=MIN_SAMPLES, alpha=ALPHA,
             proposed_transforms=[tuple(t) for t in PROPOSED_TRANSFORMS])
    return C


def main():
    T0 = time.time()
    print('=' * 88)
    print('SLTANN experiment  |  python', platform.python_version())
    print(f'packages: statsmodels={HAS_SM} sklearn={HAS_SK} torch={HAS_TORCH} xgboost={HAS_XGB} numba={HAS_NUMBA}')
    C = build_config()
    print('data file :', C['data_path'])
    print('output dir:', C['out_dir'])
    series = load_series(C['data_path'])
    if SERIES_TO_RUN:
        series = [s for s in series if s['name'] in set(SERIES_TO_RUN)]
    elif QUICK_TEST:
        pick = ['ts1', 'ts49', 'ts55', 'ts60', 'AustralianBeer']
        series = [s for s in series if s['name'] in pick] or series[:4]
    print(f'{len(series)} series loaded; groups: {sorted(set(s["group"] for s in series))}')
    methods = [m for m in METHODS_TO_RUN if m in METHOD_SPECS]
    if CONTROL not in methods:
        raise ValueError('"Proposed" must be in METHODS_TO_RUN')
    print('self-test of the methods ...')
    kern = get_sltann_fitness()
    print('  proposed-network kernel:', 'numba' if kern is not _sltann_fitness_np else 'numpy')
    methods, msgs = self_test(methods, C)
    for m in msgs:
        print(m)
    print('methods used:', ', '.join(methods))
    C['methods'] = methods
    C['signature'] = repr((methods, C['n_runs'], C['pso_maxitr'], C['quick'], C['rnn_epochs'],
                           C['pso_c1'], C['pso_c2'], C['pso_iw'], C['init_wb'], C['init_vel'],
                           C['proposed_transforms']))
    print(f'runs per stochastic method: {C["n_runs"]}')
    print('=' * 88)

    idx_of = {s['name']: s['seed_index'] for s in series}
    nj = (os.cpu_count() or 1) if N_JOBS == 'auto' else int(N_JOBS)
    nj = max(1, min(nj, len(series)))
    results, done, t_start = [], 0, time.time()

    def report(res):
        nonlocal done
        done += 1
        el = time.time() - t_start
        tag = 'checkpoint' if res.get('from_checkpoint') else f'{res.get("seconds", 0):.0f}s'
        new_done = sum(1 for r in results if not r.get('from_checkpoint'))
        eta = ''
        if new_done:
            eta = f' | ETA ~{(el / new_done) * (len(series) - done) / 60:.0f} min'
        print(f'[{done}/{len(series)}] {res["name"]:<20} {tag:>10} | elapsed {el / 60:.1f} min{eta}', flush=True)
        for f in res.get('fails', [])[:3]:
            print('      ! ' + f.splitlines()[0][:150])

    if nj > 1:
        print(f'parallel processing on {nj} cores')
        try:
            from joblib import Parallel, delayed
            try:
                gen = Parallel(n_jobs=nj, backend='loky', return_as='generator_unordered')(
                    delayed(_worker)(s, C, idx_of[s['name']]) for s in series)
            except TypeError:
                gen = Parallel(n_jobs=nj, backend='loky', return_as='generator')(
                    delayed(_worker)(s, C, idx_of[s['name']]) for s in series)
            for res in gen:
                results.append(res)
                report(res)
        except Exception as e:
            print(f'parallel execution failed ({type(e).__name__}: {e}); continuing sequentially')
            have = {r['name'] for r in results}
            for s in series:
                if s['name'] not in have:
                    res = _worker(s, C, idx_of[s['name']])
                    results.append(res)
                    report(res)
    else:
        for s in series:
            res = _worker(s, C, idx_of[s['name']])
            results.append(res)
            report(res)

    print('=' * 88)
    print('statistical analysis and report ...')
    write_report(results, series, C)
    print(f'TOTAL TIME: {(time.time() - T0) / 60:.1f} min')
    print('RESULTS  :', os.path.join(C['out_dir'], 'SLTANN_Results.xlsx'))


# ======================================================================================
# 11. REPORT
# ======================================================================================
def write_report(results, series, C):
    rows = [r for res in results for r in res['rows']]
    hp = [r for res in results for r in res['hp']]
    fails = [f for res in results for f in res['fails']]
    fcs = [r for res in results for r in res['fcs']]
    runs = pd.DataFrame(rows)
    if runs.empty:
        print('No results were produced. Failures:')
        for f in fails:
            print(' ', f)
        return
    methods = [m for m in C['methods'] if m in set(runs['Method'])]
    main_methods = [m for m in methods if m not in ABLATIONS]
    abl_methods = [CONTROL] + [m for m in ABLATIONS if m in methods]
    sinfo = pd.DataFrame([dict(Series=s['name'], Group=s['group'], Period=s['s'], Horizon=s['h'],
                               TrainLength=s['ntrain'], ValidationLength=s['h'], FitLength=s['ntrain'] - s['h'])
                          for s in series])
    groups = list(dict.fromkeys(s['group'] for s in series))
    sets = {}
    cif = [g for g in groups if g.upper().startswith('CIF')]
    if len(cif) > 1:
        sets['CIF-All'] = [s['name'] for s in series if s['group'] in cif]
    for g in groups:
        sets[g] = [s['name'] for s in series if s['group'] == g]
    if len(groups) > 1:
        sets['All'] = [s['name'] for s in series]
    real_groups = [g for g in REAL_GROUPS if g in groups]
    if real_groups:   # real-world series: CIF-B (real CIF 2016 series) + the data sets of the manuscript
        sets = {'Real': [s['name'] for s in series if s['group'] in real_groups], **sets}

    med = runs.groupby(['Series', 'Group', 'Protocol', 'Method'], sort=False)[METRICS].median().reset_index()
    xlsx = os.path.join(C['out_dir'], 'SLTANN_Results.xlsx')
    img_dir = os.path.join(C['out_dir'], 'figures')
    os.makedirs(img_dir, exist_ok=True)
    images, headline = [], []
    sheets = {}

    for proto in PROTOCOLS:
        rp = runs[runs['Protocol'] == proto]
        for metric in ANALYSIS_METRICS:
            piv = med[med['Protocol'] == proto].pivot(index='Series', columns='Method', values=metric)
            piv = piv.reindex(index=[s['name'] for s in series if s['name'] in piv.index],
                              columns=methods)
            runs_dict = {}
            for (sn, mn_), g in rp.groupby(['Series', 'Method']):
                runs_dict[(sn, mn_)] = (g[metric].to_numpy(float), bool(g['Deterministic'].iloc[0]))
            per = piv.copy()
            r_main = per[main_methods].rank(axis=1, method='average')
            per.insert(0, 'Group', [sinfo.set_index('Series').loc[i, 'Group'] for i in per.index])
            per['Rank_of_Proposed'] = r_main[CONTROL]
            per['Best_method'] = per[main_methods].idxmin(axis=1)
            sheets[f'{proto}_{metric}_PerSeries'] = per.reset_index()
            summ_all, fr_all, vs_all = [], [], []
            for sname, slist in sets.items():
                for label, mset in (('Main', main_methods), ('Ablation', abl_methods)):
                    if len(mset) < 2:
                        continue
                    res = analyze_set(piv, runs_dict, slist, mset, CONTROL, metric, C['alpha'])
                    if res is None:
                        continue
                    sm = res['summary'].copy()
                    sm.insert(0, 'Comparison', label)
                    sm.insert(0, 'Set', sname)
                    summ_all.append(sm)
                    fr = dict(Set=sname, Comparison=label, **res['friedman'])
                    fr_all.append(fr)
                    vs = res['vs'].copy()
                    vs.insert(0, 'Comparison', label)
                    vs.insert(0, 'Set', sname)
                    vs_all.append(vs)
                    if label == 'Main' and metric == 'sMAPE':
                        if sname in ('Real', 'CIF-All', 'All') or len(sets) == 1:
                            h_ = res['vs'].copy()
                            h_.insert(0, 'Set', sname)
                            h_.insert(0, 'Protocol', proto)
                            headline.append(h_)
                        if sname in ('Real', 'CIF-All', 'All', 'Paper') or len(sets) == 1:
                            p1 = os.path.join(img_dir, f'CD_{proto}_{metric}_{safe_name(sname)}.png')
                            try:
                                plot_cd(res['ranks'], res['friedman']['Nemenyi_CD'],
                                        f'Critical difference diagram - {proto}, {metric}, {sname} '
                                        f'(N={res["friedman"]["N_series"]})', p1)
                                images.append(p1)
                            except Exception as e:
                                fails.append(f'CD plot {proto}/{sname}: {e}')
                            p2 = os.path.join(img_dir, f'WTL_{proto}_{metric}_{safe_name(sname)}.png')
                            try:
                                plot_wtl(res['vs'], f'Series-wise win/tie/loss of the proposed network - '
                                                    f'{proto}, {metric}, {sname}', p2)
                                images.append(p2)
                            except Exception as e:
                                fails.append(f'WTL plot {proto}/{sname}: {e}')
            if summ_all:
                sheets[f'{proto}_{metric}_Summary'] = pd.concat(summ_all, ignore_index=True)
                sheets[f'{proto}_{metric}_Friedman'] = pd.DataFrame(fr_all)
                sheets[f'{proto}_{metric}_VsCompetitors'] = pd.concat(vs_all, ignore_index=True)

    # representative forecasts: run whose sMAPE is closest to the median
    fc_rows = []
    rsm = runs.set_index(['Series', 'Method', 'Protocol', 'Run'])['sMAPE']
    fcd = {(f['Series'], f['Method'], f['Protocol'], f['Run']): f['fc'] for f in fcs}
    for s in series:
        y_te = s['y'][s['ntrain']:s['ntrain'] + s['h']]
        for proto in PROTOCOLS:
            fc_rows.append(dict(Series=s['name'], Protocol=proto, Method='ACTUAL', Run=np.nan,
                                **{f'h{i + 1}': v for i, v in enumerate(y_te)}))
            for m in methods:
                try:
                    vals = rsm.loc[(s['name'], m, proto)]
                    r_ = int((vals - vals.median()).abs().idxmin())
                    fc = fcd[(s['name'], m, proto, r_)]
                    fc_rows.append(dict(Series=s['name'], Protocol=proto, Method=m, Run=r_,
                                        **{f'h{i + 1}': v for i, v in enumerate(fc)}))
                except Exception:
                    pass

    readme = [
        'SLTANN experiment - description of the output',
        '',
        'PROTOCOL',
        'Each series: training part (TrainLength) and test part (Horizon h). Validation = last h observations of the training part.',
        'Stochastic methods: hyper-parameters chosen on the validation set (model fitted on training minus validation) by the sum of one-step and multi-step validation RMSE;',
        '  then re-trained on the whole training part N_RUNS times with different random seeds and evaluated on the test part.',
        'Statistical methods (Naive, SNaive, ETS, ARIMA, Theta) are deterministic: model selected by information criterion (AICc) on the whole training part, run once.',
        'OneStep  = one-step-ahead forecasts over the test period with actual lagged values, parameters fixed (no re-estimation).',
        'MultiStep = recursive h-step-ahead forecasts from the forecast origin (official CIF 2016 protocol).',
        '',
        'PROPOSED NETWORK (as written in the manuscript)',
        'xi_t = 1/(1+exp(prod_j(w_j x_{t-j}+b_j))) Eq.(1); zeta_t Eq.(2); xhat_t = beta*xi_t + (1-beta)*zeta_t Eq.(3); objective WMSE Eq.(6).',
        f'PSO: pn={C["pso_pn"]}, maxitr={C["pso_maxitr"]}, vmaps={C["pso_vmaps"]}, [iw1,iw2]={C["pso_iw"]}, [c1i,c1f]={C["pso_c1"]}, [c2i,c2f]={C["pso_c2"]},',
        f'     Rsp={C["pso_rsp"]} (restart when rsc>Rsp), Fil={C["pso_fil"]} (stop when esc>Fil), tolerance={C["pso_tol"]};',
        f'     initial weights/biases U{C["init_wb"]}, smoothing/combination parameters U{C["init_smooth"]}, velocities U{C["init_vel"]}.',
        'Lag p selected from 1..s (Step 2) on the validation set. Ablations use the p selected for the proposed network:',
        '  Proposed-MSE (MSE objective), Proposed-MNM (beta=1, only xi_t), Proposed-ES (beta=0, only zeta_t).',
        '',
        'BENCHMARKS',
        'Naive; SNaive (seasonal naive); ETS (statsmodels ETSModel, all admissible error/trend/damping/seasonal forms, AICc);',
        'ARIMA (SARIMAX, d by KPSS, D by STL seasonal strength>=0.64, stepwise AICc search p,q<=3, P,Q<=1, constant/drift when d+D<=1);',
        'Theta (classical Theta = SES with drift, multiplicative classical decomposition when the seasonality test is significant);',
        'MLP (1 hidden layer tanh, linear output, L-BFGS); SRNN, LSTM, GRU (PyTorch, 1 recurrent layer, linear output, Adam);',
        'PS-ANN (Pi-Sigma network trained by the same PSO); XGBoost (on first differences, lagged differences as inputs).',
        'All neural/ML models use min-max normalisation computed on the estimation data only (no test information).',
        '',
        'METRICS: sMAPE (%) as in CIF 2016, MASE (seasonal in-sample scaling), RMSE, MAPE (%). Per series the MEDIAN over runs is used.',
        '',
        'SERIES-WISE ANALYSIS (sheets *_VsCompetitors, *_Summary, *_Friedman)',
        'Wins/Ties/Losses: number of series in which the median error of the proposed network is lower/equal/higher than the competitor.',
        'SignTest_p: two-sided binomial sign test on wins vs losses (ties excluded).',
        'WilcoxonSeries_p: Wilcoxon signed-rank test over series (paired by series); _Holm = Holm-adjusted over competitors.',
        'FriedmanPostHoc_z_p_Holm: post-hoc test vs the proposed network after Friedman (Demsar 2006), Holm-adjusted.',
        'RunTest_SigBetter/NoDiff/SigWorse: per series, the runs of the proposed network are compared with the competitor:',
        '  Mann-Whitney U for stochastic competitors (independent runs), one-sample Wilcoxon for deterministic competitors;',
        f'  p-values Holm-adjusted within each series over competitors, alpha={C["alpha"]}.',
        'Friedman: series are blocks; Iman-Davenport correction; Nemenyi critical difference (CD) for the diagrams.',
        'Set: Real (CIF-B + Paper = real-world series), CIF-All (72 CIF series), CIF-A (ts1-ts48), CIF-B (ts49-ts72), Paper (6 data sets of the manuscript), All.',
        'Comparison: Main = proposed vs benchmarks; Ablation = proposed vs its ablation variants.',
    ]
    settings = pd.DataFrame([(k, str(v)) for k, v in C.items() if k not in ('signature',)], columns=['Setting', 'Value'])
    with pd.ExcelWriter(xlsx, engine='openpyxl') as wr:
        pd.DataFrame({'README': readme}).to_excel(wr, sheet_name='README', index=False)
        if headline:
            pd.concat(headline, ignore_index=True).to_excel(wr, sheet_name='Headline_sMAPE', index=False)
        for name, df in sheets.items():
            df.to_excel(wr, sheet_name=name[:31], index=False)
        sinfo.to_excel(wr, sheet_name='Series_Info', index=False)
        pd.DataFrame(hp).to_excel(wr, sheet_name='Selected_Hyperparams', index=False)
        runs.to_excel(wr, sheet_name='Runs_All', index=False)
        pd.DataFrame(fc_rows).to_excel(wr, sheet_name='Forecasts_MedianRun', index=False)
        settings.to_excel(wr, sheet_name='Settings', index=False)
        pd.DataFrame({'Message': fails if fails else ['no failures']}).to_excel(wr, sheet_name='Failures_Log', index=False)
    try:
        from openpyxl import load_workbook
        from openpyxl.drawing.image import Image as XLImage
        wb = load_workbook(xlsx)
        for ws in wb.worksheets:
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, w + 2), 60 if ws.title != 'README' else 160)
            ws.freeze_panes = 'A2'
        if images:
            ws = wb.create_sheet('Figures')
            row = 1
            for p in images:
                if os.path.exists(p):
                    img = XLImage(p)
                    ws.add_image(img, f'A{row}')
                    row += int(img.height / 20) + 3
        wb.save(xlsx)
    except Exception as e:
        print('  (figures could not be embedded in Excel; PNG files are in the figures folder):', e)
    if fails:
        print(f'  {len(fails)} warnings/failures are listed in sheet Failures_Log')


if __name__ == '__main__':
    main()
