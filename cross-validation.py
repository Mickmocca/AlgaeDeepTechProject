# --- FULL SCRIPT with CV + T4 GPU auto + temperature/light features (_temp_light variants) ---

from __future__ import annotations
import math, warnings, os, shutil, subprocess
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================== Config ==================
H = 7
MAX_LAG = 6
TEST_FRAC = 0.3
RANDOM_SEED = 42
N_CLUSTERS = 5

# ---- NEW: Cross-validation switches ----
USE_CV   = True          # set False to use the original single split
K_FOLDS  = 5             # CV folds on series with >=14 days
CV_SEED  = 42            # shuffle series before assigning folds

# Paths
OUTPUT_DIR = Path('/content/data_extracted/Data')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_FORECAST_DIR = OUTPUT_DIR / "series_rule_hide7_lgbm_dtw_plots"
PLOTS_FORECAST_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_CLUSTER_DIR = OUTPUT_DIR / "cluster_plots"
PLOTS_CLUSTER_DIR.mkdir(parents=True, exist_ok=True)

CV_DIR = OUTPUT_DIR / "cv"
CV_DIR.mkdir(parents=True, exist_ok=True)

# Data folders
folder_path = Path("/content/data_extracted/Data/csv_response_2")   # series CSVs
METADATA_PATH = Path("/content/data_extracted/Data/csv_response_2/metadata.csv")  # csv_name,temperature,light

# Gather CSV list but IGNORE a metadata.csv that might sit in data folder
CSV_PATHS = [p for p in folder_path.glob("*.csv") if p.name.lower() != "metadata.csv"]

DAY_ALIASES = [
    "Day", "day", "Days", "Time(days)", "Time (days)", "time(days)",
    "Days of cultivation", "Cultivation time (d)", "Cultivation time",
    "Time", "time"
]

np.random.seed(RANDOM_SEED)
warnings.filterwarnings("ignore", category=UserWarning)

# ================== Optional dependencies ==================
LGBM_AVAILABLE = True
try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBM_AVAILABLE = False

XGB_AVAILABLE = True
try:
    from xgboost import XGBRegressor
except Exception:
    XGB_AVAILABLE = False

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

# ================== GPU detection & helpers (NEW) ==================
def has_nvidia_smi() -> bool:
    try:
        out = subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return out.returncode == 0
    except Exception:
        return False

GPU_AVAILABLE = has_nvidia_smi()

def make_lgbm_gpu_or_cpu(**kwargs):
    """
    Try LightGBM GPU first (if installed with GPU); if it errors on fit, caller will catch and retry CPU.
    """
    if not LGBM_AVAILABLE:
        return None
    # LightGBM GPU flags differ by version; we try both styles via kwargs
    params = dict(
        n_estimators=2000,
        learning_rate=0.01,
        max_depth=-1,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=RANDOM_SEED,
    )
    params.update(kwargs)
    if GPU_AVAILABLE:
        # Try newer param name
        gpu_try = params.copy()
        gpu_try.update(dict(device_type='gpu'))
        try:
            return LGBMRegressor(**gpu_try)
        except TypeError:
            # Older builds use 'device'
            gpu_try = params.copy()
            gpu_try.update(dict(device='gpu'))
            try:
                return LGBMRegressor(**gpu_try)
            except TypeError:
                # Fall through to CPU ctor
                pass
    return LGBMRegressor(**params)

def make_xgb_gpu_or_cpu():
    if not XGB_AVAILABLE:
        return None
    base = dict(
        n_estimators=2000, learning_rate=0.01, max_depth=8,
        subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
        random_state=RANDOM_SEED, n_jobs=-1
    )
    if GPU_AVAILABLE:
        base.update(tree_method="gpu_hist", predictor="gpu_predictor")
    else:
        base.update(tree_method="hist")
    return XGBRegressor(**base)

# ================== IO / Utils ==================
def find_day_col(cols: List[str]) -> str:
    for c in cols:
        if c.strip() in DAY_ALIASES:
            return c
    return cols[0]

def load_metadata(meta_path: Path) -> pd.DataFrame:
    if not meta_path.exists():
        print(f"[WARN] Metadata not found: {meta_path} (temperature/light will be NaN)")
        return pd.DataFrame(columns=["csv_name","temperature","light"])
    md = pd.read_csv(meta_path)
    md.columns = [str(c).strip() for c in md.columns]
    keep = [c for c in ["csv_name","temperature","light"] if c in md.columns]
    md = md[keep].copy()
    if "csv_name" in md.columns:
        md["csv_name"] = md["csv_name"].astype(str)
    for col in ["temperature","light"]:
        if col in md.columns:
            md[col] = pd.to_numeric(md[col], errors="coerce")
    return md

def load_panel(paths: List[Path]) -> pd.DataFrame:
    long_rows = []
    for p in paths:
        pth = Path(p)
        if not pth.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            df = pd.read_csv(p, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
        if df.shape[1] < 2:
            continue
        day_col = find_day_col(df.columns.tolist())
        df["_day"] = pd.to_numeric(df[day_col], errors="coerce")
        df = df.dropna(subset=["_day"]).copy()
        biomass_cols = [c for c in df.columns if c not in [day_col, "_day"]]
        biomass_cols = [c for c in biomass_cols if pd.api.types.is_numeric_dtype(df[c])]
        if not biomass_cols:
            continue
        agg_df = (
            df.groupby("_day")[biomass_cols]
            .mean()
            .reset_index()
            .rename(columns={"_day": "day"})
        )
        melt = agg_df.melt(
            id_vars=["day"], value_vars=biomass_cols, var_name="series", value_name="y"
        )
        melt["file"] = pth.name
        melt = melt.dropna(subset=["y"])
        long_rows.append(melt)
    if not long_rows:
        raise RuntimeError(
            f"No usable data found. Ensure CSVs with numeric biomass columns in {folder_path}."
        )
    panel = pd.concat(long_rows, ignore_index=True)
    panel = panel.sort_values(["file", "series", "day"]).reset_index(drop=True)
    panel["series_key"] = panel["file"] + " :: " + panel["series"]
    keys = panel["series_key"].unique().tolist()
    key_to_id = {k: i for i, k in enumerate(keys)}
    panel["series_id"] = panel["series_key"].map(key_to_id).astype(int)
    return panel

def attach_static_features(panel: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    if meta.empty:
        panel["temperature"] = np.nan
        panel["light"] = np.nan
    else:
        panel = panel.merge(
            meta.rename(columns={"csv_name":"file"}),
            on="file", how="left"
        )
    for col in ["temperature","light"]:
        if col not in panel.columns:
            panel[col] = np.nan
        med = pd.to_numeric(panel[col], errors="coerce").median()
        if np.isnan(med):
            med = 0.0
        panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(med).astype(float)
    return panel

def split_series_rule(panel: pd.DataFrame, test_frac: float, seed: int):
    max_by_series = panel.groupby("series_key")["day"].max()
    forced_train = set(max_by_series[max_by_series < 14].index.tolist())
    candidates = set(max_by_series[max_by_series >= 14].index.tolist())
    cand_list = sorted(list(candidates))
    rng = np.random.default_rng(seed)
    rng.shuffle(cand_list)
    n_test = int(len(cand_list) * test_frac)
    test_keys = set(cand_list[:n_test])
    train_keys = forced_train.union(set(cand_list[n_test:]))
    train_panel = panel[panel["series_key"].isin(train_keys)].copy()
    test_panel = panel[panel["series_key"].isin(test_keys)].copy()
    return train_panel, test_panel, sorted(list(train_keys)), sorted(list(test_keys)), sorted(list(forced_train))

# ================== Resample & lags ==================
def resample_daily_one_series(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("day").copy()
    g["day_int"] = g["day"].round().astype(int)
    tmp = g.groupby("day_int").agg(
        y=("y","mean"),
        temperature=("temperature","first"),
        light=("light","first"),
        file=("file","first"),
        series=("series","first"),
        series_key=("series_key","first"),
        series_id=("series_id","first"),
    ).reset_index().rename(columns={"day_int":"day"})
    dmin, dmax = int(tmp["day"].min()), int(tmp["day"].max())
    grid = pd.DataFrame({"day": np.arange(dmin, dmax + 1, 1)})
    tmp = grid.merge(tmp, on="day", how="left")
    tmp["y"] = tmp["y"].interpolate(method="linear", limit_direction="both")
    for col in ["temperature","light","file","series","series_key","series_id"]:
        tmp[col] = tmp[col].ffill().bfill()
    return tmp[["file","series","series_key","series_id","day","y","temperature","light"]]

def resample_daily_panel(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [resample_daily_one_series(g) for _, g in panel.groupby("series_key")],
        ignore_index=True,
    )

def add_lag_features_daily(df: pd.DataFrame, max_lag=7) -> pd.DataFrame:
    out = []
    for _, g in df.groupby("series_key"):
        g = g.sort_values("day").copy()
        for L in range(1, max_lag + 1):
            g[f"lag_{L}"] = g["y"].shift(L)
        out.append(g)
    return pd.concat(out, ignore_index=True)

# ================== DTW & clustering ==================
def z_norm(x: np.ndarray) -> np.ndarray:
    mu, sd = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(sd) or sd == 0: return np.zeros_like(x, dtype=float)
    return (x - mu) / sd

def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    INF = 1e18
    dp = np.full((n+1, m+1), INF, float); dp[0,0] = 0.0
    for i in range(1, n+1):
        ai = a[i-1]
        for j in range(1, m+1):
            bj = b[j-1]
            cost = (ai - bj) ** 2
            dp[i,j] = cost + min(dp[i-1,j], dp[i,j-1], dp[i-1,j-1])
    return float(np.sqrt(dp[n,m]))

def build_train_dtw_clusters(train_daily: pd.DataFrame, n_clusters: int):
    seqs, keys = [], []
    for sk, g in train_daily.groupby("series_key"):
        y = g.sort_values("day")["y"].values
        seqs.append(z_norm(y)); keys.append(sk)
    n = len(seqs)
    if n == 0:
        return {}, {}, pd.DataFrame(columns=["series_key","cluster_id"])
    dist = np.zeros((n,n), float)
    for i in range(n):
        for j in range(i+1, n):
            d = dtw_distance(seqs[i], seqs[j])
            dist[i,j] = dist[j,i] = d
    try:
        ac = AgglomerativeClustering(n_clusters=n_clusters, affinity="precomputed", linkage="average")
    except TypeError:
        ac = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
    labels = ac.fit_predict(dist)
    labels_map = {keys[i]: int(labels[i]) for i in range(n)}

    medoids = {}
    for c in range(n_clusters):
        idx = [i for i, lb in enumerate(labels) if lb == c]
        if not idx: continue
        sub = dist[np.ix_(idx, idx)]
        sums = sub.sum(axis=1)
        medoid_local = idx[int(np.argmin(sums))]
        medoids[c] = seqs[medoid_local]

    cluster_assignments_df = pd.DataFrame({"series_key": keys, "cluster_id": labels.astype(int)})
    return labels_map, medoids, cluster_assignments_df

def assign_cluster_from_medoids(observed_daily: pd.DataFrame, medoids: Dict[int, np.ndarray]) -> int:
    if not medoids: return -1
    y = observed_daily.sort_values("day")["y"].values
    seq = z_norm(y)
    best_c, best_d = None, 1e18
    for c, med in medoids.items():
        d = dtw_distance(seq, med)
        if d < best_d: best_d, best_c = d, c
    return int(best_c) if best_c is not None else -1

def plot_clusters(train_daily: pd.DataFrame, labels_map: Dict[str,int], out_dir: Path):
    if not labels_map: return
    df = train_daily.copy()
    df["cluster_id"] = df["series_key"].map(labels_map)
    for c, g in df.groupby("cluster_id"):
        plt.figure()
        for _, gg in g.groupby("series_key"):
            gg = gg.sort_values("day")
            plt.plot(gg["day"].values, gg["y"].values)
        plt.xlabel("Day"); plt.ylabel("Biomass"); plt.title(f"DTW Cluster {int(c)} (TRAIN only)")
        plt.tight_layout()
        plt.savefig(out_dir / f"cluster_{int(c)}.png"); plt.close()

# ================== One-hot helpers ==================
def cluster_onehot_cols(n_clusters: int) -> List[str]:
    return [f"cluster_{c}" for c in range(n_clusters)]

def add_cluster_onehots(df: pd.DataFrame, labels_map: Dict[str,int], n_clusters: int) -> pd.DataFrame:
    df = df.copy()
    df["cluster_id"] = df["series_key"].map(labels_map).fillna(-1).astype(int)
    for c in range(n_clusters):
        df[f"cluster_{c}"] = (df["cluster_id"] == c).astype(int)
    return df

def cluster_onehot_dict(cluster_id: int, n_clusters: int) -> Dict[str,float]:
    return {f"cluster_{c}": (1.0 if cluster_id == c else 0.0) for c in range(n_clusters)}

# ================== Model training ==================
def build_training_models(model_kind: str, train_daily_lagged: pd.DataFrame, H: int, max_lag: int, feat_extra: Optional[List[str]]=None):
    feat_base = ["series_id", "day"] + [f"lag_{L}" for L in range(1, max_lag + 1)]
    feat_cols_all = feat_base + (feat_extra or [])
    models: Dict[int, Tuple[object, List[str]]] = {}
    for h in range(1, H + 1):
        g = train_daily_lagged.copy()
        fut = g[["series_key","day","y"]].copy()
        fut["day"] = fut["day"] - h
        fut = fut.rename(columns={"y": f"y_plus_{h}"})
        df_h = g.merge(fut, on=["series_key","day"], how="left")
        for col in feat_cols_all:
            if col not in df_h.columns:
                df_h[col] = 0.0
        df_h = df_h.dropna(subset=feat_cols_all + [f"y_plus_{h}"])
        if len(df_h) < 20:
            continue
        X_df = df_h[feat_cols_all].astype(float)
        y_ser = df_h[f"y_plus_{h}"].astype(float)

        if model_kind == "lgbm":
            if not LGBM_AVAILABLE:
                est = RandomForestRegressor(n_estimators=2000, random_state=RANDOM_SEED, n_jobs=-1)
            else:
                est = make_lgbm_gpu_or_cpu()
        elif model_kind == "xgb":
            if not XGB_AVAILABLE:
                est = RandomForestRegressor(n_estimators=2000, random_state=RANDOM_SEED, n_jobs=-1)
            else:
                est = make_xgb_gpu_or_cpu()
        elif model_kind == "rf":
            est = RandomForestRegressor(n_estimators=2000, max_depth=None, random_state=RANDOM_SEED, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        # Fit; if LGBM GPU ctor succeeded but build lacks GPU, retry CPU
        try:
            est.fit(X_df, y_ser)
        except Exception as e:
            if model_kind == "lgbm" and LGBM_AVAILABLE:
                # Retry CPU cleanly
                est = LGBMRegressor(
                    n_estimators=2000, learning_rate=0.01, max_depth=-1,
                    subsample=1.0, colsample_bytree=1.0, random_state=RANDOM_SEED
                )
                est.fit(X_df, y_ser)
            else:
                raise e
        models[h] = (est, feat_cols_all)
    return models

# ================== GP & feature extraction ==================
def fit_gp_on_observed(observed: pd.DataFrame):
    if observed.empty: return None
    x = observed["day"].values.reshape(-1,1); y = observed["y"].values
    if len(x) < 3: return None
    ls = 1.0 if len(np.unique(x)) == 1 else max(0.1, (x.max()-x.min())/5.0)
    kernel = C(1.0,(1e-3,1e3)) * RBF(length_scale=ls, length_scale_bounds=(1e-2,1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6,1e1))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0, normalize_y=True, n_restarts_optimizer=3, random_state=RANDOM_SEED)
    try:
        gp.fit(x,y)
    except Exception:
        gp = GaussianProcessRegressor(kernel=C(1.0)*RBF(length_scale=max(ls,1.0))+WhiteKernel(noise_level=1e-2), alpha=0.0, normalize_y=True, random_state=RANDOM_SEED)
        gp.fit(x,y)
    return gp

def last_state_from_observed_daily(obs_daily_lagged: pd.DataFrame, sk: str, static_map: Dict[str, Dict[str,float]]) -> Dict[str,float]:
    g = obs_daily_lagged[obs_daily_lagged["series_key"] == sk].sort_values("day")
    if g.empty: return {}
    last = g.iloc[-1]
    feat = {"series_id": float(last["series_id"]), "day": float(last["day"])}
    yT = float(last["y"])
    for L in range(1, MAX_LAG + 1):
        v = last.get(f"lag_{L}", np.nan)
        feat[f"lag_{L}"] = float(v) if not pd.isna(v) else yT
    stat = static_map.get(sk, {})
    feat["temperature"] = float(stat.get("temperature", np.nan))
    feat["light"] = float(stat.get("light", np.nan))
    if not np.isfinite(feat["temperature"]): feat["temperature"] = 0.0
    if not np.isfinite(feat["light"]): feat["light"] = 0.0
    return feat

# ================== Forecast (multi-model) ==================
def _pairwise_mean(a: List[float], b: List[float]) -> List[float]:
    out = []
    for i in range(len(a)):
        vals = []
        for v in (a[i], b[i]):
            if v is None: continue
            if isinstance(v, float) and math.isnan(v): continue
            vals.append(v)
        out.append(float(np.mean(vals)) if vals else np.nan)
    return out

def forecast_7d_multi(
    sk: str,
    models: Dict[str, Dict[int, Tuple[object, List[str]]]],
    feat_base: Dict[str, float],
    cluster_id: int,
    last_day: int,
    gp_model,
    n_clusters: int,
    last_y: float,
) -> pd.DataFrame:
    days_future = np.arange(int(last_day) + 1, int(last_day) + H + 1, 1)
    pred = {"pred_naive": [float(last_y)] * H}

    pred_gp = [np.nan] * H
    if gp_model is not None:
        mu, _ = gp_model.predict(days_future.reshape(-1, 1), return_std=True)
        pred_gp = mu.tolist()
    pred["pred_gp"] = pred_gp

    for name, model_pack in models.items():
        series = [np.nan] * H
        use_cluster = ("_cluster" in name)
        xrow = dict(feat_base)
        if use_cluster:
            xrow.update(cluster_onehot_dict(cluster_id, n_clusters))
        for h in range(1, H + 1):
            pack = model_pack.get(h)
            if pack is None: continue
            est, feat_cols = pack
            xdf = pd.DataFrame([xrow])
            for col in feat_cols:
                if col not in xdf.columns:
                    xdf[col] = 0.0
            xdf = xdf[feat_cols].astype(float)
            try:
                series[h - 1] = float(est.predict(xdf)[0])
            except Exception:
                yhat = est.predict(xdf)
                series[h - 1] = float(np.array(yhat).reshape(-1)[0])
        pred[f"pred_{name}"] = series

        ens = []
        for i in range(H):
            vals = [v for v in [pred_gp[i], series[i]] if (v is not None and not (isinstance(v, float) and math.isnan(v)))]
            ens.append(float(np.mean(vals)) if vals else np.nan)
        pred[f"pred_ens_{name}"] = ens

    if "pred_ens_lgbm_base" in pred and "pred_ens_lgbm_cluster" in pred:
        pred["pred_ens_base"] = pred["pred_ens_lgbm_base"]
        pred["pred_ens_cluster"] = pred["pred_ens_lgbm_cluster"]

    def list_tree_preds(prefixes: List[str]) -> List[Tuple[str,str,str]]:
        bag = []
        for fam in prefixes:
            for var in ["base","cluster","base_temp_light","cluster_temp_light"]:
                key = f"pred_{fam}_{var}"
                if key in pred:
                    bag.append((fam, var, key))
        return bag

    tree_variants = list_tree_preds(["lgbm","xgb","rf"])
    for i in range(len(tree_variants)):
        famA, varA, keyA = tree_variants[i]
        for j in range(i + 1, len(tree_variants)):
            famB, varB, keyB = tree_variants[j]
            if varA != varB:
                continue
            serA, serB = pred[keyA], pred[keyB]
            pair_name = f"pred_pair_{famA}_{varA}__{famB}_{varB}"
            pred[pair_name] = _pairwise_mean(serA, serB)

    df = {"series_key": [sk]*H, "horizon": list(range(1,H+1)), "day_future": days_future}
    df.update(pred)
    return pd.DataFrame(df)

# ================== Metrics & plotting ==================
def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1.0, denom)
    return 100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom)

def _safe_div(a,b,eps=1e-8): return a / np.where(np.abs(b) < eps, eps, b)

def evaluate_hidden(hidden_panel: pd.DataFrame, forecasts: pd.DataFrame, observed_panel: Optional[pd.DataFrame]=None):
    act = hidden_panel[["series_key","day","y"]].rename(columns={"day":"day_future","y":"y_true"})
    join = forecasts.merge(act, on=["series_key","day_future"], how="left")

    mase_scale = {}
    if observed_panel is not None and not observed_panel.empty:
        for sk, g in observed_panel.groupby("series_key"):
            g = g.sort_values("day")
            y = g["y"].values.astype(float)
            if len(y) >= 2:
                denom = np.mean(np.abs(y[1:] - y[:-1]))
                if np.isfinite(denom) and denom > 0:
                    mase_scale[sk] = denom

    def compute_metrics(df, col):
        df = df.dropna(subset=[col,"y_true"])
        if df.empty:
            return {"RMSE":np.nan,"MAE":np.nan,"sMAPE":np.nan,"WAPE":np.nan,"MAPE":np.nan,"MdAPE":np.nan,
                    "MBE":np.nan,"R2":np.nan,"r":np.nan,"NRMSE_mean":np.nan,"RMSLE":np.nan,"MASE":np.nan,"n":0}
        y = df["y_true"].astype(float).values
        yhat = df[col].astype(float).values
        n = len(y)
        rmse = float(np.sqrt(np.mean((yhat - y)**2)))
        mae  = float(np.mean(np.abs(yhat - y)))
        sm   = float(smape(y, yhat))
        wape = float(100.0 * np.sum(np.abs(yhat - y)) / np.sum(np.abs(y))) if np.sum(np.abs(y)) > 0 else np.nan
        mape = float(100.0 * np.mean(np.abs(_safe_div(yhat - y, y))))
        mdape= float(100.0 * np.median(np.abs(_safe_div(yhat - y, y))))
        mbe  = float(np.mean(yhat - y))
        ss_res, ss_tot = np.sum((yhat - y)**2), np.sum((y - np.mean(y))**2)
        r2 = float(1.0 - ss_res/ss_tot) if ss_tot > 0 else np.nan
        try: r = float(np.corrcoef(y, yhat)[0,1])
        except Exception: r = np.nan
        nrmse_mean = float(rmse / np.mean(np.abs(y))) if np.mean(np.abs(y)) > 0 else np.nan
        if np.min(y) >= 0 and np.min(yhat) >= 0:
            rmsle = float(np.sqrt(np.mean((np.log1p(yhat) - np.log1p(y)) ** 2)))
        else:
            rmsle = np.nan
        mase_vals = []
        if mase_scale:
            for _, row in df.iterrows():
                sk = row["series_key"]
                scale = mase_scale.get(sk, np.nan)
                if np.isfinite(scale) and scale > 0:
                    mase_vals.append(abs(row[col] - row["y_true"]) / scale)
        mase = float(np.mean(mase_vals)) if mase_vals else np.nan
        return {"RMSE":rmse,"MAE":mae,"sMAPE":sm,"WAPE":wape,"MAPE":mape,"MdAPE":mdape,
                "MBE":mbe,"R2":r2,"r":r,"NRMSE_mean":nrmse_mean,"RMSLE":rmsle,"MASE":mase,"n":int(n)}

    pred_cols = [c for c in join.columns if c.startswith("pred_")]
    order_first = [c for c in ["pred_naive","pred_gp"] if c in pred_cols]
    others = sorted([c for c in pred_cols if c not in order_first])
    eval_order = order_first + others

    # Overall
    overall_rows = []
    for col in eval_order:
        name = col.replace("pred_","")
        overall_rows.append({"model":name, **compute_metrics(join, col)})
    overall_df = pd.DataFrame(overall_rows)

    # Per-series (limited set)
    keep_prefixes = [
        "pred_naive","pred_gp",
        "pred_lgbm_base","pred_lgbm_cluster",
        "pred_xgb_base","pred_xgb_cluster",
        "pred_rf_base","pred_rf_cluster",
        "pred_ens_lgbm_base","pred_ens_lgbm_cluster",
        "pred_ens_xgb_base","pred_ens_xgb_cluster",
        "pred_ens_rf_base","pred_ens_rf_cluster",
        "pred_pair_lgbm_base__xgb_base","pred_pair_lgbm_base__rf_base","pred_pair_xgb_base__rf_base",
        "pred_pair_lgbm_cluster__xgb_cluster","pred_pair_lgbm_cluster__rf_cluster","pred_pair_xgb_cluster__rf_cluster",
        "pred_lgbm_base_temp_light","pred_lgbm_cluster_temp_light",
        "pred_xgb_base_temp_light","pred_xgb_cluster_temp_light",
        "pred_rf_base_temp_light","pred_rf_cluster_temp_light",
        "pred_ens_lgbm_base_temp_light","pred_ens_lgbm_cluster_temp_light",
        "pred_ens_xgb_base_temp_light","pred_ens_xgb_cluster_temp_light",
        "pred_ens_rf_base_temp_light","pred_ens_rf_cluster_temp_light",
        "pred_pair_lgbm_base_temp_light__xgb_base_temp_light",
        "pred_pair_lgbm_base_temp_light__rf_base_temp_light",
        "pred_pair_xgb_base_temp_light__rf_base_temp_light",
        "pred_pair_lgbm_cluster_temp_light__xgb_cluster_temp_light",
        "pred_pair_lgbm_cluster_temp_light__rf_cluster_temp_light",
        "pred_pair_xgb_cluster_temp_light__rf_cluster_temp_light",
    ]
    keep_cols = [c for c in keep_prefixes if c in pred_cols]
    per_series = []
    for sk, g in join.groupby("series_key"):
        for col in keep_cols:
            m = compute_metrics(g, col)
            m["series_key"] = sk
            m["model"] = col.replace("pred_","")
            per_series.append(m)
    per_series_df = pd.DataFrame(per_series)

    # Per-horizon
    per_h_rows = []
    if "horizon" in join.columns:
        for h, gh in join.groupby("horizon"):
            for col in eval_order:
                name = col.replace("pred_","")
                per_h_rows.append({"horizon":int(h), "model":name, **compute_metrics(gh, col)})
    per_horizon_df = pd.DataFrame(per_h_rows)

    return join, overall_df, per_series_df, per_horizon_df

def plot_test_series(observed, hidden, fc, out_path: Path, title: str):
    plt.figure(figsize=(9,6))
    if not observed.empty:
        plt.plot(observed["day"].values, observed["y"].values, marker="o", linestyle="-", label="Observed (≤ cutoff)")
    if not hidden.empty:
        plt.plot(hidden["day"].values, hidden["y"].values, marker="o", linestyle="--", label="Hidden actuals (7d)")
    if not fc.empty:
        plot_order = [
            ("pred_naive","Naive"),("pred_gp","GP"),
            ("pred_lgbm_base","LGBM (base)"),("pred_lgbm_cluster","LGBM (+DTW)"),
            ("pred_xgb_base","XGB (base)"),("pred_xgb_cluster","XGB (+DTW)"),
            ("pred_rf_base","RF (base)"),("pred_rf_cluster","RF (+DTW)"),
            ("pred_pair_lgbm_base__xgb_base","Pair: LGBM+XGB (base)"),
            ("pred_pair_lgbm_base__rf_base","Pair: LGBM+RF (base)"),
            ("pred_pair_xgb_base__rf_base","Pair: XGB+RF (base)"),
            ("pred_pair_lgbm_cluster__xgb_cluster","Pair: LGBM+XGB (+DTW)"),
            ("pred_pair_lgbm_cluster__rf_cluster","Pair: LGBM+RF (+DTW)"),
            ("pred_pair_xgb_cluster__rf_cluster","Pair: XGB+RF (+DTW)"),
            ("pred_lgbm_base_temp_light","LGBM (base+T,L)"),
            ("pred_lgbm_cluster_temp_light","LGBM (+DTW+T,L)"),
            ("pred_xgb_base_temp_light","XGB (base+T,L)"),
            ("pred_xgb_cluster_temp_light","XGB (+DTW+T,L)"),
            ("pred_rf_base_temp_light","RF (base+T,L)"),
            ("pred_rf_cluster_temp_light","RF (+DTW+T,L)"),
            ("pred_pair_lgbm_base_temp_light__xgb_base_temp_light","Pair: LGBM+XGB (base+T,L)"),
            ("pred_pair_lgbm_base_temp_light__rf_base_temp_light","Pair: LGBM+RF (base+T,L)"),
            ("pred_pair_xgb_base_temp_light__rf_base_temp_light","Pair: XGB+RF (base+T,L)"),
            ("pred_pair_lgbm_cluster_temp_light__xgb_cluster_temp_light","Pair: LGBM+XGB (+DTW+T,L)"),
            ("pred_pair_lgbm_cluster_temp_light__rf_cluster_temp_light","Pair: LGBM+RF (+DTW+T,L)"),
            ("pred_pair_xgb_cluster_temp_light__rf_cluster_temp_light","Pair: XGB+RF (+DTW+T,L)"),
        ]
        for col, lbl in plot_order:
            if col in fc.columns:
                plt.plot(fc["day_future"].values, fc[col].values, marker="x", linestyle=":", label=lbl, alpha=0.9)
    plt.xlabel("Day"); plt.ylabel("Biomass"); plt.title(title)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(out_path); plt.close()

# ================== Single split OR CV runner (NEW) ==================
def run_one_split(panel: pd.DataFrame, train_keys: List[str], test_keys: List[str], out_prefix_dir: Path):
    # 1) materialize train/test panels
    train_panel = panel[panel["series_key"].isin(train_keys)].copy()
    test_panel_all = panel[panel["series_key"].isin(test_keys)].copy()

    # 2) Resample TRAIN, DTW clustering
    train_daily = resample_daily_panel(train_panel)
    labels_map, medoids, cluster_assign_train = build_train_dtw_clusters(train_daily, N_CLUSTERS)

    # save cluster map if desired
    out_prefix_dir.mkdir(parents=True, exist_ok=True)
    cluster_assign_train.to_csv(out_prefix_dir / "cluster_assignments.csv", index=False)
    plot_clusters(train_daily, labels_map, out_prefix_dir / "cluster_plots") if (out_prefix_dir / "cluster_plots").exists() else plot_clusters(train_daily, labels_map, PLOTS_CLUSTER_DIR)

    # 3) TRAIN features
    train_daily_lagged = add_lag_features_daily(train_daily, MAX_LAG)
    if labels_map:
        train_daily_lagged = add_cluster_onehots(train_daily_lagged, labels_map, N_CLUSTERS)
    else:
        for c in range(N_CLUSTERS):
            train_daily_lagged[f"cluster_{c}"] = 0
    cluster_cols = [c for c in cluster_onehot_cols(N_CLUSTERS) if c in train_daily_lagged.columns]

    # 3.1 static map for inference
    static_map: Dict[str, Dict[str,float]] = (
        train_daily.groupby("series_key")[["temperature","light"]].first().to_dict(orient="index")
    )
    tmp_stat = test_panel_all.groupby("series_key")[["temperature","light"]].first()
    for sk, row in tmp_stat.iterrows():
        static_map.setdefault(sk, {"temperature": float(row["temperature"]), "light": float(row["light"])})

    # 4) Train models (GPU where possible)
    models_all: Dict[str, Dict[int, Tuple[object, List[str]]]] = {}
    TL = ["temperature","light"]

    # Originals
    models_all["lgbm_base"]    = build_training_models("lgbm", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=[])
    models_all["lgbm_cluster"] = build_training_models("lgbm", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols)
    if XGB_AVAILABLE:
        models_all["xgb_base"]    = build_training_models("xgb", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=[])
        models_all["xgb_cluster"] = build_training_models("xgb", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols)
    else:
        print("[WARN] xgboost not found; skipping XGB models.")
    models_all["rf_base"]    = build_training_models("rf", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=[])
    models_all["rf_cluster"] = build_training_models("rf", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols)

    # With temp & light
    models_all["lgbm_base_temp_light"]    = build_training_models("lgbm", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=TL)
    models_all["lgbm_cluster_temp_light"] = build_training_models("lgbm", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols + TL)
    if XGB_AVAILABLE:
        models_all["xgb_base_temp_light"]    = build_training_models("xgb", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=TL)
        models_all["xgb_cluster_temp_light"] = build_training_models("xgb", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols + TL)
    models_all["rf_base_temp_light"]    = build_training_models("rf", train_daily_lagged.drop(columns=cluster_cols, errors="ignore"), H, MAX_LAG, feat_extra=TL)
    models_all["rf_cluster_temp_light"] = build_training_models("rf", train_daily_lagged, H, MAX_LAG, feat_extra=cluster_cols + TL)

    # 5) Forecast on TEST (hide last 7d)
    forecasts_list, hidden_collect, observed_collect = [], [], []
    for sk in sorted(test_keys):
        g = test_panel_all[test_panel_all["series_key"] == sk].sort_values("day")
        if g.empty: continue
        cutoff = float(g["day"].max()) - H
        observed = g[g["day"] <= cutoff].copy()
        hidden   = g[g["day"] >  cutoff].copy()
        if observed.empty or hidden.empty:
            continue

        gp_model = fit_gp_on_observed(observed)
        obs_daily = resample_daily_one_series(observed)
        obs_daily_lagged = add_lag_features_daily(obs_daily, MAX_LAG)
        feat = last_state_from_observed_daily(obs_daily_lagged, sk, static_map)
        if not feat: continue
        last_day = int(feat["day"])
        last_y   = float(obs_daily.sort_values("day").iloc[-1]["y"])
        cluster_id = assign_cluster_from_medoids(obs_daily, medoids) if len(medoids) > 0 else -1

        fc = forecast_7d_multi(
            sk=sk, models=models_all, feat_base=feat, cluster_id=cluster_id,
            last_day=last_day, gp_model=gp_model, n_clusters=N_CLUSTERS, last_y=last_y,
        )
        if not fc.empty:
            forecasts_list.append(fc)
            hidden_collect.append(hidden.assign(split="hidden"))
            observed_collect.append(observed.assign(split="observed"))

    forecasts = (pd.concat(forecasts_list, ignore_index=True) if forecasts_list
                 else pd.DataFrame(columns=["series_key","horizon","day_future","pred_naive","pred_gp"]))
    hidden_panel   = (pd.concat(hidden_collect, ignore_index=True) if hidden_collect
                      else pd.DataFrame(columns=["series_key","day","y"]))
    observed_panel = (pd.concat(observed_collect, ignore_index=True) if observed_collect
                      else pd.DataFrame(columns=["series_key","day","y"]))

    # 6) Evaluate
    joined, overall_df, per_series_df, per_horizon_df = evaluate_hidden(hidden_panel, forecasts, observed_panel)

    # 7) Save per split
    out_join     = out_prefix_dir / "forecast_7d_joined.csv"
    out_overall  = out_prefix_dir / "metrics_overall.csv"
    out_per      = out_prefix_dir / "metrics_per_series.csv"
    out_per_h    = out_prefix_dir / "metrics_per_horizon.csv"
    out_fc_only  = out_prefix_dir / "forecasts_only.csv"
    out_plots    = out_prefix_dir / "plots"
    out_plots.mkdir(parents=True, exist_ok=True)

    joined.to_csv(out_join, index=False)
    overall_df.to_csv(out_overall, index=False)
    per_series_df.to_csv(out_per, index=False)
    per_horizon_df.to_csv(out_per_h, index=False)
    forecasts.to_csv(out_fc_only, index=False)

    if not forecasts.empty:
        for sk in forecasts["series_key"].unique():
            obs = observed_panel[observed_panel["series_key"] == sk] if not observed_panel.empty else pd.DataFrame()
            hid = hidden_panel[hidden_panel["series_key"] == sk] if not hidden_panel.empty else pd.DataFrame()
            fc  = forecasts[forecasts["series_key"] == sk]
            out_png = out_plots / f"{sk.replace(' :: ', '__').replace('/', '_')}.png"
            title = f"TEST series (hide last 7d): {sk}"
            plot_test_series(obs, hid, fc, out_png, title)

    return dict(
        train_keys=train_keys, test_keys=test_keys,
        paths=dict(join=str(out_join), overall=str(out_overall), per_series=str(out_per), per_horizon=str(out_per_h))
    )

# ================== CV fold maker (NEW) ==================
def make_series_kfolds(panel: pd.DataFrame, k: int, seed: int):
    """Return list of (train_keys, test_keys) for K folds.
       Only series with max(day) >= 14 are eligible for TEST; <14 always go to TRAIN."""
    max_by_series = panel.groupby("series_key")["day"].max()
    eligible = sorted(max_by_series[max_by_series >= 14].index.tolist())
    always_train = sorted(max_by_series[max_by_series < 14].index.tolist())

    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)

    # GroupKFold by "file" to avoid leaking same csv across folds?
    # We’ll just do simple chunking of shuffled eligible series.
    folds = []
    n = len(eligible)
    if n == 0:
        return [(eligible + always_train, [])]
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    idx = 0
    for i in range(k):
        test_i = eligible[idx:idx+sizes[i]]
        idx += sizes[i]
        train_i = [s for s in eligible if s not in test_i]
        train_keys = sorted(list(set(train_i + always_train)))
        test_keys  = sorted(test_i)
        folds.append((train_keys, test_keys))
    return folds

# ================== Main ==================
def main():
    if not CSV_PATHS:
        raise RuntimeError(f"No CSV files found in {folder_path}. Place your series CSVs there.")

    print(f"[INFO] GPU detected: {GPU_AVAILABLE}")
    if XGB_AVAILABLE:
        print("[INFO] XGBoost will use:", "GPU ('gpu_hist')" if GPU_AVAILABLE else "CPU ('hist')")
    if LGBM_AVAILABLE:
        print("[INFO] LightGBM will TRY GPU and fall back to CPU automatically.")

    # 0) Load metadata + panel
    meta = load_metadata(METADATA_PATH)
    panel = load_panel(CSV_PATHS)
    panel = attach_static_features(panel, meta)

    if USE_CV:
        # Clean CV dir
        if CV_DIR.exists():
            # keep, but you can wipe old runs by uncommenting next line:
            # shutil.rmtree(CV_DIR); CV_DIR.mkdir(parents=True, exist_ok=True)
            pass
        folds = make_series_kfolds(panel, K_FOLDS, seed=CV_SEED)
        cv_rows = []
        for i, (train_keys, test_keys) in enumerate(folds, start=1):
            fold_dir = CV_DIR / f"fold_{i}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[CV] Fold {i}/{K_FOLDS} — TRAIN={len(train_keys)} series, TEST={len(test_keys)} series")
            res = run_one_split(panel, train_keys, test_keys, out_prefix_dir=fold_dir)

            # Bring in overall metrics for quick summary
            df_overall = pd.read_csv(res["paths"]["overall"])
            df_overall.insert(0, "fold", i)
            cv_rows.append(df_overall)

        # Aggregate CV summary
        if cv_rows:
            cv_all = pd.concat(cv_rows, ignore_index=True)
            # compute means & std across folds per model
            agg = (cv_all.groupby("model")
                          .agg({c:"mean" for c in cv_all.columns if c not in ["fold","model"]})
                          .reset_index())
            agg_std = (cv_all.groupby("model")
                             .agg({c:"std" for c in cv_all.columns if c not in ["fold","model"]})
                             .reset_index())
            agg.to_csv(CV_DIR / "cv_summary_mean.csv", index=False)
            agg_std.to_csv(CV_DIR / "cv_summary_std.csv", index=False)
            cv_all.to_csv(CV_DIR / "cv_all_overall_metrics.csv", index=False)
            print(f"\n[CV] Saved: {CV_DIR/'cv_summary_mean.csv'} and std at {CV_DIR/'cv_summary_std.csv'}")
        else:
            print("[CV] No folds produced metrics (check your data).")

    else:
        # Original single split path
        train_panel, test_panel_all, train_keys, test_keys, forced_train = split_series_rule(panel, TEST_FRAC, RANDOM_SEED)
        print(f"[Rule] TRAIN total: {len(train_keys)}; TEST total: {len(test_keys)}; Forced TRAIN (<14d): {len(forced_train)}")
        out_dir_single = OUTPUT_DIR / "single_split"
        out_dir_single.mkdir(parents=True, exist_ok=True)
        res = run_one_split(panel, train_keys, test_keys, out_prefix_dir=out_dir_single)
        print(f"[DONE] Single-split outputs in: {out_dir_single}")

if __name__ == "__main__":
    main()
