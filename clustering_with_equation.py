# =====================  BIOMASS EVAL PIPELINE (gap≤2 + shape-classify + capped asymptote)  =====================
# Selection criterion: **SHAPE CLASSIFIER** (trend/curvature/saturation/decay measured up to TRAIN_END_DAY)

# --- CONFIG ---
DATA_DIR = "/content/drive/MyDrive/biomass/data"     # folder to scan (recursive)
FILE_PATHS = []                                       # or list explicit files; leave [] to scan DATA_DIR
SERIES_REGEX = r"^(cv_|wt|oe|treatment|cond|control|biomass)"  # which columns are series (else: numeric≠Day)
DAY_COLUMN_OVERRIDE = {}                               # e.g. {".../115.csv": "Time (Day)"}
TRAIN_END_DAY = 7.0                                    # train on days ≤ this
OUTPUT_ROOT = "/content/biomass_eval_gap2_shape"       # where to save CSV summaries
DO_PLOTS = False                                       # True = show plotly figure for each series

# --- SETUP ---
!pip -q install tqdm > /dev/null
import os, re, glob, unicodedata, numpy as np, pandas as pd, warnings
from scipy.optimize import curve_fit
from tqdm.auto import tqdm
warnings.filterwarnings("ignore", category=RuntimeWarning)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ------------------------------- helpers -------------------------------
def read_any(fp):
    if fp.lower().endswith(".xlsx"):
        return pd.read_excel(fp)
    try:
        return pd.read_csv(fp, sep=None, engine="python")
    except Exception:
        for enc in ["utf-8-sig","utf-8","cp1252","latin-1"]:
            try:
                return pd.read_csv(fp, sep=None, engine="python", encoding=enc)
            except Exception:
                pass
        return pd.read_csv(fp)

def safe_name(s, maxlen=80):
    s = unicodedata.normalize("NFKD", s).encode("ascii","ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:maxlen]

def pick_day_and_series(df, fp):
    if fp in DAY_COLUMN_OVERRIDE:
        dcol = DAY_COLUMN_OVERRIDE[fp]
    else:
        dcol = next((c for c in df.columns if c.strip().lower() in {"day","time (day)","time_day","time","t"}), None)
    day = pd.to_numeric(df[dcol], errors="coerce").to_numpy(float) if dcol else np.arange(len(df), dtype=float)
    pat = re.compile(SERIES_REGEX, re.I)
    series = [c for c in df.columns if pat.search(c)]
    if not series:
        series = [c for c in df.select_dtypes(include=[float,int]).columns if c != dcol]
    return day, series, dcol

def max_day_gap(days: np.ndarray) -> float:
    d = np.unique(days[~np.isnan(days)])
    if d.size < 2:
        return 0.0
    return float(np.max(np.diff(np.sort(d))))

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    m = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if m.sum()==0:
        return dict(RMSE=np.nan, MAE=np.nan, R2=np.nan, sMAPE=np.nan, N=0, SSE=np.nan, SST=np.nan)
    yt, yp = y_true[m], y_pred[m]
    err = yt-yp
    rmse = float(np.sqrt(np.mean(err**2)))
    mae  = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - yt.mean())**2))
    r2   = float(1 - ss_res/ss_tot) if ss_tot>1e-12 else np.nan
    smape = float(np.mean(2*np.abs(err)/(np.abs(yt)+np.abs(yp)+1e-9))*100)
    return dict(RMSE=rmse, MAE=mae, R2=r2, sMAPE=smape, N=int(m.sum()), SSE=ss_res, SST=ss_tot)

# ------------------------------- linear + piecewise families -------------------------------
def make_lin_then_flat_predictor(x_tr, y_tr, cut_day=7.0):
    a, b = np.polyfit(x_tr, y_tr, 1)
    y7 = a*cut_day + b
    def pred(u):
        u = np.asarray(u, float)
        return np.where(u <= cut_day, a*u + b, y7)
    return pred

def make_linexp_decay_predictor(x_tr, y_tr, cut_day=7.0,
                                k_grid=(0.05, 0.1, 0.2, 0.3),
                                floor_grid=(0.0,)):
    a, b = np.polyfit(x_tr, y_tr, 1)
    y_cut = a*cut_day + b
    def factory(k, floor):
        def pred(u):
            u = np.asarray(u, float)
            y_lin = a*u + b
            post = y_cut*np.exp(-k*np.maximum(0.0, u - cut_day)) + floor*(1.0 - np.exp(-k*np.maximum(0.0, u - cut_day)))
            return np.where(u <= cut_day, y_lin, post)
        return pred
    return [factory(k, f) for k in k_grid for f in floor_grid]

# ------------------------------- parametric models -------------------------------
def f_linear(x,a,b): return a*x + b
def f_logistic(x,L,k,x0,off): return L/(1+np.exp(-k*(x-x0))) + off
def f_gompertz(x,A,b,c,off):  return A*np.exp(-b*np.exp(-c*x)) + off
def f_mm(x,Vmax,Km,off):      return Vmax * x/(Km + x) + off
def f_exp(x,A,k,off):         return A*(1 - np.exp(-k*x)) + off  # simple saturating

MODEL = {
    "linear":   (f_linear,   [0.2, 0.0],                ([-np.inf,-np.inf],[np.inf,np.inf])),
    "logistic": (f_logistic, [0.6, 0.4, 2.0, 0.0],      ([1e-6,1e-6,-np.inf,-np.inf],[np.inf,5.0,np.inf,np.inf])),
    "gompertz": (f_gompertz, [0.6, 1.0, 0.3, 0.0],      ([1e-6,1e-6,1e-6,-np.inf],[np.inf,5.0,2.0,np.inf])),
    "mm":       (f_mm,       [0.6, 1.0, 0.0],           ([1e-6,1e-6,-np.inf],[np.inf,np.inf,np.inf])),
    "exp":      (f_exp,      [0.6, 0.3, 0.0],           ([1e-6,1e-6,-np.inf],[np.inf,5.0,np.inf])),
}
CANDIDATES = ["gompertz","logistic","mm","exp","linear","linflat","linexpdecay"]

def fit_model(name, x, y):
    """Fit parametric models; apply a soft asymptote cap for saturating families:
       asymptote ≤ 1.5× last train value (cap amplitude/Vmax)."""
    fn,p0,(lb,ub) = MODEL[name]
    p0 = p0.copy(); lb=np.array(lb,float); ub=np.array(ub,float)
    if name in ("logistic","gompertz","mm","exp"):
        off0 = float(np.nanmin(y))
        amp0 = max(float(np.nanmax(y)) - off0, 0.05)
        last = float(y[-1])
        asym_cap = max(1e-6, 1.5*last)
        if name in ("logistic","gompertz","mm"):
            ub[0] = min(ub[0], asym_cap - off0)
        p0[-1] = off0; p0[0] = amp0
    popt,_ = curve_fit(fn, x, y, p0=p0, bounds=(lb,ub), maxfev=20000)
    return popt, (lambda u: fn(np.asarray(u,float), *popt))

# ------------------------------- shape-classifier helpers -------------------------------
def _nan_clean(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]

def _spearman(x, y):
    x, y = _nan_clean(x, y)
    if x.size < 3: return 0.0
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0,1])

def _slope(x, y):
    x, y = _nan_clean(x, y)
    if x.size < 2: return 0.0
    a, b = np.polyfit(x, y, 1)
    return float(a)

def _curvature(x, y):
    """Quadratic coefficient a2 from y ~ a2*x^2 + a1*x + a0 . Negative => concave-down (saturating)."""
    x, y = _nan_clean(x, y)
    if x.size < 3: return 0.0
    a2, a1, a0 = np.polyfit(x, y, 2)
    return float(a2)

def _plateau_index(x, y, cut_day):
    """How close the last train value is to the train max; 1≈at plateau, 0≈far from plateau."""
    x, y = _nan_clean(x, y)
    if x.size == 0: return 0.0
    train = x <= cut_day
    if not np.any(train): return 0.0
    y_tr = y[train]
    last = float(y_tr[-1])
    ymax = float(np.nanmax(y_tr))
    ymin = float(np.nanmin(y_tr))
    rng  = max(1e-9, ymax - ymin)
    return float((last - ymin) / rng)

def _early_decay_after_cut(x, y, cut_day):
    """Detects a clear decline after cut_day vs. the value at cut_day."""
    x, y = _nan_clean(x, y)
    if x.size < 2: return False
    if not (x.min() <= cut_day <= x.max()): return False
    y_at_cut = float(np.interp(cut_day, x, y))
    post = y[x > cut_day]
    if post.size < 1:
        return False
    post_head = post[:min(3, post.size)]
    return bool(np.nanmedian(post_head) < y_at_cut - 0.03*max(1.0, abs(y_at_cut)))

def classify_model_by_shape(x_all, y_all, cut_day=7.0):
    """
    Heuristic classifier → one of: 'linexpdecay','linflat','mm','exp','gompertz','logistic','linear'
    Priority:
      - if early decay after cut → linexpdecay
      - if ~flat slope and high plateau index → linflat
      - else if positive slope:
          * concave-down (a2<0): choose saturating family (gompertz by default)
          * concave-up  (a2>0): choose 'exp'
          * near-linear curvature: 'linear'
      - else (non-increasing): 'linear'
    """
    x, y = _nan_clean(x_all, y_all)
    if x.size < 3:
        return "linear"

    rho  = _spearman(x, y)
    a1   = _slope(x, y)
    a2   = _curvature(x, y)
    pidx = _plateau_index(x, y, cut_day)
    dec  = _early_decay_after_cut(x_all, y_all, cut_day)

    # thresholds (tweakable)
    FLAT_SLOPE = 0.005
    HI_PLATEAU = 0.80
    STRONG_MONO = 0.6

    if dec:
        return "linexpdecay"

    if abs(a1) < FLAT_SLOPE and pidx >= HI_PLATEAU:
        return "linflat"

    if a1 > 0 and rho >= STRONG_MONO:
        if a2 < -1e-4:
            return "gompertz"
        elif a2 > 1e-4:
            return "exp"
        else:
            return "linear"

    return "linear"

# ------------------------------- discover files -------------------------------
if not FILE_PATHS:
    FILE_PATHS = sorted(
        glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True) +
        glob.glob(os.path.join(DATA_DIR, "**", "*.xlsx"), recursive=True)
    )

# ------------------------------- PRE-SCAN -------------------------------
task_list = []
skip_reasons = {"gap>2":0, "short_total":0, "insufficient_train":0, "no_test":0}
with tqdm(total=len(FILE_PATHS), desc="Pre-scan files", unit="file") as pbar:
    for fp in FILE_PATHS:
        try:
            df = read_any(fp)
            day, series_cols, _ = pick_day_and_series(df, fp)
            for col in series_cols:
                y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
                d = day[:len(y)]
                if np.nanmax(d) <= TRAIN_END_DAY:
                    skip_reasons["short_total"] += 1; continue
                if (d <= TRAIN_END_DAY).sum() < 3:
                    skip_reasons["insufficient_train"] += 1; continue
                if (d > TRAIN_END_DAY).sum() < 1:
                    skip_reasons["no_test"] += 1; continue
                if max_day_gap(d) > 2.0:
                    skip_reasons["gap>2"] += 1; continue
                task_list.append((fp, col))
        except Exception:
            pass
        pbar.update(1)
print(f"Will process {len(task_list)} series. Skips → {skip_reasons}\n")

# ------------------------------- MAIN LOOP (select by SHAPE CLASSIFIER) -------------------------------
all_rows=[]; per_file={}
micro = {"SSE":0.0, "SST":0.0, "ABS":0.0, "N_rmse":0, "N_mae":0}

with tqdm(total=len(task_list), desc="Processing series", unit="series") as bar:
    for fp, col in task_list:
        df = read_any(fp)
        day, _, _ = pick_day_and_series(df, fp)
        y_all = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        d_all = day[:len(y_all)]

        if max_day_gap(d_all) > 2.0:
            bar.set_postfix_str(f"{os.path.basename(fp)} | {col} → skip (gap>2)")
            bar.update(1); continue

        train = d_all <= TRAIN_END_DAY
        test  = d_all >  TRAIN_END_DAY
        xs = np.unique(d_all[~np.isnan(d_all)])

        # --- classify model by early-shape ---
        chosen = classify_model_by_shape(d_all, y_all, cut_day=TRAIN_END_DAY)

        # --- build predictor for chosen family ---
        predictors = []
        try:
            if chosen == "linflat":
                predictors = [make_lin_then_flat_predictor(d_all[train], y_all[train], cut_day=TRAIN_END_DAY)]
            elif chosen == "linexpdecay":
                predictors = make_linexp_decay_predictor(
                    d_all[train], y_all[train], cut_day=TRAIN_END_DAY,
                    k_grid=(0.05, 0.1, 0.2, 0.3), floor_grid=(0.0,)
                )
            elif chosen in MODEL:
                _, pred = fit_model(chosen, d_all[train], y_all[train])
                predictors = [pred]
            else:
                _, pred = fit_model("linear", d_all[train], y_all[train])
                predictors = [pred]
        except Exception:
            try:
                _, pred = fit_model("linear", d_all[train], y_all[train])
                predictors = [pred]
            except Exception:
                bar.update(1); continue

        # choose the best predictor inside the chosen family by TRAIN RMSE (intra-family tuning only)
        best_pred = None
        best_train_rmse = np.inf
        for pred in predictors:
            yhat = pred(xs)
            mp = {float(a): float(b) for a, b in zip(xs, yhat)}
            yhat_grid = np.array([mp.get(float(t), np.nan) for t in d_all])
            m_tr = metrics(y_all[train], yhat_grid[train])
            if np.isfinite(m_tr["RMSE"]) and m_tr["RMSE"] < best_train_rmse:
                best_train_rmse = m_tr["RMSE"]
                best_pred = pred

        if best_pred is None:
            bar.update(1); continue

        # final metrics using best predictor of the chosen family
        yhat = best_pred(xs)
        mp = {float(a): float(b) for a, b in zip(xs, yhat)}
        yhat_grid = np.array([mp.get(float(t), np.nan) for t in d_all])

        m_train = metrics(y_all[train], yhat_grid[train])
        m_test  = metrics(y_all[test],  yhat_grid[test])

        base = os.path.splitext(os.path.basename(fp))[0]
        row = {
            "file": base, "series": col, "best_model": chosen, "train_end_day": TRAIN_END_DAY,
            "select_by": "shape_classifier",
            # --- train metrics (for reporting) ---
            "train_RMSE": m_train["RMSE"],
            "train_MAE":  m_train["MAE"],
            "train_R2":   m_train["R2"],
            "train_sMAPE_%": m_train["sMAPE"],
            "n_train":    m_train["N"],
            # --- test metrics (generalization) ---
            "test_RMSE":  m_test["RMSE"],
            "test_MAE":   m_test["MAE"],
            "test_R2":    m_test["R2"],
            "test_sMAPE_%": m_test["sMAPE"],
            "n_test":     m_test["N"],
        }
        all_rows.append(row)
        per_file.setdefault(base, []).append(row)

        # pooled (micro) stats — TEST side
        if np.isfinite(m_test["SSE"]): micro["SSE"] += m_test["SSE"]
        if np.isfinite(m_test["SST"]): micro["SST"] += m_test["SST"]
        if np.isfinite(m_test["N"]) and m_test["N"] > 0: micro["N_rmse"] += int(m_test["N"])
        if np.isfinite(m_test["MAE"]) and np.isfinite(m_test["N"]) and m_test["N"] > 0:
            micro["ABS"]  += m_test["MAE"] * m_test["N"]
            micro["N_mae"] += int(m_test["N"])

        if DO_PLOTS:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d_all[train], y=y_all[train], mode="markers+lines", name="Train ≤7d"))
            fig.add_trace(go.Scatter(x=d_all[test],  y=y_all[test],  mode="markers+lines", name="Test >7d"))
            fig.add_trace(go.Scatter(x=xs, y=yhat, mode="lines",
                                     name=f"Chosen: {chosen} (by classifier)"))
            fig.add_vline(x=TRAIN_END_DAY, line_dash="dot",
                          annotation_text="train≤7d", annotation_position="top right")
            fig.update_layout(
                title=(f"{base} — {col} | chosen={chosen} "
                       f"(trainRMSE={m_train['RMSE']:.4f}, testRMSE={m_test['RMSE']:.4f})"),
                xaxis_title="Day", yaxis_title="Biomass (g/L)", height=460
            )
            fig.show()

        bar.set_postfix_str(
            f"{base} | {col} → {chosen} (by classifier) | "
            f"trainRMSE {m_train['RMSE']:.3f} | testRMSE {m_test['RMSE']:.3f}"
        )
        bar.update(1)

# ------------------------------- SAVE & SUMMARY -------------------------------
if not all_rows:
    print("No eligible series found (>7 days, ≥3 train points, ≥1 test, and gap ≤ 2).")
else:
    by_series = pd.DataFrame(all_rows).sort_values(["file","series"])
    path_series = os.path.join(OUTPUT_ROOT, "metrics_by_series.csv")
    by_series.to_csv(path_series, index=False)
    try:
        display(by_series.head(20))
    except Exception:
        print(by_series.head(20).to_string(index=False))
    print("Saved:", path_series)

    # per-file macro (mean of series) — report both TRAIN and TEST aggregates
    avg_rows=[]
    for f,rows in per_file.items():
        fdf = pd.DataFrame(rows)
        avg_rows.append({
            "file": f,
            "macro_avg_train_RMSE": float(fdf["train_RMSE"].mean(skipna=True)),
            "macro_avg_train_MAE":  float(fdf["train_MAE"].mean(skipna=True)),
            "macro_avg_train_R2":   float(fdf["train_R2"].mean(skipna=True)),
            "macro_avg_train_sMAPE_%": float(fdf["train_sMAPE_%"].mean(skipna=True)),
            "macro_avg_test_RMSE":  float(fdf["test_RMSE"].mean(skipna=True)),
            "macro_avg_test_MAE":   float(fdf["test_MAE"].mean(skipna=True)),
            "macro_avg_test_R2":    float(fdf["test_R2"].mean(skipna=True)),
            "macro_avg_test_sMAPE_%": float(fdf["test_sMAPE_%"].mean(skipna=True)),
            "n_series": len(fdf)
        })
    by_file = pd.DataFrame(avg_rows).sort_values("file")
    path_file = os.path.join(OUTPUT_ROOT, "metrics_avg_by_file.csv")
    by_file.to_csv(path_file, index=False)
    try:
        display(by_file)
    except Exception:
        print(by_file.to_string(index=False))
    print("Saved:", path_file)

    # overall macro & micro (TEST as primary generalization)
    macro_test = {
        "macro_avg_RMSE": float(by_series["test_RMSE"].mean(skipna=True)),
        "macro_avg_MAE":  float(by_series["test_MAE"].mean(skipna=True)),
        "macro_avg_R2":   float(by_series["test_R2"].mean(skipna=True)),
        "macro_avg_sMAPE_%": float(by_series["test_sMAPE_%"].mean(skipna=True)),
    }
    macro_train = {
        "macro_avg_train_RMSE": float(by_series["train_RMSE"].mean(skipna=True)),
        "macro_avg_train_MAE":  float(by_series["train_MAE"].mean(skipna=True)),
        "macro_avg_train_R2":   float(by_series["train_R2"].mean(skipna=True)),
        "macro_avg_train_sMAPE_%": float(by_series["train_sMAPE_%"].mean(skipna=True)),
    }
    micro_avg_RMSE = float(np.sqrt(micro["SSE"]/micro["N_rmse"])) if micro["N_rmse"] > 0 else np.nan
    micro_avg_MAE  = float(micro["ABS"]/micro["N_mae"])           if micro["N_mae"]  > 0 else np.nan
    micro_avg_R2   = float(1 - micro["SSE"]/micro["SST"])         if micro["SST"]    > 1e-12 else np.nan

    print("\nOVERALL (macro) averages — TEST:")
    for k,v in macro_test.items(): print(f"  {k}: {v:.6f}")
    print("\nOVERALL (macro) averages — TRAIN:")
    for k,v in macro_train.items(): print(f"  {k}: {v:.6f}")

    print("\nOVERALL (micro, pooled) averages — TEST:")
    print(f"  micro_avg_RMSE: {micro_avg_RMSE:.6f}")
    print(f"  micro_avg_MAE : {micro_avg_MAE:.6f}")
    print(f"  micro_avg_R2  : {micro_avg_R2:.6f}")

    # robust extras (TEST)
    r2_vals = by_series["test_R2"].to_numpy()
    wts     = by_series["n_test"].clip(lower=1).to_numpy()
    mask    = np.isfinite(r2_vals) & np.isfinite(wts) & (wts > 0)
    macro_med_R2 = float(np.nanmedian(r2_vals))
    macro_wt_R2  = float(np.average(r2_vals[mask], weights=wts[mask])) if mask.any() else np.nan
    print(f"\nMacro R² (median, TEST): {macro_med_R2:.6f}")
    print(f"Macro R² (weighted by test N): {macro_wt_R2:.6f}")

    # NaN diagnostics
    nan_counts = by_series[["train_RMSE","train_MAE","train_R2","train_sMAPE_%","test_RMSE","test_MAE","test_R2","test_sMAPE_%"]].isna().sum()
    print("\nNaN metric counts:\n" + nan_counts.to_string())

    print("\nSkipped series counts:", skip_reasons)
