# -*- coding: utf-8 -*-
"""
pv_local.py

相似日 + 残差树 + 动态融合（以及可选的实时修正）。
这是对原 `run_pv_local_model_nocli.py` 的模块化重构版本，保留核心 API：
- build_day_feature_matrix(...)
- compute_day_similarity_weights(...)
- fit_local_residual_model(...)
- predict_local_residual(...)
- compute_alpha_series(...)
- apply_realtime_correction(...)
"""
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple
import warnings
import inspect

import numpy as np
import pandas as pd

# ======== Utils for datetime/index ========
def _date_naive_index(idx: pd.Index) -> pd.Index:
    """Convert Series/Index of datetimes to tz-naive python date index (robust)."""
    di = pd.to_datetime(idx, errors="coerce")
    if isinstance(di, pd.DatetimeIndex):
        try:
            if getattr(di, "tz", None) is not None:
                try:
                    di = di.tz_convert(None)
                except Exception:
                    di = di.tz_localize(None)
        except Exception:
            pass
        return pd.Index(di.date)
    s = pd.Series(di)
    try:
        tzinfo = getattr(s.dt, "tz", None)
        if tzinfo is not None:
            try:
                s = s.dt.tz_convert(None)
            except Exception:
                s = s.dt.tz_localize(None)
    except Exception:
        pass
    return pd.Index(s.dt.date)

# ============ Day similarity ============

try:
    from sklearn.covariance import LedoitWolf
    _HAVE_SK = True
except Exception:
    _HAVE_SK = False

def _day_profile_from_series(ts: pd.Series, slots: int = 24, daylight_frac_threshold: float = 0.05) -> np.ndarray:
    ts = ts.sort_index()
    if len(ts) == 0:
        return np.zeros(slots, dtype=float)
    day_max = float(pd.to_numeric(ts, errors="coerce").max())
    if not np.isfinite(day_max) or day_max <= 0:
        return np.zeros(slots, dtype=float)

    thr = day_max * daylight_frac_threshold
    vals = pd.to_numeric(ts, errors="coerce").values
    mask = (vals > thr) & np.isfinite(vals)
    if not np.any(mask):
        vals = np.clip(vals / (day_max + 1e-9), 0.0, 1.0)
        x = np.linspace(0.0, 1.0, len(vals))
        xi = np.linspace(0.33, 0.67, slots)
        return np.interp(xi, x, vals)

    idx = np.where(mask)[0]
    start, end = int(idx[0]), int(idx[-1])
    vals = vals[start:end+1]
    vals = np.clip(vals / (day_max + 1e-9), 0.0, 1.0)

    x = np.linspace(0.0, 1.0, len(vals))
    xi = np.linspace(0.0, 1.0, slots)
    prof = np.interp(xi, x, vals)
    return prof

def build_day_feature_matrix(
    df: pd.DataFrame,
    time_col: str = "ts",
    gbase_col: str = "G_base",
    temp_col: Optional[str] = None,
    slots: int = 24,
    daylight_frac_threshold: float = 0.05,
    include_calendar: bool = True,
    tz: Optional[str] = None,
) -> pd.DataFrame:
    df = df.copy()
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        if tz:
            df[time_col] = df[time_col].dt.tz_convert(tz) if df[time_col].dt.tz is not None else df[time_col].dt.tz_localize(tz)
        df = df.set_index(time_col)
    else:
        if tz and df.index.tz is None:
            df.index = df.index.tz_localize(tz)
    df = df.sort_index()

    if gbase_col not in df.columns:
        raise ValueError(f"Missing required column `{gbase_col}` in df.")

    days = pd.Index(pd.to_datetime(df.index).normalize().unique(), name="date")
    rows = []

    for d in days:
        df_day = df.loc[d : d + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)]
        prof = _day_profile_from_series(df_day[gbase_col], slots=slots, daylight_frac_threshold=daylight_frac_threshold)
        feats: Dict[str, float] = {f"prof_{i}": float(prof[i]) for i in range(slots)}

        if temp_col and temp_col in df_day.columns:
            vals = pd.to_numeric(df_day[temp_col], errors="coerce").values
            feats["temp_mean"] = float(np.nanmean(vals))
            feats["temp_max"] = float(np.nanmax(vals))

        if include_calendar:
            d_naive = (d.tz_localize(None) if hasattr(d, "tzinfo") and d.tzinfo else d)
            doy = int(d_naive.timetuple().tm_yday)
            feats["doy_sin"] = np.sin(2*np.pi * doy / 365.0)
            feats["doy_cos"] = np.cos(2*np.pi * doy / 365.0)
            weekday = d_naive.weekday()
            feats["is_weekend"] = 1.0 if weekday >= 5 else 0.0

        rows.append(pd.Series(feats, name=pd.Timestamp(d).date()))

    feat_df = pd.DataFrame(rows)
    feat_df.index.name = "date"
    return feat_df

def _standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0) + 1e-9
    Z = (X - mu) / sigma
    return Z, mu, sigma

def _inv_cov(Z: np.ndarray, method: str = "auto") -> np.ndarray:
    n, p = Z.shape
    if method == "diag":
        return np.eye(p)
    if method == "auto" and _HAVE_SK and n > p + 2:
        try:
            lw = LedoitWolf().fit(Z)
            cov = lw.covariance_ + np.eye(p) * 1e-6
            return np.linalg.pinv(cov)
        except Exception:
            pass
    return np.eye(p)

def compute_day_similarity_weights(
    features_df: pd.DataFrame,
    current_day: pd.Timestamp,
    metric: str = "mahalanobis",
    bandwidth: str = "auto",
    top_k: Optional[int] = None,
    include_self: bool = False,
) -> pd.Series:
    if features_df.empty:
        raise ValueError("features_df is empty.")
    idx = pd.to_datetime(features_df.index).normalize()
    features_df = features_df.copy()
    features_df.index = idx

    day = pd.to_datetime(pd.Timestamp(current_day)).normalize()
    if day not in features_df.index:
        raise KeyError(f"current_day {current_day} not found in features_df index.")

    X = features_df.values.astype(float)
    Z, mu, sig = _standardize(X)
    i0 = int(np.where(features_df.index == day)[0][0])
    z0 = Z[i0:i0+1, :]

    if metric.lower().startswith("maha"):
        invC = _inv_cov(Z, method="auto")
        diffs = Z - z0
        dist2 = np.einsum("ij,jk,ik->i", diffs, invC, diffs)
    else:
        diffs = Z - z0
        dist2 = np.sum(diffs**2, axis=1)

    if isinstance(bandwidth, (int, float)) and bandwidth > 0:
        sigma2 = float(bandwidth) ** 2
    else:
        pos = dist2[dist2 > 0]
        sigma2 = float(np.median(pos)) if pos.size > 0 else float(np.mean(dist2) + 1e-6)
        sigma2 = sigma2 if np.isfinite(sigma2) and sigma2 > 1e-12 else 1.0

    w = np.exp(-0.5 * dist2 / (sigma2 + 1e-12))
    w = np.clip(w, 0.0, np.inf)

    if not include_self:
        w[i0] = 0.0

    if top_k is not None and top_k > 0 and top_k < w.size:
        keep_idx = np.argpartition(w, -top_k)[-top_k:]
        mask = np.zeros_like(w, dtype=bool)
        mask[keep_idx] = True
        w[~mask] = 0.0

    s = w.sum()
    if s > 0:
        w = w / s

    return pd.Series(w, index=features_df.index, name="weight")

# ============ Safe residual model ============

try:
    from lightgbm import LGBMRegressor  # type: ignore
    _HAVE_LGBM = True
except Exception:
    _HAVE_LGBM = False

try:
    import xgboost as xgb  # type: ignore
    _HAVE_XGB = True
except Exception:
    _HAVE_XGB = False

from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _safe_dict(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return dict(d) if isinstance(d, dict) else {}


def _normalize_tree_cfg(
    tree: Optional[Dict[str, Any]],
    *,
    model_backend: str = "auto",
    default_params: Optional[Dict[str, Any]] = None,
    default_fit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize external config into a single tree config.

    Expected format:
        tree = {
          "backend": "auto"|"lgbm"|"xgb"|"sklearn",
          "params": { ... model init params ... },
          "fit": { ... fit-time controls ... }
        }
    """
    out: Dict[str, Any] = {
        "backend": str(model_backend or "auto"),
        "params": _safe_dict(default_params),
        "fit": _safe_dict(default_fit),
    }
    if isinstance(tree, dict):
        out["backend"] = str(tree.get("backend", out["backend"]))
        out["params"].update(_safe_dict(tree.get("params")))
        out["fit"].update(_safe_dict(tree.get("fit")))
    # normalize aliases
    b = out["backend"].lower().strip()
    if b in {"lightgbm", "lgb"}:
        b = "lgbm"
    if b in {"xgboost", "xgbregressor"}:
        b = "xgb"
    out["backend"] = b
    return out


def _make_tree_regressor(
    *,
    backend: str,
    quantile: Optional[float],
    random_state: int,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, str]:
    """Create a regressor + return (model, backend_used)."""
    p = _safe_dict(params)
    # ensure deterministic if supported
    p.setdefault("random_state", random_state)

    b = (backend or "auto").lower().strip()
    if b == "auto":
        if _HAVE_LGBM:
            b = "lgbm"
        elif _HAVE_XGB:
            b = "xgb"
        else:
            b = "sklearn"

    if b == "lgbm":
        if not _HAVE_LGBM:
            raise RuntimeError("LightGBM is not available but backend='lgbm' was requested.")
        # Provide stable defaults; user can override through params
        if quantile is not None:
            p.setdefault("objective", "quantile")
            p.setdefault("alpha", float(quantile))
            p.setdefault("n_estimators", 1200)
            p.setdefault("learning_rate", 0.05)
            p.setdefault("num_leaves", 64)
            p.setdefault("subsample", 0.8)
            p.setdefault("colsample_bytree", 0.8)
        else:
            p.setdefault("objective", "regression")
            p.setdefault("n_estimators", 1200)
            p.setdefault("learning_rate", 0.05)
            p.setdefault("num_leaves", 64)
            p.setdefault("subsample", 0.8)
            p.setdefault("colsample_bytree", 0.8)
        return LGBMRegressor(**p), "lgbm"

    if b == "xgb":
        if not _HAVE_XGB:
            raise RuntimeError("XGBoost is not available but backend='xgb' was requested.")
        # XGBoost v3+ moves many training controls into constructor params.
        if quantile is not None:
            p.setdefault("objective", "reg:quantileerror")
            # For single-quantile regression; XGBoost expects quantile_alpha.
            p.setdefault("quantile_alpha", float(quantile))
        else:
            p.setdefault("objective", "reg:squarederror")
        p.setdefault("tree_method", "hist")
        p.setdefault("n_estimators", 1200)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("max_depth", 8)
        p.setdefault("subsample", 0.8)
        p.setdefault("colsample_bytree", 0.8)
        return xgb.XGBRegressor(**p), "xgb"

    # sklearn fallback
    if quantile is not None:
        p.setdefault("loss", "quantile")
        p.setdefault("alpha", float(quantile))
        p.setdefault("n_estimators", 800)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("max_depth", 3)
        return GradientBoostingRegressor(**p), "sklearn"
    # regression
    p.setdefault("loss", "squared_error")
    p.setdefault("max_depth", 8)
    p.setdefault("max_iter", 600)
    p.setdefault("learning_rate", 0.06)
    return HistGradientBoostingRegressor(**p), "sklearn"


def _split_days_train_val(
    X: pd.DataFrame,
    *,
    val_ratio: float,
    min_train_days: int,
    min_val_days: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, List[Any], List[Any]]:
    """Split sample indices by day (assume days independent)."""
    days = _date_naive_index(X.index)
    uniq = pd.Index(days).unique().tolist()
    rs = np.random.RandomState(int(random_state))
    rs.shuffle(uniq)
    n_days = len(uniq)

    n_val = int(np.floor(n_days * float(val_ratio)))
    n_val = max(n_val, int(min_val_days))
    n_train = n_days - n_val
    if n_train < int(min_train_days):
        # not enough days, give empty val
        return np.arange(len(X)), np.array([], dtype=int), uniq, []

    val_days = set(uniq[:n_val])
    train_mask = np.array([d not in val_days for d in days], dtype=bool)
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(~train_mask)[0]

    # If some days ended up empty due to missing samples, fall back
    if len(np.unique(days[train_mask])) < int(min_train_days) or len(np.unique(days[~train_mask])) < int(min_val_days):
        return np.arange(len(X)), np.array([], dtype=int), uniq, []

    train_days = [d for d in uniq if d not in val_days]
    val_days_list = [d for d in uniq if d in val_days]
    return train_idx, val_idx, train_days, val_days_list


def _fit_tree_with_optional_val(
    model: Any,
    backend_used: str,
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: Optional[np.ndarray],
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    w_val: Optional[np.ndarray] = None,
    early_stopping_rounds: int = 20,
    eval_metric: str = "rmse",
    verbose_eval: bool = False,
) -> Dict[str, Any]:
    """Fit and return meta including eval curves when available."""
    meta: Dict[str, Any] = {"backend": backend_used}

    # No validation set: plain fit
    if X_val is None or y_val is None or len(y_val) == 0:
        fit_kwargs: Dict[str, Any] = {}
        if w_train is not None:
            fit_kwargs["sample_weight"] = w_train
        model.fit(X_train, y_train, **fit_kwargs)
        meta["evals_result"] = {}
        meta["best_iteration"] = None
        meta["best_score"] = None
        return meta

    if backend_used == "xgb":
        # XGBoost v3+: early_stopping_rounds & eval_metric live in constructor/params.
        try:
            if "eval_metric" in model.get_params():
                model.set_params(eval_metric=str(eval_metric))
        except Exception:
            pass
        try:
            if "early_stopping_rounds" in model.get_params():
                model.set_params(early_stopping_rounds=int(early_stopping_rounds))
        except Exception:
            pass

        fit_kwargs = {
            "eval_set": [(X_train, y_train), (X_val, y_val)],
            "verbose": bool(verbose_eval),
        }
        if w_train is not None:
            fit_kwargs["sample_weight"] = w_train

        # Some versions support sample_weight_eval_set, some don't
        if w_train is not None and w_val is not None:
            try:
                if "sample_weight_eval_set" in inspect.signature(model.fit).parameters:
                    fit_kwargs["sample_weight_eval_set"] = [w_train, w_val]
            except Exception:
                pass

        try:
            model.fit(X_train, y_train, **fit_kwargs)
        except TypeError as e:
            # last resort: strip any unsupported kwargs
            for k in ["sample_weight_eval_set"]:
                fit_kwargs.pop(k, None)
            model.fit(X_train, y_train, **fit_kwargs)

        # eval curves
        try:
            meta["evals_result"] = model.evals_result() or {}
        except Exception:
            meta["evals_result"] = getattr(model, "evals_result_", {}) or {}

        best_it = getattr(model, "best_iteration", None)
        best_score = getattr(model, "best_score", None)
        # If early stopping did not trigger, best_iteration can be None
        try:
            n_rounds = model.get_booster().num_boosted_rounds()
        except Exception:
            n_rounds = int(model.get_params().get("n_estimators", 0) or 0)
        if best_it is None and n_rounds > 0:
            best_it = n_rounds - 1
        meta["best_iteration"] = best_it
        meta["best_score"] = best_score
        return meta

    if backend_used == "lgbm":
        # LightGBM: prefer callbacks-based early stopping for broad version compatibility
        fit_kwargs = {
            "eval_set": [(X_train, y_train), (X_val, y_val)],
            "eval_metric": str(eval_metric),
        }
        if w_train is not None:
            fit_kwargs["sample_weight"] = w_train
        if w_val is not None:
            # May be called eval_sample_weight depending on version
            if "eval_sample_weight" in inspect.signature(model.fit).parameters:
                fit_kwargs["eval_sample_weight"] = [w_train, w_val]

        callbacks = []
        try:
            import lightgbm as lgb  # type: ignore
            callbacks = [lgb.early_stopping(int(early_stopping_rounds), verbose=bool(verbose_eval))]
            if "callbacks" in inspect.signature(model.fit).parameters:
                fit_kwargs["callbacks"] = callbacks
        except Exception:
            pass

        # Fallback if callbacks not supported
        try:
            model.fit(X_train, y_train, **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("callbacks", None)
            if "early_stopping_rounds" in inspect.signature(model.fit).parameters:
                fit_kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
            model.fit(X_train, y_train, **fit_kwargs)

        meta["evals_result"] = getattr(model, "evals_result_", {}) or {}
        meta["best_iteration"] = getattr(model, "best_iteration_", None)
        try:
            meta["best_score"] = getattr(model, "best_score_", None)
        except Exception:
            meta["best_score"] = None
        return meta

    # sklearn: no native eval curves
    fit_kwargs = {}
    if w_train is not None:
        fit_kwargs["sample_weight"] = w_train
    model.fit(X_train, y_train, **fit_kwargs)
    meta["evals_result"] = {}
    meta["best_iteration"] = None
    meta["best_score"] = None
    return meta

def _to_datetime_index(df: pd.DataFrame, time_col: str = "ts", tz: Optional[str] = None) -> pd.DataFrame:
    out = df.copy()
    if time_col in out.columns:
        out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
        if tz:
            out[time_col] = (out[time_col].dt.tz_convert(tz) if out[time_col].dt.tz is not None
                             else out[time_col].dt.tz_localize(tz))
        out = out.set_index(time_col)
    out = out.sort_index()
    return out

def _date_index(idx: pd.Index) -> pd.Index:
    return pd.to_datetime(idx).normalize()

def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    s = out.index
    hour = s.hour + s.minute / 60.0
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return out

def _rolling_std_by_day(series: pd.Series, window: int = 4) -> pd.Series:
    df = series.to_frame("v")
    df["date"] = _date_naive_index(df.index)
    return df.groupby("date")["v"].rolling(window=window, min_periods=1).std().reset_index(level=0, drop=True)

def _infer_p_inv_max(gbase: pd.Series, q: float = 0.995) -> float:
    vals = pd.to_numeric(gbase, errors="coerce").values
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    return float(np.quantile(vals, q))

def _clip_power(arr: np.ndarray, pmax: float) -> np.ndarray:
    return np.clip(arr, 0.0, pmax)

def map_day_weights_to_samples(
    df: pd.DataFrame,
    day_weights: pd.Series,
    hour_target: Optional[float] = None,
    hour_tau: Optional[float] = None,
) -> np.ndarray:
    """
    Expand per-day weights to per-sample weights, aligning by NAIVE date.
    Adds optional hour-of-day kernel. Falls back to uniform weights if all zeros.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df index must be a DatetimeIndex")

    dw = day_weights.copy()
    dw.index = _date_naive_index(dw.index)
    days = _date_naive_index(df.index)

    w = dw.reindex(days).fillna(0.0).to_numpy()

    if hour_target is not None and hour_tau is not None and hour_tau > 0:
        hour = df.index.hour + df.index.minute / 60.0
        hour_diff = np.minimum(np.abs(hour - hour_target), 24.0 - np.abs(hour - hour_target))
        hour_kernel = np.exp(-0.5 * (hour_diff / hour_tau) ** 2)
        w = w * hour_kernel

    if (not np.isfinite(w).any()) or np.all(w == 0):
        day_mask = days.isin(dw.index).to_numpy()
        w = day_mask.astype(float)
        if w.sum() > 0:
            w = w / w.sum()
        else:
            w = np.ones(len(days), dtype=float) / max(1, len(days))

    return w

def build_residual_features(
    df: pd.DataFrame,
    g_obs_col: str = "G_obs",
    g_base_col: str = "G_base",
    gti_col: Optional[str] = "GTI",
    temp_col: Optional[str] = None,
    load_col: Optional[str] = None,
    bess_col: Optional[str] = None,
    include_operational: bool = False,
    p_inv_max: Optional[float] = None,
    ramp_window: int = 4,
) -> Tuple[pd.DataFrame, pd.Series]:
    for col in [g_obs_col, g_base_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column `{col}` in df.")

    out = _add_time_features(df)

    out[g_obs_col] = pd.to_numeric(out[g_obs_col], errors="coerce")
    out[g_base_col] = pd.to_numeric(out[g_base_col], errors="coerce")

    r = out[g_obs_col] - out[g_base_col]
    out["g_base"] = out[g_base_col]

    if p_inv_max is None or not np.isfinite(p_inv_max) or p_inv_max <= 0:
        p_inv_max = _infer_p_inv_max(out[g_base_col])
    out["g_base_ratio"] = out[g_base_col] / (p_inv_max if p_inv_max > 0 else 1.0)

    out["g_base_diff"] = out[g_base_col].diff()
    out["g_base_rollstd"] = _rolling_std_by_day(out[g_base_col], window=ramp_window)

    if gti_col and gti_col in out.columns:
        out["gti"] = pd.to_numeric(out[gti_col], errors="coerce")
        out["gti_diff"] = out["gti"].diff()
        out["gti_rollstd"] = _rolling_std_by_day(out["gti"], window=ramp_window)

    if temp_col and temp_col in out.columns:
        out["temp"] = pd.to_numeric(out[temp_col], errors="coerce")

    if include_operational and load_col and load_col in out.columns:
        net = pd.to_numeric(out[load_col], errors="coerce")
        if bess_col and bess_col in out.columns:
            net = net - pd.to_numeric(out[bess_col], errors="coerce")
        out["net_headroom"] = net
        out["net_headroom_diff"] = out["net_headroom"].diff()

    feat_cols = ["hour", "hour_sin", "hour_cos",
                 "g_base", "g_base_ratio", "g_base_diff", "g_base_rollstd"]
    if "gti" in out.columns:
        feat_cols += ["gti", "gti_diff", "gti_rollstd"]
    if "temp" in out.columns:
        feat_cols += ["temp"]
    if "net_headroom" in out.columns:
        feat_cols += ["net_headroom", "net_headroom_diff"]

    X = out[feat_cols].apply(pd.to_numeric, errors="coerce")
    r = pd.to_numeric(r, errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    r = r.replace([np.inf, -np.inf], np.nan)

    mask = X.notna().all(axis=1) & r.notna()
    X = X.loc[mask]
    r = r.loc[mask]

    return X, r

@dataclass
class LocalResidualModel:
    model: Any
    feature_names: List[str]
    p_inv_max: float
    meta: Dict[str, Any]

def _make_regressor(quantile: Optional[float] = None, random_state: int = 42) -> Any:
    # Legacy API kept for backward compatibility; prefer passing `tree` to fit_local_residual_model.
    model, _ = _make_tree_regressor(
        backend="auto",
        quantile=quantile,
        random_state=random_state,
        params=None,
    )
    return model

def fit_local_residual_model(
    df_hist: pd.DataFrame,
    day_weights: pd.Series,
    g_obs_col: str = "G_obs",
    g_base_col: str = "G_base",
    gti_col: Optional[str] = "GTI",
    temp_col: Optional[str] = None,
    load_col: Optional[str] = None,
    bess_col: Optional[str] = None,
    include_operational: bool = False,
    p_inv_max: Optional[float] = None,
    quantile: Optional[float] = None,
    hour_target: Optional[float] = None,
    hour_tau: Optional[float] = None,
    time_col: str = "ts",
    tz: Optional[str] = None,
    ramp_window: int = 4,
    random_state: int = 42,

    # ---- Tree model config (new, preferred) ----
    tree: Optional[Dict[str, Any]] = None,
    model_backend: str = "auto",

    # ---- Scheme-2 day split for loss curves / early stopping ----
    use_day_val_split: bool = False,
    val_ratio: float = 0.30,
    min_train_days: int = 3,
    min_val_days: int = 2,
    early_stopping_rounds: int = 20,
    eval_metric: str = "rmse",
    refit_full: bool = True,
    verbose_eval: bool = False,
) -> LocalResidualModel:
    df = _to_datetime_index(df_hist, time_col=time_col, tz=tz)

    X, r = build_residual_features(
        df, g_obs_col=g_obs_col, g_base_col=g_base_col, gti_col=gti_col,
        temp_col=temp_col, load_col=load_col, bess_col=bess_col,
        include_operational=include_operational, p_inv_max=p_inv_max,
        ramp_window=ramp_window
    )

    dw = day_weights.copy()
    dw.index = _date_naive_index(dw.index)
    w_sample = map_day_weights_to_samples(
        X, day_weights=dw, hour_target=hour_target, hour_tau=hour_tau
    )

    mask = w_sample > 0
    Xw = X.loc[mask]
    rw = r.loc[mask]
    ww = w_sample[mask]

    if Xw.empty:
        raise ValueError("No training samples after applying weights (all zero?).")

    # Normalize tree cfg
    tree_cfg = _normalize_tree_cfg(
        tree,
        model_backend=str(model_backend or "auto"),
        default_params=None,
        default_fit={
            "use_day_val_split": bool(use_day_val_split),
            "val_ratio": float(val_ratio),
            "min_train_days": int(min_train_days),
            "min_val_days": int(min_val_days),
            "early_stopping_rounds": int(early_stopping_rounds),
            "eval_metric": str(eval_metric),
            "refit_full": bool(refit_full),
            "verbose_eval": bool(verbose_eval),
        },
    )

    model, backend_used = _make_tree_regressor(
        backend=tree_cfg["backend"],
        quantile=quantile,
        random_state=int(random_state),
        params=tree_cfg.get("params"),
    )

    # Optional per-day split (assume days independent)
    fit_cfg = _safe_dict(tree_cfg.get("fit"))
    if bool(fit_cfg.get("use_day_val_split", False)):
        tr_idx, va_idx, tr_days, va_days = _split_days_train_val(
            Xw,
            val_ratio=float(fit_cfg.get("val_ratio", val_ratio)),
            min_train_days=int(fit_cfg.get("min_train_days", min_train_days)),
            min_val_days=int(fit_cfg.get("min_val_days", min_val_days)),
            random_state=int(random_state),
        )
        X_train, y_train, w_train = Xw.values[tr_idx], rw.values[tr_idx], ww[tr_idx]
        X_val = Xw.values[va_idx] if len(va_idx) else None
        y_val = rw.values[va_idx] if len(va_idx) else None
        w_val = ww[va_idx] if len(va_idx) else None
    else:
        tr_idx, va_idx, tr_days, va_days = np.arange(len(Xw)), np.array([], dtype=int), [], []
        X_train, y_train, w_train = Xw.values, rw.values, ww
        X_val = y_val = w_val = None

    meta_tree = _fit_tree_with_optional_val(
        model,
        backend_used,
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_val=X_val,
        y_val=y_val,
        w_val=w_val,
        early_stopping_rounds=int(fit_cfg.get("early_stopping_rounds", early_stopping_rounds)),
        eval_metric=str(fit_cfg.get("eval_metric", eval_metric)),
        verbose_eval=bool(fit_cfg.get("verbose_eval", verbose_eval)),
    )

    # Optional refit on full data using best_iteration (when available)
    best_it = meta_tree.get("best_iteration", None)
    refit_n = None
    if bool(fit_cfg.get("refit_full", refit_full)) and best_it is not None:
        try:
            refit_n = int(best_it) + 1
        except Exception:
            refit_n = None

    if refit_n is not None and refit_n > 0:
        refit_params = _safe_dict(tree_cfg.get("params"))
        # avoid carrying early stopping into refit
        refit_params.pop("early_stopping_rounds", None)
        refit_params["n_estimators"] = int(refit_n)
        model_refit, _ = _make_tree_regressor(
            backend=backend_used,
            quantile=quantile,
            random_state=int(random_state),
            params=refit_params,
        )
        model_refit.fit(Xw.values, rw.values, sample_weight=ww)
        model = model_refit
        meta_tree["refit_n_estimators"] = int(refit_n)

    meta = dict(
        quantile=quantile,
        hour_target=hour_target, hour_tau=hour_tau,
        feature_names=list(X.columns),
        n_train=int(len(Xw)),
        weight_sum=float(np.sum(ww)),
        tree_cfg=tree_cfg,
        train_days=tr_days,
        val_days=va_days,
        **meta_tree,
    )

    return LocalResidualModel(
        model=model,
        feature_names=list(X.columns),
        p_inv_max=_infer_p_inv_max(df[g_base_col]) if p_inv_max is None else float(p_inv_max),
        meta=meta
    )

def predict_local_residual(
    model_bundle: LocalResidualModel,
    df_future: pd.DataFrame,
    g_base_col: str = "G_base",
    gti_col: Optional[str] = "GTI",
    temp_col: Optional[str] = None,
    load_col: Optional[str] = None,
    bess_col: Optional[str] = None,
    include_operational: bool = False,
    time_col: str = "ts",
    tz: Optional[str] = None,
    ramp_window: int = 4,
) -> pd.DataFrame:
    df = _to_datetime_index(df_future, time_col=time_col, tz=tz)

    if "G_obs" not in df.columns:
        df = df.copy()
        df["G_obs"] = df[g_base_col]

    X, _ = build_residual_features(
        df, g_obs_col="G_obs", g_base_col=g_base_col, gti_col=gti_col,
        temp_col=temp_col, load_col=load_col, bess_col=bess_col,
        include_operational=include_operational, p_inv_max=model_bundle.p_inv_max,
        ramp_window=ramp_window
    )

    cols = model_bundle.feature_names
    for m in cols:
        if m not in X.columns:
            X[m] = 0.0
    X = X[cols]

    r_hat = model_bundle.model.predict(X.values)
    G_base = X["g_base"].values if "g_base" in X.columns else df[g_base_col].reindex(X.index).values
    G_tree = _clip_power(G_base + r_hat, pmax=model_bundle.p_inv_max)

    out = X.copy()
    out["r_hat"] = r_hat
    out["G_base"] = G_base
    out["G_tree"] = G_tree
    return out

def evaluate_residual_model(
    model_bundle: LocalResidualModel,
    df_eval: pd.DataFrame,
    g_obs_col: str = "G_obs",
    g_base_col: str = "G_base",
    gti_col: Optional[str] = "GTI",
    temp_col: Optional[str] = None,
    load_col: Optional[str] = None,
    bess_col: Optional[str] = None,
    include_operational: bool = False,
    time_col: str = "ts",
    tz: Optional[str] = None,
    ramp_window: int = 4,
) -> Dict[str, float]:
    preds = predict_local_residual(
        model_bundle, df_eval, g_base_col=g_base_col, gti_col=gti_col, temp_col=temp_col,
        load_col=load_col, bess_col=bess_col, include_operational=include_operational,
        time_col=time_col, tz=tz, ramp_window=ramp_window
    )

    metrics: Dict[str, float] = {}
    if g_obs_col in df_eval.columns:
        y_true = (df_eval.set_index(time_col)[g_obs_col] if time_col in df_eval.columns else df_eval[g_obs_col]).reindex(preds.index)
        y_true = pd.to_numeric(y_true, errors="coerce")
        y_true = y_true.replace([np.inf, -np.inf], np.nan)

        r_true = (y_true - preds["G_base"]).values
        r_hat = preds["r_hat"].values

        mask = np.isfinite(r_true) & np.isfinite(r_hat)
        if mask.any():
            metrics["residual_MAE"] = float(mean_absolute_error(r_true[mask], r_hat[mask]))
            metrics["residual_RMSE"] = float(np.sqrt(mean_squared_error(r_true[mask], r_hat[mask])))

        G_tree = preds["G_tree"].values
        mask2 = np.isfinite(y_true.values) & np.isfinite(G_tree)
        if mask2.any():
            metrics["G_tree_MAE"] = float(mean_absolute_error(y_true.values[mask2], G_tree[mask2]))
            metrics["G_tree_RMSE"] = float(np.sqrt(mean_squared_error(y_true.values[mask2], G_tree[mask2])))

    return metrics

# ============ Dynamic fusion + Real-time correction ============

def compute_alpha_series(preds: pd.DataFrame, weights: pd.Series,
                         alpha_min: float, alpha_max: float,
                         coef_H: float, coef_vol: float, coef_gbr: float,
                         gti_col_in_preds: str = "gti_rollstd") -> pd.Series:
    """Compute time-varying alpha_t based on (H, volatility, daylight)."""
    w = pd.Series(weights.dropna().values, index=weights.dropna().index)
    if len(w) == 0:
        H = 0.0
    else:
        H = float(np.sum(np.square(w.values)))
    H_term = np.clip(H, 0.0, 1.0)

    if gti_col_in_preds in preds.columns:
        vol_raw = preds[gti_col_in_preds].astype(float)
    elif "g_base_rollstd" in preds.columns:
        vol_raw = preds["g_base_rollstd"].astype(float)
    else:
        vol_raw = pd.Series(0.0, index=preds.index)

    vmax = np.nanpercentile(vol_raw.values, 95) if len(vol_raw) > 0 else 1.0
    vmax = vmax if np.isfinite(vmax) and vmax > 1e-6 else 1.0
    vol = np.clip(vol_raw / vmax, 0.0, 1.0)

    if "g_base_ratio" in preds.columns:
        gbr = np.clip(preds["g_base_ratio"].astype(float), 0.0, 1.0)
    elif "G_base" in preds.columns and "g_base" in preds.columns:
        denom = max(1.0, float(np.nanmax(preds["G_base"])))
        gbr = np.clip(preds["G_base"] / denom, 0.0, 1.0)
    else:
        gbr = pd.Series(0.0, index=preds.index)

    a = coef_H * H_term + coef_vol * vol + coef_gbr * gbr
    a = a.clip(alpha_min, alpha_max)
    return a

def apply_realtime_correction(fused: pd.Series, df_target: pd.DataFrame,
                              mode: str,
                              load_col: Optional[str], bess_col: Optional[str],
                              bess_sign: int,
                              export_limit_kw: Optional[float],
                              headroom_smooth_win: int,
                              k_load_inc: float) -> pd.Series:
    """Apply optional real-time correction.
       - headroom_limit: enforce fused <= smoothed headroom (load - bess [+ limit])
       - incremental   : fused(t+1) += k * Δload(t)
    """
    out = fused.copy()

    if mode == "none":
        return out

    if mode == "headroom_limit":
        if load_col is None or bess_col is None or (load_col not in df_target.columns) or (bess_col not in df_target.columns):
            return out
        load = pd.to_numeric(df_target.set_index(df_target.columns[0])[load_col], errors="coerce") \
               if not isinstance(df_target.index, pd.DatetimeIndex) else pd.to_numeric(df_target[load_col], errors="coerce")
        bess = pd.to_numeric(df_target.set_index(df_target.columns[0])[bess_col], errors="coerce") \
               if not isinstance(df_target.index, pd.DatetimeIndex) else pd.to_numeric(df_target[bess_col], errors="coerce")
        bess = bess_sign * bess  # unify: discharge positive, charge negative

        headroom = load - bess
        if export_limit_kw is not None:
            headroom = headroom + float(export_limit_kw)
        headroom_sm = headroom.rolling(window=max(1, headroom_smooth_win), min_periods=1).mean()
        out = np.minimum(out, np.maximum(headroom_sm, 0.0))
        return pd.Series(out, index=fused.index)

    if mode == "incremental":
        if load_col is None or (load_col not in df_target.columns):
            return out
        load = pd.to_numeric(df_target.set_index(df_target.columns[0])[load_col], errors="coerce") \
               if not isinstance(df_target.index, pd.DatetimeIndex) else pd.to_numeric(df_target[load_col], errors="coerce")
        dload = load.diff().fillna(0.0)
        inc = k_load_inc * dload.shift(0)
        out = (out + inc).clip(lower=0.0)
        return pd.Series(out, index=fused.index)

    return out
