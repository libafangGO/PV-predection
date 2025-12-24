# -*- coding: utf-8 -*-
"""
pv_envelope.py

上包络（Quantile Regression）与“逐日留一”交叉验证（CV）生成潜力功率曲线。
该模块是对原 `pv_upper_envelope_module.py` 的重构与精简，接口保持兼容：
    model, df_cv = run(hist_csv, out_dir='./pv_outputs', tau=0.985, save_csv=True, col_map=..., tz=None)

主要输出：
- pv_quantile_fit.png：上包络拟合图
- cv_potential_curves_full_with_features.csv：含每日全时段的潜力功率及气象/特征
"""
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.quantile_regression import QuantReg

# ---------------- default column mapping ----------------
DEFAULT_COL = {
    'time': 'time',
    'pv': 'pvpower',
    'poa': 'global_tilted_irradiance',
    'temp': 'temperature_2m',
    'wind': 'wind_speed_10m',
}

# ---------------- helper funcs ----------------
def _read_csv_time(path: str, time_col: str, tz: Optional[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[time_col] = pd.to_datetime(df[time_col])
    if tz:
        if df[time_col].dt.tz is None:
            df[time_col] = df[time_col].dt.tz_localize(tz)
        else:
            df[time_col] = df[time_col].dt.tz_convert(tz)
    return df.sort_values(time_col).set_index(time_col)

def _unify_units_inplace(df: pd.DataFrame, pv_col: str, wind_col: str,
                         force_pv_w_to_kw: bool, force_wind_kmh_to_ms: bool) -> None:
    if pv_col in df.columns:
        df[pv_col] = pd.to_numeric(df[pv_col], errors='coerce')
        if force_pv_w_to_kw or (df[pv_col].dropna().median() or 0) > 50:
            df[pv_col] = df[pv_col] / 1000.0
    if wind_col in df.columns:
        df[wind_col] = pd.to_numeric(df[wind_col], errors='coerce')
        if force_wind_kmh_to_ms or (df[wind_col].dropna().median() or 0) > 20:
            df[wind_col] = df[wind_col] / 3.6

def _to_Wm2(s: pd.Series, auto_detect: bool) -> pd.Series:
    s = pd.to_numeric(s, errors='coerce')
    med = float(np.nanmedian(s)) if len(s.dropna())>0 else np.nan
    return s * 1000.0 if (auto_detect and np.isfinite(med) and med <= 5.0) else s

def _to_kWm2(s: pd.Series, auto_detect: bool) -> pd.Series:
    s = pd.to_numeric(s, errors='coerce')
    med = float(np.nanmedian(s)) if len(s.dropna())>0 else np.nan
    # return in kW/m2
    if auto_detect and np.isfinite(med) and med > 5.0:
        return s / 1000.0
    # if med <= 5 (likely already kW/m2) still convert to a consistent kW/m2
    if auto_detect and np.isfinite(med) and med <= 5.0:
        return s / 1000.0
    return s

def _faiman_tcell(poa_wm2: pd.Series, tamb_c: pd.Series, wind_ms: pd.Series, u0: float, u1: float) -> pd.Series:
    wind = np.clip(pd.to_numeric(wind_ms, errors='coerce'), 0.1, None)
    poa = pd.to_numeric(poa_wm2, errors='coerce')
    tamb = pd.to_numeric(tamb_c, errors='coerce')
    return tamb + poa / (u0 + u1 * wind)

def _clean_with_poa(df: pd.DataFrame, poa_series: pd.Series, night_poa_cutoff_wm2: float,
                    auto_detect_poa_units: bool, pv_col: str) -> pd.DataFrame:
    df = df.copy()
    poa_wm2 = _to_Wm2(poa_series, auto_detect_poa_units)
    med = float(np.nanmedian(poa_wm2)) if len(poa_wm2.dropna())>0 else np.nan
    night_thr = night_poa_cutoff_wm2 if (not auto_detect_poa_units or (np.isfinite(med) and med > 5.0)) else night_poa_cutoff_wm2/1000.0
    day = df[poa_wm2.fillna(0) > night_thr].copy()
    if pv_col in day.columns:
        day[pv_col] = pd.to_numeric(day[pv_col], errors='coerce')
        day = day[day[pv_col].fillna(0) >= 0]
        if day[pv_col].notna().sum() > 50:
            q_hi = day[pv_col].quantile(0.9995)
            day = day[day[pv_col] <= q_hi * 1.1]
    return day

def _build_train_table(df: pd.DataFrame, poa_series: pd.Series, col_map: Dict[str,str],
                       min_g_train: float, u0: float, u1: float):
    df = df.copy()
    df['POA_Wm2'] = _to_Wm2(poa_series, auto_detect=True)
    df['G_kWm2'] = _to_kWm2(poa_series, auto_detect=True)
    for c in (col_map['temp'], col_map['wind']):
        df[c] = pd.to_numeric(df.get(c, pd.Series(index=df.index)), errors='coerce')
        df[c] = df[c].interpolate('time').fillna(df[c].rolling('60min', min_periods=1).median()).fillna(df[c].median())
    df['T_cell'] = _faiman_tcell(df['POA_Wm2'], df[col_map['temp']], df[col_map['wind']], u0=u0, u1=u1)
    mask = (df['G_kWm2'] > min_g_train) & df[[col_map['pv'], 'G_kWm2', 'T_cell']].notna().all(axis=1)
    train = df.loc[mask].copy()
    X = pd.DataFrame({
        'G': train['G_kWm2'],
        'G2': train['G_kWm2']**2,
        'GT': train['G_kWm2'] * train['T_cell'],
        'C': 1.0,
    }, index=train.index)
    y = pd.to_numeric(train[col_map['pv']], errors='coerce')
    T_med = float(train['T_cell'].median()) if len(train) else np.nan
    return X, y, train, T_med

def _fit_quantile(X: pd.DataFrame, y: pd.Series, tau: float):
    if len(y) > 2000 and tau < 0.99:
        tau = 0.99
    model = QuantReg(y, X).fit(q=tau)
    return model, tau

def _make_feat_for_prediction(df_sub: pd.DataFrame, poa_sub: pd.Series, col_map: Dict[str,str], u0: float, u1: float):
    feat = pd.DataFrame(index=df_sub.index.copy())
    feat['POA_Wm2'] = _to_Wm2(poa_sub, auto_detect=True).clip(lower=0)
    feat['G_kWm2'] = _to_kWm2(poa_sub, auto_detect=True).clip(lower=0)
    t = pd.to_numeric(df_sub.get(col_map['temp'], pd.Series(index=df_sub.index)), errors='coerce')
    w = pd.to_numeric(df_sub.get(col_map['wind'], pd.Series(index=df_sub.index)), errors='coerce')
    t = t.interpolate('time').fillna(t.rolling('60min', min_periods=1).median()).fillna(t.median())
    w = w.interpolate('time').fillna(w.rolling('60min', min_periods=1).median()).fillna(w.median())
    feat['T_cell'] = _faiman_tcell(feat['POA_Wm2'], t, w, u0=u0, u1=u1)
    return feat[['G_kWm2', 'T_cell']]

def _predict_series(model, feat: pd.DataFrame) -> pd.Series:
    Xp = pd.DataFrame({
        'G': feat['G_kWm2'],
        'G2': feat['G_kWm2']**2,
        'GT': feat['G_kWm2'] * feat['T_cell'],
        'C': 1.0,
    }, index=feat.index)
    P = model.predict(Xp)
    return pd.Series(np.maximum(P, 0.0), index=feat.index, name='P_pot_kW')

def _pad_day_full(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    step = None
    try:
        inferred = pd.infer_freq(series.index)
        if inferred is not None:
            step = pd.tseries.frequencies.to_offset(inferred).delta
    except Exception:
        step = None
    if step is None:
        if len(series.index) >= 2:
            deltas = (pd.Series(series.index).diff().dropna()).astype('timedelta64[ns]') / 1e9
            median_s = float(deltas.median())
            step = pd.Timedelta(seconds=median_s)
        else:
            step = pd.Timedelta(minutes=15)
    day0 = series.index[0].normalize()
    full_idx = pd.date_range(start=day0, end=day0 + pd.Timedelta(days=1) - step, freq=step, tz=series.index.tz)
    return series.reindex(full_idx, fill_value=0.0)

# ---------------- main run ----------------
def run(
    hist_csv: str,
    out_dir: str = './pv_outputs',
    tau: float = 0.985,
    save_csv: bool = False,
    col_map: Optional[Dict[str,str]] = None,
    tz: Optional[str] = None,
    u0: float = 25.0,
    u1: float = 6.84,
    night_poa_cutoff_wm2: float = 50.0,
    min_g_train: float = 0.05,
    require_min_samples: int = 80,
    auto_detect_poa_units: bool = True,
    force_pv_w_to_kw: bool = True,
    force_wind_kmh_to_ms: bool = True,
    g_plot_q_hi: float = 0.995,
    max_scatter: int = 20000,
    apply_cap_on_pred: bool = False,
    cap_margin: float = 0.02,
    fig_dpi: int = 160,
) -> Tuple[object, pd.DataFrame]:
    """
    Fit envelope + generate CV full-day curves.

    Returns:
        model: fitted QuantReg result object (statsmodels)
        cv_potential_curves_full_with_features: pd.DataFrame (in-memory), not saved unless save_csv=True
    """
    col_map = (col_map or DEFAULT_COL).copy()
    out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True)

    # 1) read and unify units
    df_raw = _read_csv_time(hist_csv, time_col=col_map['time'], tz=tz)
    _unify_units_inplace(df_raw, pv_col=col_map['pv'], wind_col=col_map['wind'],
                         force_pv_w_to_kw=force_pv_w_to_kw, force_wind_kmh_to_ms=force_wind_kmh_to_ms)
    poa_series = pd.to_numeric(df_raw.get(col_map['poa'], pd.Series(index=df_raw.index)), errors='coerce')

    # 2) clean and train main envelope (for plot)
    df_clean = _clean_with_poa(df_raw, poa_series, night_poa_cutoff_wm2, auto_detect_poa_units, col_map['pv'])
    X, y, train, T_med = _build_train_table(df_clean, poa_series.loc[df_clean.index], col_map, min_g_train, u0, u1)
    if len(train) == 0:
        # no training samples
        return None, pd.DataFrame()

    model, used_tau = _fit_quantile(X, y, tau)

    # optional pseudo-cap estimate (for info)
    pcap_est = None
    try:
        Gq = float(train['G_kWm2'].quantile(0.995))
        if np.isfinite(Gq) and Gq > 0:
            Xp1 = pd.DataFrame({'G':[Gq], 'G2':[Gq**2], 'GT':[Gq*T_med], 'C':[1.0]})
            pcap_est = float(model.predict(Xp1))
    except Exception:
        pcap_est = None

    # 3) plot envelope (domain-limited)
    train_plot = train.copy()
    if len(train_plot) > max_scatter:
        train_plot = train_plot.sample(max_scatter, random_state=42)
    G_hi_plot = float(train['G_kWm2'].quantile(g_plot_q_hi)) if len(train) else min_g_train * 1.5
    G_grid = np.linspace(0, max(G_hi_plot, min_g_train * 1.5), 300)
    Xp = pd.DataFrame({'G': G_grid, 'G2': G_grid**2, 'GT': G_grid * T_med, 'C': 1.0})
    P_env = model.predict(Xp)

    plt.figure(figsize=(9,5))
    plt.scatter(train_plot['G_kWm2'], train_plot[col_map['pv']], s=6, alpha=0.25, label='Train (Direct POA)')
    plt.plot(G_grid, P_env, lw=2, label=f'Envelope (τ={used_tau:.3f}, Tcell≈{T_med:.1f}°C)')
    if pcap_est is not None:
        plt.axhline(pcap_est, ls='--', lw=1.2, label=f'Pseudo-cap ≈ {pcap_est:.1f} kW')
    plt.xlabel('G_poa (kW/m²)'); plt.ylabel('AC Power (kW)')
    plt.title('Upper Envelope — Direct POA (plot domain-limited)')
    plt.legend(); plt.tight_layout()
    fig_path = out_p / 'pv_quantile_fit.png'
    plt.savefig(fig_path, dpi=fig_dpi); plt.close()

    # 4) Leave-One-Day-Out CV -> build frames_full (in-memory)
    day_index = df_clean.index.normalize()
    unique_days = pd.Index(sorted(day_index.unique()))
    frames_full = []
    base_raw_cols = [col_map['pv'], col_map['poa'], col_map['temp'], col_map['wind']]
    df_origin = df_raw.copy()
    day_index_origin = df_origin.index.normalize()

    for day in unique_days:
        val_mask = (day_index == day)
        trn_mask = ~val_mask
        df_trn = df_clean.loc[trn_mask]
        df_val = df_clean.loc[val_mask]
        if len(df_val) == 0 or len(df_trn) < require_min_samples:
            continue

        X_cv, y_cv, train_cv, T_med_cv = _build_train_table(df_trn, poa_series.loc[df_trn.index], col_map, min_g_train, u0, u1)
        if len(train_cv) < max(require_min_samples, 50):
            continue
        model_cv, _ = _fit_quantile(X_cv, y_cv, used_tau)

        feat_val = _make_feat_for_prediction(df_val, poa_series.loc[df_val.index], col_map, u0, u1)
        P_pot = _predict_series(model_cv, feat_val)

        if apply_cap_on_pred and (pcap_est is not None):
            P_pot = np.minimum(P_pot, pcap_est * (1.0 + cap_margin))

        P_day_full = _pad_day_full(P_pot)
        df_val_origin = df_origin.loc[day_index_origin == day]
        raw_cols_avail = [c for c in base_raw_cols if c in df_val_origin.columns]
        raw_day = df_val_origin.reindex(P_day_full.index)[raw_cols_avail]
        feat_val_origin = _make_feat_for_prediction(df_val_origin, poa_series.loc[df_val_origin.index], col_map, u0, u1)
        feat_day_full = feat_val_origin.reindex(P_day_full.index).rename(columns={'G_kWm2': 'F_G_kWm2', 'T_cell': 'F_T_cell'})

        df_one = pd.DataFrame({'P_pot_kW': P_day_full}, index=P_day_full.index).join(raw_day).join(feat_day_full)
        df_one['date'] = str(day.date())
        frames_full.append(df_one)

    if frames_full:
        all_days = pd.concat(frames_full, axis=0)
        cv_potential_curves_full_with_features = all_days.reset_index().rename(columns={'index': 'time'})
        if save_csv:
            csv_path = out_p / 'cv_potential_curves_full_with_features.csv'
            cv_potential_curves_full_with_features.to_csv(csv_path, index=False)
    else:
        cv_potential_curves_full_with_features = pd.DataFrame()

    return model, cv_potential_curves_full_with_features
