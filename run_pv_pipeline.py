# -*- coding: utf-8 -*-
"""
run_pv_pipeline.py

依赖：
    - pv_envelope.py  （上包络 + CV）
    - pv_local.py     （相似日 + 残差树 + 动态融合 + 可选实时修正）

能力与约定：
1) 支持“预测时间区间”逐日独立建模/预测；
2) 绘图模式可切换：
   - "per_day"：每天一幅图（单日/多日都逐日出图）；
   - "grouped"：n 天一幅图（叠加 G_fused & 合并多序列）。
3) CSV 导出：无论单日/区间，一律**导出合并 CSV**：preds_range_{s}_to_{e}.csv（可选保留逐日 CSV）。
4) Alpha 诊断：单日输出 alpha_diagnostics_YYYY-MM-DD.png；区间输出 alpha_diagnostics_range_{s}_to_{e}.png（均值）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pv_envelope as env
import pv_local as local

# =========== 可调参数（默认值可直接在此处修改） ===========
CONFIG: Dict[str, Any] = {
    # 输入与列名
    "raw_csv": r"D:\20_realtime\06_AU_单设备_结果\01_数据_分组_result\A8042P0325300060.csv",                # 原始数据CSV路径
    "out_dir": "typical_pv_outputs",                           # 输出目录
    "time_col": "time",
    "pv_col": "pvpower_mean",
    "poa_col": "global_tilted_irradiance",
    "temp_col": "temperature_2m",
    "wind_col": "wind_speed_10m",
    "tz": None,                                        # 可填 "Asia/Shanghai" 等；None 表示按数据自身

    # 单日模式：目标日（留空则自动取数据中的最后一天）
    "target_day": "",

    # 区间模式（优先级高于 target_day；都为空则退回单日模式）
    "predict_range_start": "",
    "predict_range_end":   "",

    # 1) 上包络分位数
    "envelope_quantile": 0.92,

    # 2-4) 相似日：TOP_K / 带宽 / 距离度量
    "top_k": 20,
    "bandwidth": "auto",                               # "auto" 或 数值
    "metric": "mahalanobis",                           # "mahalanobis" 或 "euclidean"

    # 5) 残差目标（None 表示L2；0.5/0.9等表示分位数目标）
    "residual_quantile": None,

    # 6) 日型特征
    "slots": 24,
    "daylight_frac_threshold": 0.05,

    # 7) 时序波动特征（滚动窗口）
    "ramp_window": 4,

    # 8) 残差树（统一 tree 参数架构：以后只改这里，避免 xgb_params/lgbm_params 交叉踩坑）
    #
    # tree.backend: auto | lgbm | xgb | sklearn
    # tree.params : 只放“模型初始化参数”（如 n_estimators, learning_rate, max_depth...）
    # tree.fit    : 只放“训练/验证/early-stopping 参数”（如 use_day_val_split, early_stopping_rounds...）
    "tree": {
        "backend": "lgbm",
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 32,
            "max_depth": -1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        "fit": {
            # 方案2：按“天”随机划分 train/val（忽略时序假设每日独立），用于记录 loss 曲线 + early stopping
            "use_day_val_split": True,
            "val_ratio": 0.30,
            "min_train_days": 3,
            "min_val_days": 2,
            "early_stopping_rounds": 50,
            "eval_metric": "mae",
            "refit_full": True,
            "verbose_eval": False,
        },
    },

    # 9) 动态融合 α 的边界与系数
    "alpha_min": 0.40,
    "alpha_max": 0.95,
    "coef_h": 0.2,
    "coef_vol": 0.2,
    "coef_gbr": 0.8,

    # 10) 实时修正（默认关闭）
    "realtime_mode": "none",           # "none" | "headroom_limit" | "incremental"
    "export_limit_kw": None,
    "load_col": None,
    "bess_col": None,
    "bess_sign": +1,

    # 11) 绘图模式与分组
    "plot_mode": "per_day",            # "per_day" 或 "grouped"
    "days_per_figure": 7,              # grouped 时每幅图的天数

    # 12) CSV 策略
    "keep_per_day_csv": False,         # 如需保留 preds_YYYY-MM-DD.csv，设为 True
}

# =========== 小工具函数 ===========
def _ensure_outdir(path: str) -> Path:
    p = Path(path); p.mkdir(parents=True, exist_ok=True)
    return p

def _plot_target_day(df: pd.DataFrame, time_col: str, out_png: Path):
    plt.figure(figsize=(11,4))
    t = pd.to_datetime(df[time_col])
    #for col in ["G_obs","G_base","G_tree","G_fused"]:
    for col in ["G_obs","G_fused"]:
        if col in df.columns:
            plt.plot(t, df[col], label=col)
    plt.xlabel("time"); plt.ylabel("Power (kW)"); plt.title("Forecast vs Baseline/Tree/Fused")
    plt.legend(); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

def _feature_importance(model_bundle: local.LocalResidualModel):
    model = getattr(model_bundle, "model", None)
    feat_names = list(getattr(model_bundle, "feature_names", []))
    importances = None
    if model is not None:
        for attr in ("feature_importances_","coef_"):
            if hasattr(model, attr):
                val = getattr(model, attr)
                if val is not None:
                    importances = np.array(val).ravel(); break
    if importances is None or len(importances) != len(feat_names):
        return pd.Series(dtype=float)
    return pd.Series(importances, index=feat_names)

def _plot_feature_importance_series(imp: pd.Series, out_png: Path, title: str):
    if imp.empty:
        return
    imp = imp.sort_values(ascending=True)
    plt.figure(figsize=(8, max(3, int(len(imp)*0.25))))
    plt.barh(range(len(imp)), imp.values)
    plt.yticks(range(len(imp)), imp.index)
    plt.xlabel("Importance"); plt.title(title)
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()


def plot_train_val_loss(train_loss, val_loss, *, best_iter=None, metric_name='rmse', title='Loss Curve', save_path=None):
    """Plot train vs validation loss curves (x-axis = boosting iterations)."""
    import matplotlib.pyplot as plt
    from pathlib import Path

    plt.figure(figsize=(9, 5))
    if train_loss is not None and len(train_loss) > 0:
        plt.plot(range(1, len(train_loss) + 1), list(train_loss), label='Train', linewidth=2)
    if val_loss is not None and len(val_loss) > 0:
        plt.plot(range(1, len(val_loss) + 1), list(val_loss), label='Validation', linewidth=2)
    if best_iter is not None:
        try:
            plt.axvline(int(best_iter), linestyle='--', alpha=0.7, label=f'Best Iter = {int(best_iter)}')
        except Exception:
            pass
    plt.xlabel('Boosting Iteration')
    plt.ylabel(str(metric_name).upper())
    plt.title(str(title))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=150)
        plt.close()
    else:
        plt.show()


def _extract_train_val_from_evals_result(evals_result: dict):
    """Parse train/val curves from LightGBM/XGBoost evals_result dict."""
    if not isinstance(evals_result, dict) or len(evals_result) == 0:
        return None, None, 'rmse'

    train_loss = None
    val_loss = None
    metric_name = 'rmse'

    for ds_name, metrics_dict in evals_result.items():
        if not isinstance(metrics_dict, dict) or len(metrics_dict) == 0:
            continue
        m = list(metrics_dict.keys())[0]
        metric_name = str(m)
        series = metrics_dict.get(m, None)
        if series is None:
            for kk, vv in metrics_dict.items():
                if str(kk).lower() == str(m).lower():
                    series = vv
                    metric_name = str(kk)
                    break
        if series is None:
            continue
        key = str(ds_name).lower()
        if ('train' in key) or (key in ('training', 'validation_0')):
            train_loss = series
        elif ('valid' in key) or (key in ('valid_1', 'validation_1')):
            val_loss = series

    return train_loss, val_loss, metric_name


def _plot_loss_curves(model_bundle: local.LocalResidualModel, out_png: Path):
    """Plot Train vs Validation loss curves (RMSE etc.) if backend returned evals_result."""
    meta = getattr(model_bundle, "meta", {}) or {}

    # Prefer explicit curves if present
    train_loss = meta.get("train_loss")
    val_loss = meta.get("val_loss")
    metric_name = meta.get("metric_name") or meta.get("eval_metric") or "rmse"

    if train_loss is None or val_loss is None:
        evals = meta.get("evals_result", None)
        train2, val2, m2 = _extract_train_val_from_evals_result(evals or {})
        if train_loss is None:
            train_loss = train2
        if val_loss is None:
            val_loss = val2
        if (not metric_name) or metric_name == "rmse":
            metric_name = m2 or metric_name

    # Nothing to plot
    if (train_loss is None or len(train_loss) == 0) and (val_loss is None or len(val_loss) == 0):
        return

    # best_iteration handling:
    # - LightGBM best_iteration_ is usually 1-based
    # - XGBoost best_iteration is usually 0-based; for plotting we show 1-based.
    best_it = meta.get("best_iteration", None)
    best_it_plot = None
    if best_it is not None:
        try:
            best_it_plot = int(best_it)
            # heuristic: if meta says xgb, shift +1 for display
            if str(meta.get("model_backend") or meta.get("backend") or "").lower().startswith("xgb"):
                best_it_plot = best_it_plot + 1
            # if already 0-based but backend unknown, also shift for readability
            elif best_it_plot >= 0 and best_it_plot < 3 and (val_loss is not None and len(val_loss) > 10):
                best_it_plot = best_it_plot + 1
        except Exception:
            best_it_plot = None

    title = "Residual Tree Loss (Train vs Val)"
    if meta.get("model_backend"):
        title += f" | backend={meta.get('model_backend')}"

    plot_train_val_loss(
        train_loss=train_loss,
        val_loss=val_loss,
        best_iter=best_it_plot,
        metric_name=str(metric_name),
        title=title,
        save_path=out_png,
    )


def _prepare_cv_and_cols(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str,str], Path]:
    out_dir = _ensure_outdir(cfg["out_dir"])
    col_map = {"time": cfg["time_col"], "pv": cfg["pv_col"], "poa": cfg["poa_col"], "temp": cfg["temp_col"], "wind": cfg["wind_col"]}
    tau = float(cfg["envelope_quantile"])
    env_model, df_cv = env.run(
        hist_csv=cfg["raw_csv"],
        out_dir=str(out_dir),
        tau=tau,
        save_csv=True,
        col_map=col_map,
        tz=cfg["tz"],
    )
    if df_cv is None or len(df_cv) == 0:
        raise SystemExit("Envelope 步骤产出为空，请检查输入数据与列名。")
    time_col = cfg["time_col"]
    df_cv[time_col] = pd.to_datetime(df_cv[time_col], errors="coerce")
    df_cv["day"] = df_cv[time_col].dt.normalize()
    return df_cv, col_map, out_dir

def _compute_alpha_diag_components(df: pd.DataFrame) -> tuple:
    alpha = df["alpha"].astype(float) if "alpha" in df.columns else pd.Series(0.0, index=df.index)
    vol_col = "gti_rollstd" if "gti_rollstd" in df.columns else ("g_base_rollstd" if "g_base_rollstd" in df.columns else None)
    if vol_col:
        vol = pd.to_numeric(df[vol_col], errors="coerce")
        vmax = np.nanpercentile(vol.values, 95) if len(vol) > 0 else 1.0
        vmax = vmax if np.isfinite(vmax) and vmax > 1e-6 else 1.0
        vol_norm = np.clip(vol / vmax, 0.0, 1.0)
    else:
        vol_norm = pd.Series(0.0, index=df.index)
    if "g_base_ratio" in df.columns:
        gbr = pd.to_numeric(df["g_base_ratio"], errors="coerce").clip(0.0, 1.0)
    elif "G_base" in df.columns:
        denom = max(1.0, float(np.nanmax(pd.to_numeric(df["G_base"], errors="coerce").values)))
        gbr = np.clip(pd.to_numeric(df["G_base"], errors="coerce") / denom, 0.0, 1.0)
    else:
        gbr = pd.Series(0.0, index=df.index)
    return alpha, vol_norm, gbr

def _plot_alpha_diag(index, alpha, H_term, vol_norm, gbr, out_png: Path, title_suffix: str = ""):
    t = pd.to_datetime(index)
    plt.figure(figsize=(11,4))
    if alpha is not None: plt.plot(t, alpha, label="alpha")
    if vol_norm is not None: plt.plot(t, vol_norm, label="vol_norm")
    if gbr is not None: plt.plot(t, gbr, label="gbr")
    if H_term is not None: plt.axhline(y=float(H_term), linestyle="--", label=f"H={H_term:.2f}")
    plt.xlabel("time"); plt.ylabel("Value")
    ttl = "Alpha diagnostics"
    if title_suffix: ttl += f" — {title_suffix}"
    plt.title(ttl)
    plt.legend(); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

def _alpha_diag_range(day_outputs, out_dir: Path, start_day, end_day):
    mins = 1440
    sum_alpha = np.zeros(mins); cnt_alpha = np.zeros(mins)
    sum_vol = np.zeros(mins);   cnt_vol = np.zeros(mins)
    sum_gbr = np.zeros(mins);   cnt_gbr = np.zeros(mins)
    H_vals = []
    for d, df in day_outputs:
        alpha, vol_norm, gbr = _compute_alpha_diag_components(df)
        tt = pd.to_datetime(alpha.index)
        m = (tt.hour*60 + tt.minute).astype(int)
        a = np.asarray(alpha, dtype=float); v = np.asarray(vol_norm, dtype=float); g = np.asarray(gbr, dtype=float)
        for vec, S, C in [(a, sum_alpha, cnt_alpha), (v, sum_vol, cnt_vol), (g, sum_gbr, cnt_gbr)]:
            mask = np.isfinite(vec)
            if mask.any():
                for mi, val in zip(m[mask], vec[mask]):
                    if 0 <= mi < mins:
                        S[mi] += val; C[mi] += 1.0
        if len(alpha) > 0 and np.isfinite(alpha).any():
            H_vals.append(float(np.nanmean(alpha)))
    with np.errstate(invalid='ignore', divide='ignore'):
        alpha_mean = np.where(cnt_alpha>0, sum_alpha/cnt_alpha, np.nan)
        vol_mean   = np.where(cnt_vol>0,   sum_vol/cnt_vol,   np.nan)
        gbr_mean   = np.where(cnt_gbr>0,   sum_gbr/cnt_gbr,   np.nan)
    x = np.arange(mins)/60.0
    plt.figure(figsize=(11,4))
    if np.isfinite(alpha_mean).any(): plt.plot(x, alpha_mean, label="alpha(mean)")
    if np.isfinite(vol_mean).any():   plt.plot(x, vol_mean, label="vol_norm(mean)")
    if np.isfinite(gbr_mean).any():   plt.plot(x, gbr_mean, label="gbr(mean)")
    if len(H_vals)>0 and np.isfinite(H_vals).any():
        Hm = float(np.nanmean(H_vals)); plt.axhline(y=Hm, linestyle="--", label=f"H(mean)={Hm:.2f}")
    plt.xlabel("hour of day"); plt.ylabel("Value")
    s = str(pd.to_datetime(start_day).date()); e = str(pd.to_datetime(end_day).date())
    plt.title(f"Alpha diagnostics (mean) — {s} to {e}")
    plt.legend(); plt.tight_layout(); 
    out_png = out_dir / f"alpha_diagnostics_range_{s}_to_{e}.png"
    plt.savefig(out_png, dpi=150); plt.close()

def _one_day_pipeline(df_cv: pd.DataFrame, cfg: Dict[str, Any], target_day: pd.Timestamp, out_dir: Path,
                      make_daily_images: bool) -> Tuple[pd.DataFrame, local.LocalResidualModel, pd.DataFrame, pd.Series]:
    time_col = cfg["time_col"]; pv_col = cfg["pv_col"]
    df_hist = df_cv[df_cv["day"] < target_day].copy()
    df_tgt  = df_cv[df_cv["day"] == target_day].copy()
    if df_hist.empty or df_tgt.empty:
        raise ValueError("需要至少 1 天历史与 1 天目标日数据。")
    GBASE_COL = "P_pot_kW"
    GOBS_COL  = pv_col if pv_col in df_tgt.columns else None
    candidate_gti = [c for c in ["POA_Wm2","global_tilted_irradiance","G_kWm2","F_G_kWm2"] if c in df_cv.columns]
    GTI_COL = candidate_gti[0] if candidate_gti else None
    candidate_temp = [c for c in [cfg["temp_col"],"T_cell","F_T_cell"] if c in df_cv.columns]
    TEMP_COL = candidate_temp[0] if candidate_temp else None
    feat_hist = local.build_day_feature_matrix(df_hist, time_col=time_col, gbase_col=GBASE_COL,
                                               temp_col=TEMP_COL, slots=cfg["slots"], daylight_frac_threshold=cfg["daylight_frac_threshold"],
                                               include_calendar=True, tz=None)
    feat_tgt  = local.build_day_feature_matrix(df_tgt,  time_col=time_col, gbase_col=GBASE_COL,
                                               temp_col=TEMP_COL, slots=cfg["slots"], daylight_frac_threshold=cfg["daylight_frac_threshold"],
                                               include_calendar=True, tz=None)
    feat_df = pd.concat([feat_hist, feat_tgt], axis=0)
    cur_day = pd.to_datetime(list(feat_tgt.index)[0])
    bandwidth = cfg["bandwidth"]
    if isinstance(bandwidth, str) and bandwidth.lower() != "auto":
        try: bandwidth = float(bandwidth)
        except Exception: bandwidth = "auto"
    w_day = local.compute_day_similarity_weights(feat_df, current_day=cur_day, metric=cfg["metric"], bandwidth=bandwidth,
                                                 top_k=int(cfg["top_k"]), include_self=False)
    residual_q = (None if cfg["residual_quantile"] in (None, "", "None") else float(cfg["residual_quantile"]))
    tree_cfg = cfg.get("tree") if isinstance(cfg.get("tree"), dict) else {"backend": "auto", "params": {}, "fit": {}}
    model_bundle = local.fit_local_residual_model(
        df_hist=df_hist, day_weights=w_day,
        g_obs_col=(GOBS_COL if GOBS_COL else "G_obs"),
        g_base_col=GBASE_COL, gti_col=GTI_COL, temp_col=TEMP_COL,
        ramp_window=int(cfg["ramp_window"]),
        quantile=residual_q,
        time_col=time_col,
        random_state=int(tree_cfg.get("params", {}).get("random_state", 42)),
        tree=tree_cfg,
    )
    
    print("[DEBUG] best_iteration(meta):", model_bundle.meta.get("best_iteration"))
    print("[DEBUG] refit_n_estimators(meta):", model_bundle.meta.get("refit_n_estimators"))
    print("[DEBUG] model_backend(meta):", model_bundle.meta.get("model_backend"))

    # 如果你用的是 xgboost，看看最终模型里到底有多少棵树
    try:
        booster = model_bundle.model.get_booster()
        print("[DEBUG] booster.num_boosted_rounds:", booster.num_boosted_rounds())
    except Exception as e:
        print("[DEBUG] no booster:", e)

    # 方案2：如果返回了训练/验证曲线，就保存一张 loss 曲线图
    if make_daily_images:
        _plot_loss_curves(model_bundle, out_dir / f"loss_curve_{str(target_day.date())}.png")

    preds = local.predict_local_residual(
        model_bundle=model_bundle, df_future=df_tgt,
        g_base_col=GBASE_COL, gti_col=GTI_COL, temp_col=TEMP_COL,
        ramp_window=int(cfg["ramp_window"]), time_col=time_col
    )
    alpha = local.compute_alpha_series(preds, w_day, cfg["alpha_min"], cfg["alpha_max"],
                                       cfg["coef_h"], cfg["coef_vol"], cfg["coef_gbr"],
                                       gti_col_in_preds=("gti_rollstd" if "gti_rollstd" in preds.columns else "g_base_rollstd"))
    G_base = pd.Series(preds["G_base"], index=preds.index)
    G_tree = pd.Series(preds["G_tree"], index=preds.index)
    G_fused = (1.0 - alpha) * G_base + alpha * G_tree
    out = preds.copy()
    out["alpha"] = alpha
    out["G_fused"] = G_fused
    if GOBS_COL and GOBS_COL in df_tgt.columns:
        out["G_obs"] = pd.to_numeric(df_tgt.set_index(time_col)[GOBS_COL], errors="coerce").reindex(out.index)
    out["date"] = str(pd.to_datetime(target_day).date())
    date_str = str(pd.to_datetime(target_day).date())
    if cfg.get("keep_per_day_csv", False):
        out_csv = out_dir / f"preds_{date_str}.csv"
        out.reset_index().rename(columns={"index": time_col}).to_csv(out_csv, index=False)
    if make_daily_images:
        comp_png = out_dir / f"plot_{date_str}.png"
        _plot_target_day(out.reset_index().rename(columns={"index": time_col}), time_col, comp_png)
        try:
            w_nonzero = out['alpha'].values
            w_nonzero = w_nonzero[np.isfinite(w_nonzero)]
            H_term = float(np.clip(np.sum((w_nonzero*0+1/len(w_nonzero))**2) if len(w_nonzero)>0 else 0.0, 0.0, 1.0))
        except Exception:
            H_term = 0.0
        a, v, g = _compute_alpha_diag_components(out)
        alpha_png = out_dir / f"alpha_diagnostics_{date_str}.png"
        _plot_alpha_diag(out.index, a.values, H_term, v.values, g.values, alpha_png, title_suffix=date_str)
        imp = _feature_importance(model_bundle)
        if not imp.empty:
            fi_png = out_dir / f"feature_importance_{date_str}.png"
            _plot_feature_importance_series(imp, fi_png, title=f"Residual Model Feature Importance — {date_str}")
    feat_row = feat_tgt.copy()
    feat_row["date"] = feat_row.index.astype(str)
    feat_row = feat_row.reset_index(drop=True)
    return out, model_bundle, feat_row, _feature_importance(model_bundle)

def _group_overlay_plots(day_outputs: List[Tuple[pd.Timestamp, pd.DataFrame]], out_dir: Path, n_per_fig: int, time_col: str):
    days_sorted = [d for d, _ in sorted(day_outputs, key=lambda x: x[0])]
    day_map = {d: df for d, df in day_outputs}
    groups = [days_sorted[i:i+n_per_fig] for i in range(0, len(days_sorted), n_per_fig)]
    for gi, group in enumerate(groups, start=1):
        plt.figure(figsize=(11,4))
        for d in group:
            df = day_map[d].reset_index().rename(columns={"index": time_col})
            t = pd.to_datetime(df[time_col]); y = df["G_fused"].values
            label = str(pd.to_datetime(d).date())
            plt.plot(t, y, label=label)
        plt.xlabel("time"); plt.ylabel("Power (kW)")
        plt.title(f"Fused Forecast Overlay ({len(group)} days)")
        plt.legend(ncol=min(4, len(group)))
        plt.tight_layout()
        out_png = out_dir / f"range_overlay_n{n_per_fig}_{gi}.png"
        plt.savefig(out_png, dpi=150); plt.close()

def _group_multi_series_plots(day_outputs: List[Tuple[pd.Timestamp, pd.DataFrame]], out_dir: Path, n_per_fig: int, time_col: str):
    days_sorted = [d for d, _ in sorted(day_outputs, key=lambda x: x[0])]
    day_map = {d: df for d, df in day_outputs}
    groups = [days_sorted[i:i+n_per_fig] for i in range(0, len(days_sorted), n_per_fig)]
    for gi, group in enumerate(groups, start=1):
        plt.figure(figsize=(12,5))
        for d in group:
            df = day_map[d].reset_index().rename(columns={"index": time_col})
            t = pd.to_datetime(df[time_col])
            for col in ["G_obs","G_base","G_tree","G_fused"]:
                if col in df.columns:
                    plt.plot(t, df[col], label=f"{col} ({str(pd.to_datetime(d).date())})")
        plt.xlabel("time"); plt.ylabel("Power (kW)")
        plt.title(f"Forecasts (G_obs/G_base/G_tree/G_fused) — Group {gi}")
        handles, labels = plt.gca().get_legend_handles_labels()
        uniq = {}; new_h, new_l = [], []
        for h, l in zip(handles, labels):
            if l not in uniq:
                uniq[l] = True; new_h.append(h); new_l.append(l)
        plt.legend(new_h, new_l, ncol=2, fontsize=8)
        plt.tight_layout()
        out_png = out_dir / f"range_plot_n{n_per_fig}_{gi}.png"
        plt.savefig(out_png, dpi=150); plt.close()

# ======= 放到工具函数区域（与其它 _helper 同级）=======
def _compute_and_save_mse_from_preds_range(out_dir: Path, s: str, e: str, time_col: str = "time") -> None:
    """
    基于 preds_range_{s}_to_{e}.csv 计算 MSE，并新增 fused-obs 对应的 MAE/RMSE，输出到 mse_range_{s}_to_{e}.csv
    计算项：
      - 原有：MSE(G_obs, G_fused)、MSE(G_obs, (G_fused + G_tree)/2)、MSE(G_obs, G_tree)
      - 新增：MAE(G_obs, G_fused)、RMSE(G_obs, G_fused)
    同时给出 overall 与逐日（按 'date' 列）两种粒度。
    """
    csv_path = out_dir / f"preds_range_{s}_to_{e}.csv"
    if not csv_path.exists():
        print("[WARN] 未找到区间预测CSV，跳过指标计算：", csv_path)
        return

    df = pd.read_csv(csv_path)
    def _num(s):
        return pd.to_numeric(s, errors="coerce")

    required = ["G_fused", "G_tree", "G_obs"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[WARN] 缺少列 {missing}，无法计算评估指标；已在 {csv_path.name} 中找到的列：{list(df.columns)}")
        return

    df["G_obs"]   = _num(df["G_obs"])
    df["G_fused"] = _num(df["G_fused"])
    df["G_tree"]  = _num(df["G_tree"])
    df["G_avgFT"] = (df["G_fused"] + df["G_tree"]) / 2.0

    # 原有MSE计算函数
    def _mse(a, b):
        m = a.notna() & b.notna()
        if not m.any():
            return np.nan, 0
        diff2 = (a[m] - b[m])**2
        return float(diff2.mean()), int(m.sum())
    
    # 新增MAE计算函数（仅用于fused-obs）
    def _mae(a, b):
        m = a.notna() & b.notna()
        if not m.any():
            return np.nan, 0
        abs_diff = np.abs(a[m] - b[m])
        return float(abs_diff.mean()), int(m.sum())

    rows = []

    # overall 粒度
    # 原有MSE计算（全量保留）
    mse_fused, n1 = _mse(df["G_obs"], df["G_fused"])
    mse_avgft, n2 = _mse(df["G_obs"], df["G_avgFT"])
    mse_tree,  n3 = _mse(df["G_obs"], df["G_tree"])
    # 新增fused-obs的MAE计算
    mae_fused, _ = _mae(df["G_obs"], df["G_fused"])
    # 新增fused-obs的RMSE计算（基于MSE）
    rmse_fused = np.sqrt(mse_fused) if not np.isnan(mse_fused) else np.nan
    
    rows.append(dict(
        scope="overall", 
        date="", 
        samples=max(n1, n2, n3),
        mse_obs_fused=mse_fused, 
        mse_obs_avgFT=mse_avgft, 
        mse_obs_tree=mse_tree,
        # 仅新增fused-obs的MAE和RMSE
        mae_obs_fused=mae_fused,
        rmse_obs_fused=rmse_fused
    ))

    # by day 粒度
    if "date" in df.columns:
        for d, g in df.groupby("date"):
            # 原有MSE计算
            mf, n1 = _mse(g["G_obs"], g["G_fused"])
            ma_mse, n2 = _mse(g["G_obs"], g["G_avgFT"])
            mt, n3 = _mse(g["G_obs"], g["G_tree"])
            # 新增fused-obs的MAE和RMSE
            mf_mae, _ = _mae(g["G_obs"], g["G_fused"])
            mf_rmse = np.sqrt(mf) if not np.isnan(mf) else np.nan
            
            rows.append(dict(
                scope="by_day", 
                date=str(d), 
                samples=max(n1, n2, n3),
                mse_obs_fused=mf, 
                mse_obs_avgFT=ma_mse, 
                mse_obs_tree=mt,
                # 仅新增fused-obs的MAE和RMSE
                mae_obs_fused=mf_mae,
                rmse_obs_fused=mf_rmse
            ))

    out_csv = out_dir / f"mse_range_{s}_to_{e}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[OK] MSE/MAE/RMSE 结果已输出：{out_csv}")

# =========== 主流程 ===========
def main():
    cfg = CONFIG.copy()
    out_dir = _ensure_outdir(cfg["out_dir"])

    # 统一的树模型配置（只用 cfg["tree"]，不再使用 lgbm_params/xgb_params 这类易踩坑的“临时兼容”键）
    if not isinstance(cfg.get("tree"), dict):
        cfg["tree"] = {"backend": "auto", "params": {}, "fit": {}}

    # 1) 上包络 + CV （始终输出 pv_quantile_fit.png 与 cv_* CSV）
    df_cv, col_map, out_dir = _prepare_cv_and_cols(cfg)
    time_col = cfg["time_col"]

    # 2) 目标日/区间
    all_days = pd.Index(sorted(df_cv["day"].unique()))
    range_start = pd.to_datetime(cfg.get("predict_range_start") or pd.NaT)
    range_end   = pd.to_datetime(cfg.get("predict_range_end") or pd.NaT)
    if pd.notna(range_start) and pd.notna(range_end):
        rs = pd.to_datetime(range_start).normalize()
        re = pd.to_datetime(range_end).normalize()
        target_days = [d for d in all_days if (d >= rs and d <= re)]
        if not target_days:
            raise SystemExit("区间内没有可用的目标日。请检查 predict_range_start / predict_range_end。")
    else:
        td = pd.to_datetime(cfg["target_day"]).normalize() if cfg["target_day"] else all_days.max()
        target_days = [td]

    plot_mode = str(cfg.get("plot_mode", "per_day")).lower()
    make_daily_images = (plot_mode == "per_day")

    # 3) 逐日运行
    day_outputs: List[Tuple[pd.Timestamp, pd.DataFrame]] = []
    feature_rows: List[pd.DataFrame] = []
    importances_list: List[pd.Series] = []
    for td in target_days:
        try:
            out_df, bundle, feat_row, imp = _one_day_pipeline(
                df_cv=df_cv, cfg=cfg, target_day=td, out_dir=out_dir,
                make_daily_images=make_daily_images
            )
            day_outputs.append((td, out_df.copy()))
            feature_rows.append(feat_row.assign(date=str(pd.to_datetime(td).date())))
            if not imp.empty:
                importances_list.append(imp)
        except Exception as e:
            print(f"[WARN] {td.date()} 失败：{e}")

    if not day_outputs:
        raise SystemExit("没有任何一天的预测成功，请检查数据。")

    # 4) 绘图（按模式）
    N = max(1, int(cfg.get("days_per_figure", 7)))
    if plot_mode == "grouped":
        _group_overlay_plots(day_outputs, out_dir, n_per_fig=N, time_col=time_col)
        _group_multi_series_plots(day_outputs, out_dir, n_per_fig=N, time_col=time_col)
        _alpha_diag_range(day_outputs, out_dir, target_days[0], target_days[-1])

    # 5) CSV 合并（单日/区间统一导出）
    comb_pred = pd.concat(
        [df.reset_index().rename(columns={"index": time_col}).assign(date=str(pd.to_datetime(d).date()))
         for d, df in day_outputs],
        axis=0, ignore_index=True
    )
    s = str(pd.to_datetime(target_days[0]).date())
    e = str(pd.to_datetime(target_days[-1]).date())
    comb_pred.to_csv(out_dir / f"preds_range_{s}_to_{e}.csv", index=False)

    _compute_and_save_mse_from_preds_range(out_dir, s, e, time_col=time_col)

    if feature_rows:
        comb_feat = pd.concat(feature_rows, axis=0, ignore_index=True)
        comb_feat.to_csv(out_dir / f"features_range_{s}_to_{e}.csv", index=False)

    # 6) 区间均值特征重要性（仅当有多天才更有意义；但这里在 grouped 或 per_day 多天时都允许输出一张汇总）
    if len(importances_list) >= 1 and len(day_outputs) > 1:
        all_feats = sorted(set().union(*[set(s.index) for s in importances_list]))
        M = [pd.Series({f: float(s_imp.get(f, 0.0)) for f in all_feats}) for s_imp in importances_list]
        mean_imp = pd.concat(M, axis=1).mean(axis=1)
        _plot_feature_importance_series(mean_imp, out_dir / f"feature_importance_range_{s}_to_{e}.png",
                                        title=f"Residual Model Feature Importance — Mean ({s} to {e})")

    # 7) 控制台提示
    print(f"[OK] 输出目录: {out_dir}")
    print(f" - 合并 CSV: preds_range_{s}_to_{e}.csv, features_range_{s}_to_{e}.csv")
    if plot_mode == "grouped":
        print(f" - 叠加图: range_overlay_n{N}_*.png & range_plot_n{N}_*.png")
        print(f" - 区间 alpha 诊断: alpha_diagnostics_range_{s}_to_{e}.png")
    else:
        if len(target_days) == 1:
            td = str(pd.to_datetime(target_days[0]).date())
            print(f" - 单日图: plot_{td}.png, alpha_diagnostics_{td}.png")
        else:
            print(" - 已按每天输出单日图、单日 alpha 诊断与（若可）特征重要性图。")

if __name__ == "__main__":
    main()
