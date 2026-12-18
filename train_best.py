import glob
import os
import re
import sys
print("RUNNING PYTHON:", sys.executable)
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = r"C:\EV"
CACHE_PATH = r"C:\EV\cycles_cache.parquet"
MODEL_OUT = r"C:\EV\ev_road_battery_model.pkl"

FOLDERS = {
    "Dataset_1_NCA_battery": 0,      # NCA
    "Dataset_2_NCM_battery": 1,      # NCM
    "Dataset_3_NCM_NCA_battery": 2,  # NCM+NCA blend
}

USE_COLS = [
    "time/s",
    "Ecell/V",
    "<I>/mA",
    "Q discharge/mA.h",
    "Q charge/mA.h",
    "cycle number",
]


def parse_filename_conditions(filename: str) -> tuple[float, float]:
    """Extract ambient temperature (C) and C-rate from names like CY25-025_1-#1.csv."""
    match = re.search(r"CY(\d+)-(\d+)", filename, re.IGNORECASE)
    if not match:
        return 25.0, 0.5
    temp_c = float(match.group(1))
    rate_raw = match.group(2)
    c_rate = float(f"0.{rate_raw[1:]}") if rate_raw.startswith("0") and len(rate_raw) > 1 else float(rate_raw)
    return temp_c, c_rate


def summarize_cell_file(filepath: str, chemistry_id: int) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(
            filepath,
            usecols=USE_COLS,
            dtype={c: "float32" for c in USE_COLS},
            low_memory=False,
        )
    except Exception as exc:
        print(f"Skipping {os.path.basename(filepath)}: {exc}")
        return None

    df = df.dropna(subset=["cycle number", "Q discharge/mA.h", "Ecell/V", "<I>/mA"])
    if df.empty:
        return None

    df["cycle"] = df["cycle number"].round().astype("int32")
    df = df[df["cycle"] >= 1]
    if df.empty:
        return None

    temp_c, c_rate = parse_filename_conditions(os.path.basename(filepath))

    current = df["<I>/mA"].to_numpy(dtype=np.float32)
    voltage = df["Ecell/V"].to_numpy(dtype=np.float32)

    df["chg_v"] = np.where(current > 5.0, voltage, np.nan)
    df["dchg_v"] = np.where(current < -5.0, voltage, np.nan)
    df["chg_i"] = np.where(current > 5.0, current, np.nan)
    df["dchg_i"] = np.where(current < -5.0, -current, np.nan)

    grouped = df.groupby("cycle", as_index=False).agg(
        discharge_cap_mah=("Q discharge/mA.h", "max"),
        charge_cap_mah=("Q charge/mA.h", "max"),
        mean_v=("Ecell/V", "mean"),
        min_v=("Ecell/V", "min"),
        max_v=("Ecell/V", "max"),
        mean_chg_v=("chg_v", "mean"),
        mean_dchg_v=("dchg_v", "mean"),
        mean_chg_ma=("chg_i", "mean"),
        mean_dchg_ma=("dchg_i", "mean"),
        t_start=("time/s", "min"),
        t_end=("time/s", "max"),
    )

    early_caps = grouped.loc[grouped["cycle"] <= 5, "discharge_cap_mah"]
    if early_caps.empty or early_caps.max() <= 100.0:
        return None

    nominal_cap_mah = float(np.percentile(early_caps, 90))
    grouped = grouped[grouped["discharge_cap_mah"] > 0.35 * nominal_cap_mah].copy()
    if len(grouped) < 5:
        return None

    grouped["soh_pct"] = np.clip(
        (grouped["discharge_cap_mah"] / nominal_cap_mah) * 100.0, 40.0, 102.0
    ).astype("float32")

    grouped["cycle_number"] = grouped["cycle"].astype("float32")
    grouped["chemistry_id"] = np.float32(chemistry_id)
    grouped["ambient_temp_c"] = np.float32(temp_c)
    grouped["c_rate"] = np.float32(c_rate)
    grouped["coulombic_eff"] = np.clip(
        grouped["discharge_cap_mah"] / np.maximum(grouped["charge_cap_mah"], 1.0),
        0.5,
        1.05,
    ).astype("float32")
    grouped["voltage_span_v"] = (grouped["max_v"] - grouped["min_v"]).astype("float32")
    grouped["cycle_duration_h"] = np.maximum(
        (grouped["t_end"] - grouped["t_start"]) / 3600.0, 0.05
    ).astype("float32")
    grouped["thermal_stress"] = (
        grouped["c_rate"] * np.maximum(0.0, grouped["ambient_temp_c"] - 25.0)
    ).astype("float32")
    grouped["cell_id"] = f"{chemistry_id}_{os.path.basename(filepath)}"

    return grouped


def build_dataset() -> pd.DataFrame:
    frames = []
    for folder, chem_id in FOLDERS.items():
        pattern = os.path.join(BASE_DIR, folder, "*.csv")
        files = sorted(glob.glob(pattern))
        print(f"Processing {folder}: {len(files)} files...")
        for f in files:
            summary = summarize_cell_file(f, chem_id)
            if summary is not None:
                frames.append(summary)

    if not frames:
        raise RuntimeError("No valid cycle summaries extracted. Check folder paths in C:\\EV.")

    return pd.concat(frames, ignore_index=True)


def load_or_build_cycles(force_rebuild: bool = False) -> pd.DataFrame:
    if not force_rebuild and os.path.exists(CACHE_PATH):
        print(f"Loading cached cycle summaries from {CACHE_PATH}...")
        return pd.read_parquet(CACHE_PATH)

    df = build_dataset()
    try:
        df.to_parquet(CACHE_PATH, index=False)
        print(f"Saved cycle cache to {CACHE_PATH}")
    except Exception as exc:
        print(f"Parquet cache skipped ({exc}); continuing in memory.")
    return df


def main():
    df = load_or_build_cycles()

    feature_cols = [
        "cycle_number",
        "chemistry_id",
        "ambient_temp_c",
        "c_rate",
        "mean_v",
        "min_v",
        "max_v",
        "mean_chg_v",
        "mean_dchg_v",
        "mean_chg_ma",
        "mean_dchg_ma",
        "coulombic_eff",
        "voltage_span_v",
        "cycle_duration_h",
        "thermal_stress",
    ]

    for col in ["mean_chg_v", "mean_dchg_v"]:
        df[col] = df[col].fillna(df["mean_v"])
    for col in ["mean_chg_ma", "mean_dchg_ma"]:
        df[col] = df[col].fillna(df[col].median())

    X = df[feature_cols].astype("float32")
    y = df["soh_pct"].to_numpy(dtype=np.float32)
    groups = df["cell_id"].to_numpy()

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_val_idx, test_idx = next(gss_test.split(X, y, groups))

    X_tv, y_tv, g_tv = X.iloc[train_val_idx], y[train_val_idx], groups[train_val_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, val_idx = next(gss_val.split(X_tv, y_tv, g_tv))
    X_tr, y_tr = X_tv.iloc[tr_idx], y_tv[tr_idx]
    X_val, y_val = X_tv.iloc[val_idx], y_tv[val_idx]

    # 1. LightGBM Point Model (using LightGBM 4.7+ eval_X / eval_y)
    lgb_point = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=47,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    lgb_point.fit(
        X_tr,
        y_tr,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # 2. HistGradientBoostingRegressor Point Model
    hgb_point = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=350,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=42,
    )
    hgb_point.fit(X_tv, y_tv)

    # 3. Quantile Models (10th & 90th percentile uncertainty bounds)
    lgb_q10 = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.10,
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=35,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    lgb_q10.fit(
        X_tr,
        y_tr,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    lgb_q90 = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.90,
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=35,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    lgb_q90.fit(
        X_tr,
        y_tr,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    pred_lgb = lgb_point.predict(X_test)
    pred_hgb = hgb_point.predict(X_test)
    pred_blend = 0.70 * pred_lgb + 0.30 * pred_hgb

    print(f"\nTotal summarized cycles  : {len(df):,} across {df['cell_id'].nunique()} battery cells")
    print(f"Unseen Cells LightGBM MAE: {mean_absolute_error(y_test, pred_lgb):.3f}%")
    print(f"Unseen Cells Blend MAE   : {mean_absolute_error(y_test, pred_blend):.3f}%")
    print(f"Unseen Cells Blend RMSE  : {root_mean_squared_error(y_test, pred_blend):.3f}%")

    print("\nPer-Chemistry Unseen Test Breakdown:")
    chem_names = {0.0: "NCA", 1.0: "NCM", 2.0: "NCM_NCA"}
    test_chem = X_test["chemistry_id"].to_numpy()
    for cid, cname in chem_names.items():
        mask = test_chem == cid
        if np.any(mask):
            c_mae = mean_absolute_error(y_test[mask], pred_blend[mask])
            c_rmse = root_mean_squared_error(y_test[mask], pred_blend[mask])
            print(f"  {cname:7s} (n={mask.sum():5d}) -> MAE: {c_mae:.3f}% | RMSE: {c_rmse:.3f}%")

    feature_defaults = X.median().to_dict()

    bundle = {
        "lgb_model": lgb_point,
        "hgb_model": hgb_point,
        "lgb_q10": lgb_q10,
        "lgb_q90": lgb_q90,
        "feature_cols": feature_cols,
        "feature_defaults": feature_defaults,
        "weights": (0.70, 0.30),
    }
    joblib.dump(bundle, MODEL_OUT)
    print(f"\nSaved trained model bundle to: {MODEL_OUT}")


if __name__ == "__main__":
    main()