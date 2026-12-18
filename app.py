import base64
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = r"C:\EV\ev_road_battery_model.pkl"
BG_CANDIDATES = [
    r"C:\EV\assets\doomsday_bg.jpg",
    r"C:\EV\assets\doomsday_bg.png",
    r"C:\EV\assets\ev_bg.jpg",
    r"C:\EV\assets\ev_bg.png",
]
CHEMISTRY_MAP = {"NCA": 0.0, "NCM": 1.0, "NCM_NCA": 2.0}

USAGE_PROFILES = {
    "Personal Home-Charged Commuter (Mostly AC, gentle daily use)": {
        "dc_share": 15.0,
        "dod": 60.0,
    },
    "Mixed City + Highway (Home AC + occasional fast charge)": {
        "dc_share": 35.0,
        "dod": 75.0,
    },
    "Commercial / Fleet / Heavy Highway (Frequent DC fast-charging)": {
        "dc_share": 75.0,
        "dod": 90.0,
    },
}

CLIMATE_PRESETS = {
    "Hot Tropical City (~33°C)": 33.0,
    "Moderate Climate (~25°C)": 25.0,
    "Cold / Hill Region (~12°C)": 12.0,
    "Custom Temperature (°C)": None,
}

st.set_page_config(
    page_title="Used-EV Battery & Range Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def theme():
    bg_css = ""
    for candidate in BG_CANDIDATES:
        if os.path.isfile(candidate):
            ext = os.path.splitext(candidate)[1].lstrip(".").lower()
            mime = "jpeg" if ext == "jpg" else ext
            with open(candidate, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            bg_css = f"""
            background-image:
                linear-gradient(180deg, rgba(10, 7, 6, 0.90) 0%, rgba(18, 11, 8, 0.86) 50%, rgba(9, 7, 7, 0.94) 100%),
                url("data:image/{mime};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            """
            break

    if not bg_css:
        bg_css = """
        background:
            repeating-linear-gradient(
                -45deg,
                rgba(245, 158, 11, 0.025),
                rgba(245, 158, 11, 0.025) 12px,
                transparent 12px,
                transparent 24px
            ),
            radial-gradient(circle at 18% 12%, rgba(239, 68, 68, 0.16), transparent 42%),
            radial-gradient(circle at 82% 18%, rgba(245, 158, 11, 0.14), transparent 45%),
            linear-gradient(165deg, #0b0807 0%, #150d0a 52%, #090707 100%);
        """

    st.markdown(
        f"""
        <style>
        .stApp {{
            {bg_css}
            color: #f5efe6;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        [data-testid="stSidebar"] {{
            background: rgba(14, 10, 9, 0.92);
            backdrop-filter: blur(10px);
            border-right: 1px solid rgba(245, 158, 11, 0.28);
        }}
        .header {{
            background: linear-gradient(90deg, rgba(42, 14, 12, 0.88), rgba(24, 16, 11, 0.88));
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-left: 5px solid #f59e0b;
            border-radius: 6px;
            padding: 1.1rem 1.35rem;
            margin-bottom: 1rem;
        }}
        .tag {{
            font-size: 0.72rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #fca5a5;
            margin-bottom: 0.25rem;
        }}
        .title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: #fef3c7;
            margin: 0 0 0.25rem 0;
        }}
        .sub {{
            font-size: 0.85rem;
            color: #d6c7b2;
            margin: 0;
        }}
        .bunker-card {{
            background: rgba(20, 14, 12, 0.84);
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-top: 3px solid #f59e0b;
            border-radius: 6px;
            padding: 0.9rem 1.05rem;
            min-height: 118px;
        }}
        .bunker-card.alert {{
            border-top-color: #ef4444;
            border-color: rgba(239, 68, 68, 0.48);
        }}
        .bunker-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #fbbf24;
            margin-bottom: 0.3rem;
        }}
        .bunker-val {{
            font-size: 1.45rem;
            font-weight: 700;
            color: #fffbeb;
            line-height: 1.15;
        }}
        .bunker-sub {{
            font-size: 0.78rem;
            color: #a3e635;
            margin-top: 0.35rem;
        }}
        .bunker-sub.warn {{
            color: #f87171;
        }}
        .sync-row-label {{
            font-size: 0.80rem;
            color: #e7dec8;
            margin-top: 0.35rem;
            margin-bottom: -0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _clamp(val, min_val, max_val, is_int: bool):
    clamped = max(min_val, min(max_val, val))
    return int(round(clamped)) if is_int else float(clamped)


def _sync_from_slider(key: str, min_val, max_val, is_int: bool):
    val = _clamp(st.session_state[f"{key}_sld"], min_val, max_val, is_int)
    st.session_state[key] = val
    st.session_state[f"{key}_num"] = val
    st.session_state[f"{key}_sld"] = val


def _sync_from_num(key: str, min_val, max_val, is_int: bool):
    val = _clamp(st.session_state[f"{key}_num"], min_val, max_val, is_int)
    st.session_state[key] = val
    st.session_state[f"{key}_sld"] = val
    st.session_state[f"{key}_num"] = val


def synced_slider_input(
    label: str,
    key: str,
    min_val,
    max_val,
    default_val,
    step,
    unit: str = "",
):
    """Render a slider on the left and a direct numeric entry box on the right."""
    is_int = isinstance(min_val, int) and isinstance(max_val, int) and isinstance(step, int)
    init_val = _clamp(default_val, min_val, max_val, is_int)

    if key not in st.session_state:
        st.session_state[key] = init_val
    if f"{key}_sld" not in st.session_state:
        st.session_state[f"{key}_sld"] = st.session_state[key]
    if f"{key}_num" not in st.session_state:
        st.session_state[f"{key}_num"] = st.session_state[key]

    suffix = f" ({unit})" if unit else ""
    st.markdown(f'<div class="sync-row-label">{label}{suffix}</div>', unsafe_allow_html=True)

    col_s, col_n = st.columns([0.64, 0.36], gap="small")
    with col_s:
        st.slider(
            label,
            min_value=min_val,
            max_value=max_val,
            step=step,
            key=f"{key}_sld",
            label_visibility="collapsed",
            on_change=_sync_from_slider,
            args=(key, min_val, max_val, is_int),
        )
    with col_n:
        st.number_input(
            label,
            min_value=min_val,
            max_value=max_val,
            step=step,
            key=f"{key}_num",
            label_visibility="collapsed",
            on_change=_sync_from_num,
            args=(key, min_val, max_val, is_int),
        )

    return st.session_state[key]


def render_bunker_card(label: str, value: str, sub: str, warn: bool = False):
    card_cls = "bunker-card alert" if warn else "bunker-card"
    sub_cls = "bunker-sub warn" if warn else "bunker-sub"
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="bunker-label">{label}</div>
            <div class="bunker-val">{value}</div>
            <div class="{sub_cls}">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def parse_obd_csv(uploaded_file, defaults: dict) -> tuple[dict | None, str]:
    """Extract cell-level voltage/current/efficiency signals from an OBD-II or cycler CSV."""
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return None, f"Could not read CSV: {exc}"

    if df.empty:
        return None, "Uploaded CSV is empty."

    cols_lower = {c.lower().strip(): c for c in df.columns}

    def pick_col(candidates: list[str]) -> str | None:
        for cand in candidates:
            for low, orig in cols_lower.items():
                if cand in low:
                    return orig
        return None

    v_col = pick_col(["ecell/v", "cell voltage", "mean_v", "voltage", "hv battery voltage"])
    vmin_col = pick_col(["min_v", "min cell", "lowest cell"])
    vmax_col = pick_col(["max_v", "max cell", "highest cell"])
    i_col = pick_col(["<i >/ma", "<i/ma>", "<i", "current", "battery current"])
    q_dchg_col = pick_col(["q discharge", "discharge_cap"])
    q_chg_col = pick_col(["q charge", "charge_cap"])

    if v_col is None and i_col is None:
        return None, "No recognizable voltage or current columns found in CSV."

    extracted = dict(defaults)
    notes = []

    if v_col is not None:
        v_series = pd.to_numeric(df[v_col], errors="coerce").dropna()
        if not v_series.empty:
            v_mean = float(v_series.mean())
            # Normalize pack-level voltage (~300-450V) to single-cell scale (~3.0-4.2V) if needed
            if v_mean > 50.0:
                est_series_cells = max(1.0, round(v_mean / 3.7))
                v_series = v_series / est_series_cells
                notes.append(f"Normalized ~{int(est_series_cells)}S pack voltage to cell scale")
            extracted["mean_v"] = float(np.clip(v_series.mean(), 3.0, 4.25))
            extracted["min_v"] = float(np.clip(v_series.min(), 2.4, extracted["mean_v"]))
            extracted["max_v"] = float(np.clip(v_series.max(), extracted["mean_v"], 4.35))
            notes.append(f"Voltage from `{v_col}`")

    if vmin_col is not None:
        s = pd.to_numeric(df[vmin_col], errors="coerce").dropna()
        if not s.empty:
            extracted["min_v"] = float(np.clip(s.min(), 2.4, 4.2))
    if vmax_col is not None:
        s = pd.to_numeric(df[vmax_col], errors="coerce").dropna()
        if not s.empty:
            extracted["max_v"] = float(np.clip(s.max(), 3.5, 4.35))

    if i_col is not None:
        i_series = pd.to_numeric(df[i_col], errors="coerce").dropna()
        if not i_series.empty:
            # Convert Amps to mA if magnitudes look like pack Amps (< 500)
            scale = 1000.0 if i_series.abs().max() < 500.0 else 1.0
            i_ma = i_series * scale
            chg = i_ma[i_ma > 5.0]
            dchg = -i_ma[i_ma < -5.0]
            if not chg.empty:
                extracted["mean_chg_ma"] = float(np.clip(chg.mean(), 100.0, 10000.0))
            if not dchg.empty:
                extracted["mean_dchg_ma"] = float(np.clip(dchg.mean(), 100.0, 10000.0))
            notes.append(f"Current from `{i_col}`")

    if q_dchg_col is not None and q_chg_col is not None:
        qd = pd.to_numeric(df[q_dchg_col], errors="coerce").max()
        qc = pd.to_numeric(df[q_chg_col], errors="coerce").max()
        if pd.notna(qd) and pd.notna(qc) and qc > 10.0:
            extracted["coulombic_eff"] = float(np.clip(qd / qc, 0.85, 1.03))
            notes.append("Coulombic efficiency computed")

    extracted["mean_chg_v"] = min(extracted["max_v"], extracted["mean_v"] + 0.14)
    extracted["mean_dchg_v"] = max(extracted["min_v"], extracted["mean_v"] - 0.12)
    return extracted, " | ".join(notes) if notes else "OBD telemetry loaded."


def estimate_capacity_from_test_drive(
    rated_capacity_kwh: float,
    start_soc_pct: float,
    end_soc_pct: float,
    driven_km: float,
    real_wh_per_km: float,
) -> dict | None:
    soc_drop = start_soc_pct - end_soc_pct
    if soc_drop <= 2.0 or driven_km <= 2.0:
        return None
    energy_used_kwh = (driven_km * real_wh_per_km) / 1000.0
    implied_full_kwh = energy_used_kwh / (soc_drop / 100.0)
    implied_soh_pct = float(np.clip((implied_full_kwh / rated_capacity_kwh) * 100.0, 45.0, 100.0))
    return {
        "soc_drop": round(soc_drop, 1),
        "energy_used_kwh": round(energy_used_kwh, 2),
        "implied_full_kwh": round(implied_full_kwh, 2),
        "implied_soh_pct": round(implied_soh_pct, 1),
    }


def evaluate_used_ev(
    bundle: dict,
    vehicle_age_years: float,
    odometer_km: float,
    chemistry: str,
    ambient_temp_c: float,
    dc_fast_share_pct: float,
    avg_dod_pct: float,
    rated_capacity_kwh: float,
    rated_range_km: float,
    start_soc_pct: float,
    bms_enabled: bool = False,
    bms_inputs: dict | None = None,
    trip_enabled: bool = False,
    trip_km: float = 0.0,
    road_type: str = "Mixed",
    ac_on: bool = False,
    passenger_cargo_kg: float = 75.0,
) -> dict:
    w_lgb, w_hgb = bundle["weights"]
    chem_id = CHEMISTRY_MAP.get(chemistry.upper(), 1.0)
    effective_c_rate = float(0.35 + (dc_fast_share_pct / 100.0) * 1.45)
    dod_stress = (avg_dod_pct / 80.0) ** 1.15
    est_cycles = max(1.0, (odometer_km / max(rated_range_km * 0.85, 100.0)) * dod_stress)
    thermal_stress = float(effective_c_rate * max(0.0, ambient_temp_c - 25.0))

    if bms_enabled and bms_inputs and "feature_cols" in bundle:
        cols = bundle["feature_cols"]
        row = dict(bundle["feature_defaults"])
        row.update(bms_inputs)
        row["cycle_number"] = float(est_cycles)
        row["chemistry_id"] = float(chem_id)
        row["ambient_temp_c"] = float(ambient_temp_c)
        row["c_rate"] = effective_c_rate
        row["thermal_stress"] = thermal_stress
        row["voltage_span_v"] = float(row["max_v"] - row["min_v"])
        X_in = pd.DataFrame([[row[c] for c in cols]], columns=cols, dtype="float32")
        m_lgb, m_hgb, m_q10, m_q90 = (
            bundle["lgb_model"],
            bundle["hgb_model"],
            bundle["lgb_q10"],
            bundle["lgb_q90"],
        )
        model_mode = "MODE B // FULL BMS TELEMETRY (15-FEATURE ENSEMBLE)"
    else:
        road_bundle = bundle.get("road_models", bundle)
        cols = bundle.get("road_feature_cols", bundle["feature_cols"])
        row = dict(bundle["feature_defaults"])
        row["cycle_number"] = float(est_cycles)
        row["chemistry_id"] = float(chem_id)
        row["ambient_temp_c"] = float(ambient_temp_c)
        row["c_rate"] = effective_c_rate
        row["thermal_stress"] = thermal_stress
        X_in = pd.DataFrame([[row[c] for c in cols]], columns=cols, dtype="float32")
        m_lgb, m_hgb, m_q10, m_q90 = (
            road_bundle["lgb_model"],
            road_bundle["hgb_model"],
            road_bundle["lgb_q10"],
            road_bundle["lgb_q90"],
        )
        model_mode = "MODE A // NO-TOOLS BUYER SCREENING (5-FEATURE ENSEMBLE)"

    cycle_soh = float(w_lgb * m_lgb.predict(X_in)[0] + w_hgb * m_hgb.predict(X_in)[0])
    q10_raw = float(m_q10.predict(X_in)[0])
    q90_raw = float(m_q90.predict(X_in)[0])

    heat_cal_mult = 1.25 if ambient_temp_c > 32.0 else 1.0
    calendar_fade_pct = max(0.0, vehicle_age_years - 0.5) * 1.10 * heat_cal_mult

    soh_pct = float(np.clip(cycle_soh - calendar_fade_pct, 45.0, 100.0))
    soh_low = float(np.clip(min(q10_raw, cycle_soh) - calendar_fade_pct, 45.0, 100.0))
    soh_high = float(np.clip(max(q90_raw, cycle_soh) - calendar_fade_pct, 45.0, 100.0))

    optimistic_dashboard_km = rated_range_km * (start_soc_pct / 100.0)
    base_wh_per_km = (rated_capacity_kwh * 1000.0) / rated_range_km
    arai_to_real_base = 1.24  # lab cycle (ARAI/MIDC) -> real-road baseline without AC

    if trip_enabled:
        road_factor = {"city": 0.92, "mixed": 1.03, "highway": 1.20}.get(road_type.lower(), 1.03)
        ac_factor = 1.08 if ac_on else 1.00
        temp_factor = 1.06 if (ambient_temp_c >= 32.0 or ambient_temp_c < 12.0) else 1.00
        load_factor = 1.0 + (max(0.0, passenger_cargo_kg - 75.0) / 100.0) * 0.02
        real_wh_per_km = (
            base_wh_per_km
            * arai_to_real_base
            * road_factor
            * ac_factor
            * temp_factor
            * load_factor
        )
    else:
        # Smoothly scale from climate & usage profile instead of a flat 1.08
        usage_factor = 0.96 + (dc_fast_share_pct / 100.0) * 0.14
        temp_factor = 1.10 if (ambient_temp_c >= 32.0 or ambient_temp_c < 12.0) else 1.02
        real_wh_per_km = base_wh_per_km * arai_to_real_base * usage_factor * temp_factor

    usable_full_kwh = rated_capacity_kwh * (soh_pct / 100.0)
    start_energy_kwh = usable_full_kwh * (np.clip(start_soc_pct, 0.0, 100.0) / 100.0)
    real_range_from_start_km = (start_energy_kwh * 1000.0) / real_wh_per_km
    real_full_charge_range_km = (usable_full_kwh * 1000.0) / real_wh_per_km

    trip_energy_kwh = (trip_km * real_wh_per_km) / 1000.0 if trip_enabled else 0.0
    remaining_kwh = max(0.0, start_energy_kwh - trip_energy_kwh)
    remaining_road_soc_pct = (remaining_kwh / usable_full_kwh) * 100.0 if usable_full_kwh > 0 else 0.0

    expected_soh_for_age = max(72.0, 98.0 - vehicle_age_years * 2.4)
    if soh_pct < 70.0:
        verdict = "CRITICAL CELL FADE (<70% THRESHOLD — HIGH EXTRACTION RISK)"
        level = "error"
    elif soh_pct >= expected_soh_for_age:
        verdict = "SECTOR READY — CELL HEALTH ABOVE AGE BASELINE"
        level = "success"
    elif soh_pct >= expected_soh_for_age - 4.0:
        verdict = "OPERATIONAL WITH WEAR — MONITOR THERMAL & CHARGE STRESS"
        level = "info"
    else:
        verdict = "ELEVATED DEGRADATION — RUN TEST-DRIVE OR OBD-II CHECK"
        level = "warning"

    return {
        "model_mode": model_mode,
        "estimated_cycles": est_cycles,
        "effective_c_rate": effective_c_rate,
        "predicted_soh_pct": soh_pct,
        "soh_low": soh_low,
        "soh_high": soh_high,
        "expected_soh_for_age": expected_soh_for_age,
        "verdict": verdict,
        "level": level,
        "usable_full_kwh": usable_full_kwh,
        "real_wh_per_km": real_wh_per_km,
        "optimistic_dashboard_km": optimistic_dashboard_km,
        "real_range_from_start_km": real_range_from_start_km,
        "real_full_charge_range_km": real_full_charge_range_km,
        "trip_energy_kwh": trip_energy_kwh,
        "remaining_road_soc_pct": remaining_road_soc_pct,
        "remaining_kwh": remaining_kwh,
    }


def build_chemistry_comparison(bundle: dict, ambient_temp_c: float, effective_c_rate: float) -> pd.DataFrame:
    road_bundle = bundle.get("road_models", bundle)
    cols = bundle.get("road_feature_cols", bundle["feature_cols"])
    w_lgb, w_hgb = bundle["weights"]

    cycles = np.linspace(1, 800, 80, dtype="float32")
    stress = float(effective_c_rate * max(0.0, ambient_temp_c - 25.0))
    out = {"Cycle": cycles}

    for chem_name, chem_id in CHEMISTRY_MAP.items():
        rows = []
        for c in cycles:
            r = dict(bundle["feature_defaults"])
            r["cycle_number"] = float(c)
            r["chemistry_id"] = float(chem_id)
            r["ambient_temp_c"] = float(ambient_temp_c)
            r["c_rate"] = float(effective_c_rate)
            r["thermal_stress"] = stress
            rows.append([r[col] for col in cols])
        X_grid = pd.DataFrame(rows, columns=cols, dtype="float32")
        pred = np.clip(
            w_lgb * road_bundle["lgb_model"].predict(X_grid) + w_hgb * road_bundle["hgb_model"].predict(X_grid),
            45.0,
            100.0,
        )
        out[chem_name] = np.round(pred, 2)

    return pd.DataFrame(out).set_index("Cycle")


def main():
    theme()

    st.markdown(
        """
        <div class="header">
            <div class="tag">POST-GRID TELEMETRY // 3-TIER USED-EV SURVIVAL DIAGNOSTICS</div>
            <div class="title">EV BATTERY HEALTH &amp; RANGE TERMINAL</div>
            <div class="sub">Tier 1: No-Tools Buyer Screening &bull; Tier 2: Dashboard Test-Drive Cross-Check &bull; Tier 3: OBD-II / BMS Deep Inspection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = load_bundle()
    defaults = bundle["feature_defaults"]

    with st.sidebar:
        st.header("INSPECTION MODE")
        inspection_mode = st.radio(
            "Select Buyer Data Source",
            [
                "Mode A: No-Tools Buyer Mode (Dashboard + RC)",
                "Mode B: OBD-II CSV / Service Report Telemetry",
            ],
            index=0,
        )
        bms_enabled = inspection_mode.startswith("Mode B")

        st.header("TIER 1 // VEHICLE & HISTORY")
        chemistry = st.selectbox("CELL CHEMISTRY", ["NCM", "NCA", "NCM_NCA"], index=0)
        vehicle_age_years = synced_slider_input("Vehicle Age (RC)", "age_yrs", 0.5, 12.0, 3.5, 0.5, "yrs")
        odometer_km = synced_slider_input("Odometer Reading", "odo_km", 0, 250000, 52000, 500, "km")

        if not bms_enabled:
            usage_label = st.selectbox("Previous Owner Usage Profile", list(USAGE_PROFILES.keys()), index=1)
            dc_fast_share_pct = USAGE_PROFILES[usage_label]["dc_share"]
            avg_dod_pct = USAGE_PROFILES[usage_label]["dod"]

            climate_label = st.selectbox("Operating Climate Region", list(CLIMATE_PRESETS.keys()), index=0)
            preset_temp = CLIMATE_PRESETS[climate_label]
            if preset_temp is None:
                ambient_temp_c = synced_slider_input("Custom Ambient Temp", "amb_c", -15, 55, 33, 1, "°C")
            else:
                ambient_temp_c = float(preset_temp)

            st.caption(
                f"Mapped Profile: `{dc_fast_share_pct:.0f}%` DC fast-charge | "
                f"`{avg_dod_pct:.0f}%` DoD | `{ambient_temp_c:.0f}°C` climate"
            )
        else:
            dc_fast_share_pct = synced_slider_input("DC Fast-Charge Share", "dc_pct", 0, 100, 30, 5, "%")
            avg_dod_pct = synced_slider_input("Typical DoD Swing", "dod_pct", 20, 100, 75, 5, "%")
            ambient_temp_c = synced_slider_input("Ambient Temp", "amb_c", -15, 55, 33, 1, "°C")

        st.header("PACK & DASHBOARD STATE")
        start_soc_pct = synced_slider_input("Dashboard Charge (SoC)", "soc_pct", 0, 100, 82, 1, "%")
        rated_capacity_kwh = synced_slider_input("New Usable Pack", "cap_kwh", 10.0, 150.0, 40.5, 0.5, "kWh")
        rated_range_km = synced_slider_input("New Rated Range", "rng_km", 80.0, 900.0, 315.0, 5.0, "km")

        bms_inputs = None
        if bms_enabled:
            st.divider()
            st.header("MODE B // OBD-II OR SERVICE DATA")
            obd_file = st.file_uploader("Upload OBD-II / Cycler CSV (Optional)", type=["csv"])
            obd_defaults = dict(defaults)
            if obd_file is not None:
                parsed, msg = parse_obd_csv(obd_file, defaults)
                if parsed is not None:
                    obd_defaults = parsed
                    st.success(msg)
                else:
                    st.warning(msg)

            mean_v = synced_slider_input("Mean Cell Voltage", "mean_v", 3.20, 4.15, float(round(obd_defaults["mean_v"], 2)), 0.01, "V")
            min_v = synced_slider_input("Min Cell Voltage", "min_v", 2.40, 3.40, float(round(obd_defaults["min_v"], 2)), 0.02, "V")
            max_v = synced_slider_input("Max Cell Voltage", "max_v", 3.90, 4.35, float(round(obd_defaults["max_v"], 2)), 0.01, "V")
            mean_chg_ma = synced_slider_input("Avg Charge Current", "chg_ma", 100, 8000, int(round(obd_defaults["mean_chg_ma"])), 50, "mA")
            mean_dchg_ma = synced_slider_input("Avg Discharge Current", "dchg_ma", 100, 8000, int(round(obd_defaults["mean_dchg_ma"])), 50, "mA")
            coulombic_eff = synced_slider_input("Coulombic Efficiency", "ce_eff", 0.85, 1.02, float(round(obd_defaults["coulombic_eff"], 3)), 0.002, "ratio")
            cycle_duration_h = synced_slider_input("Cycle Duration", "cyc_hr", 0.2, 12.0, float(round(obd_defaults["cycle_duration_h"], 1)), 0.1, "hr")
            bms_inputs = {
                "mean_v": mean_v,
                "min_v": min_v,
                "max_v": max_v,
                "mean_chg_v": min(max_v, mean_v + 0.14),
                "mean_dchg_v": max(min_v, mean_v - 0.12),
                "mean_chg_ma": float(mean_chg_ma),
                "mean_dchg_ma": float(mean_dchg_ma),
                "coulombic_eff": coulombic_eff,
                "cycle_duration_h": cycle_duration_h,
            }

        st.divider()
        td_enabled = st.toggle("Tier 2: Test-Drive Cross-Check (No OBD)", value=False)
        if td_enabled:
            td_start_soc = synced_slider_input("Test-Drive Start SoC", "td_s", 10, 100, 80, 1, "%")
            td_end_soc = synced_slider_input("Test-Drive End SoC", "td_e", 5, 95, 72, 1, "%")
            td_km = synced_slider_input("Test-Drive Distance", "td_km", 3, 150, 20, 1, "km")
        else:
            td_start_soc, td_end_soc, td_km = 80, 72, 20

        st.divider()
        trip_enabled = st.toggle("Optional Sector Transit / Trip Planner", value=False)
        if trip_enabled:
            trip_km = synced_slider_input("Transit Distance", "trip_km", 1, 600, 75, 1, "km")
            road_type = st.radio("Terrain / Road Profile", ["City", "Mixed", "Highway"], index=1, horizontal=True)
            passenger_cargo_kg = synced_slider_input("Crew + Salvage Load", "load_kg", 0, 600, 160, 10, "kg")
            ac_on = st.checkbox("Cabin Climate / Cooling Active", value=True)
        else:
            trip_km, road_type, passenger_cargo_kg, ac_on = 0.0, "Mixed", 75.0, False

    res = evaluate_used_ev(
        bundle=bundle,
        vehicle_age_years=vehicle_age_years,
        odometer_km=odometer_km,
        chemistry=chemistry,
        ambient_temp_c=ambient_temp_c,
        dc_fast_share_pct=dc_fast_share_pct,
        avg_dod_pct=avg_dod_pct,
        rated_capacity_kwh=rated_capacity_kwh,
        rated_range_km=rated_range_km,
        start_soc_pct=start_soc_pct,
        bms_enabled=bms_enabled,
        bms_inputs=bms_inputs,
        trip_enabled=trip_enabled,
        trip_km=trip_km,
        road_type=road_type,
        ac_on=ac_on,
        passenger_cargo_kg=passenger_cargo_kg,
    )

    getattr(st, res["level"])(
        f"**THREAT / BUYER VERDICT:** {res['verdict']} — **{res['predicted_soh_pct']:.2f}% SoH** "
        f"(age benchmark ~{res['expected_soh_for_age']:.1f}% at {vehicle_age_years:.1f} yrs)."
    )
    st.caption(
        f"ACTIVE ENGINE: `{res['model_mode']}` | EFFECTIVE C-RATE: `{res['effective_c_rate']:.2f}C` | "
        f"EST. CYCLES: `{res['estimated_cycles']:.0f}`"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_bunker_card(
            "True Battery Health (SoH)",
            f"{res['predicted_soh_pct']:.2f}%",
            f"Band: {res['soh_low']:.1f}% – {res['soh_high']:.1f}%",
            warn=res["predicted_soh_pct"] < 80.0,
        )
    with c2:
        render_bunker_card(
            "Usable Pack Capacity",
            f"{res['usable_full_kwh']:.2f} kWh",
            f"Lost {rated_capacity_kwh - res['usable_full_kwh']:.2f} kWh vs new",
            warn=(rated_capacity_kwh - res["usable_full_kwh"]) > (0.20 * rated_capacity_kwh),
        )
    with c3:
        gap_km = res["optimistic_dashboard_km"] - res["real_range_from_start_km"]
        render_bunker_card(
            "Real Transit Range (Now)",
            f"{res['real_range_from_start_km']:.1f} km",
            f"ARAI Dash overestimates by +{gap_km:.1f} km ({res['real_wh_per_km']:.1f} Wh/km)",
            warn=gap_km > 100.0,
        )
    with c4:
        if trip_enabled:
            render_bunker_card(
                f"Reserve After {trip_km:.0f} km",
                f"{res['remaining_road_soc_pct']:.1f}%",
                f"{res['remaining_kwh']:.2f} kWh left ({res['trip_energy_kwh']:.2f} kWh used)",
                warn=res["remaining_road_soc_pct"] < 15.0,
            )
        else:
            render_bunker_card(
                "Real 100% Full Range",
                f"{res['real_full_charge_range_km']:.1f} km",
                f"vs {rated_range_km:.0f} km factory rating",
            )

    if td_enabled:
        st.write("")
        td_res = estimate_capacity_from_test_drive(
            rated_capacity_kwh=rated_capacity_kwh,
            start_soc_pct=td_start_soc,
            end_soc_pct=td_end_soc,
            driven_km=td_km,
            real_wh_per_km=res["real_wh_per_km"],
        )
        if td_res is None:
            st.warning("Tier 2 Test-Drive Cross-Check: Ensure Start SoC is at least 3% higher than End SoC and distance > 2 km.")
        else:
            diff_soh = td_res["implied_soh_pct"] - res["predicted_soh_pct"]
            st.info(
                f"**Tier 2 Test-Drive Cross-Check ({td_km} km, {td_res['soc_drop']}% SoC drop):** "
                f"Implied usable pack = **{td_res['implied_full_kwh']} kWh** (**{td_res['implied_soh_pct']}% SoH**, "
                f"{diff_soh:+.1f}% vs ML estimate)."
            )

    st.write("")
    st.subheader("CHEMISTRY DECAY CURVES (0 – 800 CYCLES)")
    st.line_chart(build_chemistry_comparison(bundle, ambient_temp_c, res["effective_c_rate"]))


if __name__ == "__main__":
    main()