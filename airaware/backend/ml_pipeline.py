from __future__ import annotations

import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor  # type: ignore
except ImportError:
    XGBRegressor = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BUNDLE_PATH = MODELS_DIR / "aqi_model_bundle.joblib"
CACHE_TTL_SECONDS = 300
_GEO_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CURRENT_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_SERIES_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_LOADED_BUNDLE: Optional[Dict[str, Any]] = None

FEATURE_COLUMNS = [
    "aqi_lag_1",
    "aqi_lag_3",
    "aqi_lag_6",
    "aqi_lag_24",
    "aqi_roll_6h",
    "pm25",
    "pm10",
    "temperature",
    "humidity",
    "wind_speed",
    "surface_pressure",
    "weather_code",
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
]

WEATHER_CODE_LABELS = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    61: "Light Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    71: "Light Snow",
    80: "Rain Showers",
    95: "Thunderstorm",
}

DEMO_CITIES = {
    "bengaluru": {"name": "Bengaluru", "region": "Karnataka, India", "lat": 12.9716, "lon": 77.5946, "aqi": 86, "pm25": 29.4, "pm10": 56.8, "temp": 26, "humidity": 58, "wind": 12.4},
    "new delhi": {"name": "New Delhi", "region": "Delhi NCR, India", "lat": 28.6139, "lon": 77.2090, "aqi": 246, "pm25": 196.5, "pm10": 284.0, "temp": 21, "humidity": 64, "wind": 5.2},
    "delhi": {"name": "New Delhi", "region": "Delhi NCR, India", "lat": 28.6139, "lon": 77.2090, "aqi": 246, "pm25": 196.5, "pm10": 284.0, "temp": 21, "humidity": 64, "wind": 5.2},
    "mumbai": {"name": "Mumbai", "region": "Maharashtra, India", "lat": 19.0760, "lon": 72.8777, "aqi": 138, "pm25": 50.8, "pm10": 112.4, "temp": 29, "humidity": 71, "wind": 14.0},
    "london": {"name": "London", "region": "England, UK", "lat": 51.5072, "lon": -0.1276, "aqi": 42, "pm25": 10.2, "pm10": 19.8, "temp": 11, "humidity": 76, "wind": 18.5},
    "tokyo": {"name": "Tokyo", "region": "Kanto, Japan", "lat": 35.6762, "lon": 139.6503, "aqi": 36, "pm25": 8.6, "pm10": 17.5, "temp": 15, "humidity": 52, "wind": 16.2},
    "new york": {"name": "New York", "region": "New York, USA", "lat": 40.7128, "lon": -74.0060, "aqi": 64, "pm25": 18.4, "pm10": 33.6, "temp": 14, "humidity": 54, "wind": 15.1},
    "zurich": {"name": "Zurich", "region": "Zurich, Switzerland", "lat": 47.3769, "lon": 8.5417, "aqi": 22, "pm25": 5.4, "pm10": 11.2, "temp": 8, "humidity": 68, "wind": 13.7},
    "singapore": {"name": "Singapore", "region": "Central Region, SG", "lat": 1.3521, "lon": 103.8198, "aqi": 52, "pm25": 13.5, "pm10": 28.4, "temp": 30, "humidity": 79, "wind": 11.8},
}


def get_aqi_category(aqi: float) -> Dict[str, str]:
    val = float(aqi)
    if val <= 50:
        return {"key": "good", "label": "Good", "color": "#10B981"}
    if val <= 100:
        return {"key": "moderate", "label": "Moderate", "color": "#F59E0B"}
    if val <= 200:
        return {"key": "poor", "label": "Poor", "color": "#F97316"}
    if val <= 300:
        return {"key": "verypoor", "label": "Very Poor", "color": "#EF4444"}
    return {"key": "severe", "label": "Severe", "color": "#9333EA"}


def describe_weather_code(code: Optional[float]) -> str:
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return "Partly Cloudy"
    c = int(round(code))
    return WEATHER_CODE_LABELS.get(c, "Atmospheric Mixed")


def resolve_city(city: str) -> Dict[str, Any]:
    q = (city or "Bengaluru").strip()
    key = q.lower()
    cached = _GEO_CACHE.get(key)
    if cached and (time.time() - cached[0]) < 3600:
        return cached[1]
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results") or []
        if results:
            r = results[0]
            region_parts = [p for p in [r.get("admin1"), r.get("country")] if p]
            res = {
                "city": r["name"],
                "region": ", ".join(region_parts) or "Global Station",
                "lat": round(float(r["latitude"]), 4),
                "lon": round(float(r["longitude"]), 4),
                "from_geocoder": True,
            }
            _GEO_CACHE[key] = (time.time(), res)
            return res
    except Exception:
        pass

    if key in DEMO_CITIES:
        d = DEMO_CITIES[key]
        return {"city": d["name"], "region": d["region"], "lat": d["lat"], "lon": d["lon"], "from_geocoder": False}

    # Deterministic fallback coordinates
    d = DEMO_CITIES["bengaluru"]
    return {"city": q.title(), "region": "Fallback Station", "lat": d["lat"], "lon": d["lon"], "from_geocoder": False}


def fetch_open_meteo_history_and_forecast(lat: float, lon: float, past_days: int = 60, forecast_days: int = 7) -> pd.DataFrame:
    """Fetch aligned hourly air-quality + weather dataframe from Open-Meteo."""
    aq_resp = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "us_aqi,pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone",
            "past_days": past_days,
            "forecast_days": min(forecast_days, 5),
            "timezone": "auto",
        },
        timeout=12,
    )
    aq_resp.raise_for_status()
    aq_json = aq_resp.json()

    wx_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure,weather_code",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "auto",
        },
        timeout=12,
    )
    wx_resp.raise_for_status()
    wx_json = wx_resp.json()

    aq_h = aq_json.get("hourly") or {}
    wx_h = wx_json.get("hourly") or {}

    df_aq = pd.DataFrame(
        {
            "time": pd.to_datetime(aq_h.get("time", [])),
            "aqi": aq_h.get("us_aqi", []),
            "pm25": aq_h.get("pm2_5", []),
            "pm10": aq_h.get("pm10", []),
            "co": aq_h.get("carbon_monoxide", []),
            "no2": aq_h.get("nitrogen_dioxide", []),
            "so2": aq_h.get("sulphur_dioxide", []),
            "o3": aq_h.get("ozone", []),
        }
    )

    df_wx = pd.DataFrame(
        {
            "time": pd.to_datetime(wx_h.get("time", [])),
            "temperature": wx_h.get("temperature_2m", []),
            "humidity": wx_h.get("relative_humidity_2m", []),
            "wind_speed": wx_h.get("wind_speed_10m", []),
            "surface_pressure": wx_h.get("surface_pressure", []),
            "weather_code": wx_h.get("weather_code", []),
        }
    )

    merged = pd.merge(df_wx, df_aq, on="time", how="left").sort_values("time").reset_index(drop=True)
    return merged


def build_feature_matrix(df_hist: pd.DataFrame) -> pd.DataFrame:
    df = df_hist.copy()
    for col in ["aqi", "pm25", "pm10", "temperature", "humidity", "wind_speed", "surface_pressure", "weather_code"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.ffill().bfill()
    df["aqi_lag_1"] = df["aqi"].shift(1)
    df["aqi_lag_3"] = df["aqi"].shift(3)
    df["aqi_lag_6"] = df["aqi"].shift(6)
    df["aqi_lag_24"] = df["aqi"].shift(24)
    df["aqi_roll_6h"] = df["aqi"].rolling(6).mean()

    hours = df["time"].dt.hour
    dows = df["time"].dt.dayofweek
    df["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    df["sin_dow"] = np.sin(2 * np.pi * dows / 7.0)
    df["cos_dow"] = np.cos(2 * np.pi * dows / 7.0)

    df["target_aqi"] = df["aqi"].shift(-1)
    df["target_pm25"] = df["pm25"].shift(-1)
    df["target_pm10"] = df["pm10"].shift(-1)
    return df.dropna(subset=FEATURE_COLUMNS + ["target_aqi", "target_pm25", "target_pm10"]).reset_index(drop=True)


def train_and_evaluate_models(training_cities: Optional[List[str]] = None) -> Dict[str, Any]:
    """Train Random Forest & Linear Regression (plus optional XGBoost) on real historical Open-Meteo data."""
    cities = training_cities or ["Bengaluru", "New Delhi", "London", "Tokyo"]
    frames: List[pd.DataFrame] = []
    used_cities: List[str] = []

    now_naive = pd.Timestamp.now().floor("h")

    for c in cities:
        try:
            loc = resolve_city(c)
            raw = fetch_open_meteo_history_and_forecast(loc["lat"], loc["lon"], past_days=60, forecast_days=1)
            # Keep strictly historical observed/modelled past hours up to current hour for training/validation
            hist_only = raw[raw["time"] <= now_naive].dropna(subset=["aqi", "pm25", "pm10"]).copy()
            if len(hist_only) >= 120:
                feat_df = build_feature_matrix(hist_only)
                if len(feat_df) >= 80:
                    frames.append(feat_df)
                    used_cities.append(loc["city"])
        except Exception:
            continue

    if not frames:
        raise RuntimeError("Insufficient historical air-quality data fetched from Open-Meteo to train and validate ML models.")

    full_df = pd.concat(frames, ignore_index=True)
    # Chronological-preserving split per concatenated stream: 80% train, 20% validation
    split_idx = int(len(full_df) * 0.8)
    train_df = full_df.iloc[:split_idx]
    val_df = full_df.iloc[split_idx:]

    if len(train_df) < 100 or len(val_df) < 30:
        raise RuntimeError("Insufficient samples after train/validation split.")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)

    candidates: Dict[str, Dict[str, Any]] = {}

    # 1. Random Forest Regressor (Multi-output or per-target; per-target keeps metrics crisp)
    rf_models = {}
    for target in ["target_aqi", "target_pm25", "target_pm10"]:
        rf = RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
        rf.fit(X_train, train_df[target].to_numpy(dtype=float))
        rf_models[target] = rf

    rf_pred_aqi = rf_models["target_aqi"].predict(X_val)
    rf_mae = float(mean_absolute_error(val_df["target_aqi"], rf_pred_aqi))
    rf_rmse = float(math.sqrt(mean_squared_error(val_df["target_aqi"], rf_pred_aqi)))
    rf_r2 = float(r2_score(val_df["target_aqi"], rf_pred_aqi))
    candidates["random_forest"] = {
        "name": "Random Forest Regression",
        "models": rf_models,
        "metrics": {
            "mae": round(rf_mae, 2),
            "rmse": round(rf_rmse, 2),
            "r2": round(rf_r2, 4),
            "validation_samples": int(len(val_df)),
            "training_samples": int(len(train_df)),
        },
    }

    # 2. Linear Regression (Standardized Pipeline)
    lr_models = {}
    for target in ["target_aqi", "target_pm25", "target_pm10"]:
        lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        lr.fit(X_train, train_df[target].to_numpy(dtype=float))
        lr_models[target] = lr

    lr_pred_aqi = lr_models["target_aqi"].predict(X_val)
    lr_mae = float(mean_absolute_error(val_df["target_aqi"], lr_pred_aqi))
    lr_rmse = float(math.sqrt(mean_squared_error(val_df["target_aqi"], lr_pred_aqi)))
    lr_r2 = float(r2_score(val_df["target_aqi"], lr_pred_aqi))
    candidates["linear_regression"] = {
        "name": "Linear Regression",
        "models": lr_models,
        "metrics": {
            "mae": round(lr_mae, 2),
            "rmse": round(lr_rmse, 2),
            "r2": round(lr_r2, 4),
            "validation_samples": int(len(val_df)),
            "training_samples": int(len(train_df)),
        },
    }

    # 3. Optional XGBoost
    if XGBRegressor is not None:
        xgb_models = {}
        for target in ["target_aqi", "target_pm25", "target_pm10"]:
            xgb = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42)
            xgb.fit(X_train, train_df[target].to_numpy(dtype=float))
            xgb_models[target] = xgb
        xgb_pred = xgb_models["target_aqi"].predict(X_val)
        candidates["xgboost"] = {
            "name": "XGBoost Regression",
            "models": xgb_models,
            "metrics": {
                "mae": round(float(mean_absolute_error(val_df["target_aqi"], xgb_pred)), 2),
                "rmse": round(float(math.sqrt(mean_squared_error(val_df["target_aqi"], xgb_pred))), 2),
                "r2": round(float(r2_score(val_df["target_aqi"], xgb_pred)), 4),
                "validation_samples": int(len(val_df)),
                "training_samples": int(len(train_df)),
            },
        }

    best_key = min(candidates.keys(), key=lambda k: candidates[k]["metrics"]["rmse"])

    bundle = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_cities": used_cities,
        "total_samples": int(len(full_df)),
        "feature_columns": FEATURE_COLUMNS,
        "best_model_key": best_key,
        "candidates": candidates,
        "validated": True,
    }
    joblib.dump(bundle, BUNDLE_PATH)
    for cand in bundle.get("candidates", {}).values():
        for m in cand.get("models", {}).values():
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1
    global _LOADED_BUNDLE
    _LOADED_BUNDLE = bundle
    return bundle


def load_or_train_bundle() -> Optional[Dict[str, Any]]:
    global _LOADED_BUNDLE
    if _LOADED_BUNDLE is not None:
        return _LOADED_BUNDLE
    if BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(BUNDLE_PATH)
            if isinstance(bundle, dict) and bundle.get("validated"):
                for cand in bundle.get("candidates", {}).values():
                    for m in cand.get("models", {}).values():
                        if hasattr(m, "n_jobs"):
                            m.n_jobs = 1
                _LOADED_BUNDLE = bundle
                return bundle
        except Exception:
            pass
    try:
        _LOADED_BUNDLE = train_and_evaluate_models()
        return _LOADED_BUNDLE
    except Exception:
        return None


def get_model_status() -> Dict[str, Any]:
    bundle = load_or_train_bundle()
    if not bundle:
        return {
            "model_available": False,
            "validated": False,
            "message": "No validated ML model bundle available yet (insufficient historical data or offline).",
            "algorithms": {},
        }
    algos = {
        k: {"name": v["name"], "metrics": v["metrics"]}
        for k, v in bundle["candidates"].items()
    }
    return {
        "model_available": True,
        "validated": True,
        "best_model_key": bundle["best_model_key"],
        "best_model_name": bundle["candidates"][bundle["best_model_key"]]["name"],
        "trained_at": bundle["trained_at"],
        "training_cities": bundle["training_cities"],
        "total_samples": bundle["total_samples"],
        "algorithms": algos,
    }


def _demo_current_snapshot(city: str) -> Dict[str, Any]:
    key = (city or "bengaluru").strip().lower()
    base = DEMO_CITIES.get(key)
    if not base:
        h = sum(ord(c) for c in key)
        aqi = 38 + (h % 165)
        base = {
            "name": city.strip().title() or "Demo City",
            "region": "Simulated Station",
            "lat": 20.0,
            "lon": 77.0,
            "aqi": aqi,
            "pm25": round(aqi * 0.42, 1),
            "pm10": round(aqi * 0.78, 1),
            "temp": 18 + (h % 14),
            "humidity": 48 + (h % 32),
            "wind": 8.5,
        }
    cat = get_aqi_category(base["aqi"])
    return {
        "city": base["name"],
        "region": base["region"],
        "lat": base["lat"],
        "lon": base["lon"],
        "aqi": int(base["aqi"]),
        "pm25": float(base["pm25"]),
        "pm10": float(base["pm10"]),
        "temperature": float(base["temp"]),
        "humidity": float(base["humidity"]),
        "wind_speed": float(base["wind"]),
        "surface_pressure": 1013.0,
        "weather_condition": "Partly Cloudy",
        "severity": cat["label"],
        "severity_color": cat["color"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "Simulated Demo Data (Live API Unavailable)",
        "is_simulated": True,
    }


def _compute_epa_aqi_from_pm(pm25: float, pm10: float) -> int:
    def scale(val: float, bps: List[Tuple[float, float, int, int]]) -> int:
        for cl, ch, il, ih in bps:
            if val <= ch:
                if ch == cl:
                    return il
                return int(round(((ih - il) / (ch - cl)) * (max(cl, val) - cl) + il))
        return 500

    pm25_bps = [(0, 12, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300), (250.5, 500, 301, 500)]
    pm10_bps = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]
    return max(10, scale(pm25, pm25_bps), scale(pm10, pm10_bps))


def get_current_aqi(city: str, force_refresh: bool = False) -> Dict[str, Any]:
    loc = resolve_city(city)
    cache_key = f"{loc['lat']},{loc['lon']}"
    if not force_refresh:
        cached = _CURRENT_CACHE.get(cache_key)
        if cached and (time.time() - cached[0]) < CACHE_TTL_SECONDS:
            return cached[1]

    ow_key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if ow_key:
        try:
            aq_r = requests.get(
                "https://api.openweathermap.org/data/2.5/air_pollution",
                params={"lat": loc["lat"], "lon": loc["lon"], "appid": ow_key},
                timeout=7,
            )
            aq_r.raise_for_status()
            wx_r = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"lat": loc["lat"], "lon": loc["lon"], "units": "metric", "appid": ow_key},
                timeout=7,
            )
            wx_r.raise_for_status()
            comp = (aq_r.json().get("list") or [{}])[0].get("components") or {}
            wx_j = wx_r.json()
            pm25 = round(float(comp.get("pm2_5") or 0), 1)
            pm10 = round(float(comp.get("pm10") or 0), 1)
            aqi_val = _compute_epa_aqi_from_pm(pm25, pm10)
            cat = get_aqi_category(aqi_val)
            res = {
                "city": loc["city"],
                "region": loc["region"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "aqi": aqi_val,
                "pm25": pm25,
                "pm10": pm10,
                "co": round(float((comp.get("co") or 0) / 1000.0), 2),
                "no2": round(float(comp.get("no2") or 0), 1),
                "so2": round(float(comp.get("so2") or 0), 1),
                "o3": round(float(comp.get("o3") or 0), 1),
                "temperature": round(float((wx_j.get("main") or {}).get("temp") or 22), 1),
                "humidity": round(float((wx_j.get("main") or {}).get("humidity") or 55), 1),
                "wind_speed": round(float(((wx_j.get("wind") or {}).get("speed") or 2.8) * 3.6), 1),
                "surface_pressure": round(float((wx_j.get("main") or {}).get("pressure") or 1013), 1),
                "weather_condition": ((wx_j.get("weather") or [{}])[0].get("description") or "Clear").title(),
                "severity": cat["label"],
                "severity_color": cat["color"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "data_source": "Live Measurement (OpenWeather)",
                "is_simulated": False,
            }
            _CURRENT_CACHE[cache_key] = (time.time(), res)
            return res
        except Exception:
            pass

    try:
        aq_resp = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": loc["lat"],
                "longitude": loc["lon"],
                "current": "us_aqi,pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone",
                "timezone": "auto",
            },
            timeout=7,
        )
        aq_resp.raise_for_status()
        wx_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["lat"],
                "longitude": loc["lon"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure,weather_code",
                "timezone": "auto",
            },
            timeout=7,
        )
        wx_resp.raise_for_status()

        aq_cur = aq_resp.json().get("current") or {}
        wx_cur = wx_resp.json().get("current") or {}

        aqi_val = int(round(aq_cur.get("us_aqi") or 50))
        cat = get_aqi_category(aqi_val)
        res = {
            "city": loc["city"],
            "region": loc["region"],
            "lat": loc["lat"],
            "lon": loc["lon"],
            "aqi": aqi_val,
            "pm25": round(float(aq_cur.get("pm2_5") or 0), 1),
            "pm10": round(float(aq_cur.get("pm10") or 0), 1),
            "co": round(float((aq_cur.get("carbon_monoxide") or 0) / 1000.0), 2),
            "no2": round(float(aq_cur.get("nitrogen_dioxide") or 0), 1),
            "so2": round(float(aq_cur.get("sulphur_dioxide") or 0), 1),
            "o3": round(float(aq_cur.get("ozone") or 0), 1),
            "temperature": round(float(wx_cur.get("temperature_2m") or 22), 1),
            "humidity": round(float(wx_cur.get("relative_humidity_2m") or 55), 1),
            "wind_speed": round(float(wx_cur.get("wind_speed_10m") or 10), 1),
            "surface_pressure": round(float(wx_cur.get("surface_pressure") or 1013), 1),
            "weather_condition": describe_weather_code(wx_cur.get("weather_code")),
            "severity": cat["label"],
            "severity_color": cat["color"],
            "updated_at": aq_cur.get("time") or datetime.now(timezone.utc).isoformat(),
            "data_source": "Live Measurement (Open-Meteo)",
            "is_simulated": False,
        }
        _CURRENT_CACHE[cache_key] = (time.time(), res)
        return res
    except Exception:
        return _demo_current_snapshot(city)


def _generate_insights_and_alerts(
    city: str,
    current_aqi: int,
    points: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    insights: List[Dict[str, str]] = []
    alerts: List[Dict[str, str]] = []

    if not points:
        return insights, alerts

    aqis = [p["predicted_aqi"] for p in points]
    pm25s = [p["predicted_pm25"] for p in points]
    winds = [p["wind_speed"] for p in points]
    humidities = [p["humidity"] for p in points]

    avg_aqi = sum(aqis) / len(aqis)
    peak_aqi = max(aqis)
    min_aqi = min(aqis)
    end_aqi = aqis[-1]
    peak_pm25 = max(pm25s)
    start_pm25 = pm25s[0]

    delta = end_aqi - current_aqi
    max_jump = peak_aqi - current_aqi

    # Smart Prediction Insights (strictly grounded in the predicted numbers)
    if delta <= -8:
        insights.append({"type": "positive", "text": f"Air quality is expected to improve (projected {delta:+d} AQI from current {current_aqi} to {end_aqi})."})
    elif delta >= 8:
        insights.append({"type": "warning", "text": f"Pollution levels may increase (projected {delta:+d} AQI from current {current_aqi} to {end_aqi})."})
    else:
        insights.append({"type": "neutral", "text": f"AQI is expected to remain relatively stable near {round(avg_aqi)} (range {min_aqi}–{peak_aqi})."})

    if peak_pm25 > start_pm25 * 1.15 and peak_pm25 >= 15:
        insights.append({"type": "warning", "text": f"PM2.5 levels may increase up to {peak_pm25:.1f} µg/m³ during peak periods."})
    elif pm25s[-1] < start_pm25 * 0.85:
        insights.append({"type": "positive", "text": f"PM2.5 concentration is projected to ease toward {pm25s[-1]:.1f} µg/m³."})

    if min(winds) <= 7.0 or max(humidities) >= 78:
        insights.append({"type": "info", "text": f"Weather conditions (wind down to {min(winds):.1f} km/h, humidity up to {max(humidities):.0f}%) may influence pollutant buildup."})
    elif max(winds) >= 16.0:
        insights.append({"type": "positive", "text": f"Stronger winds (up to {max(winds):.1f} km/h) are expected to aid pollutant dispersion."})

    # Smart Pollution Alerts
    if peak_aqi >= 101:
        peak_pt = max(points, key=lambda p: p["predicted_aqi"])
        alerts.append({
            "severity": "danger" if peak_aqi >= 201 else "warning",
            "title": "Expected Unhealthy AQI",
            "message": f"{city} is predicted to reach AQI {peak_aqi} ({peak_pt['severity']}) around {peak_pt['label']}.",
        })

    if max_jump >= 25:
        alerts.append({
            "severity": "warning",
            "title": "Sudden Predicted AQI Increase",
            "message": f"Forecast shows a +{max_jump} AQI surge above current levels ({current_aqi} -> {peak_aqi}).",
        })

    if peak_pm25 >= 35.5:
        alerts.append({
            "severity": "danger" if peak_pm25 >= 55.5 else "warning",
            "title": "High PM2.5 Levels Projected",
            "message": f"Fine particulate matter (PM2.5) may peak at {peak_pm25:.1f} µg/m³. Consider N95 protection outdoors.",
        })

    if delta <= -10 or (current_aqi >= 101 and end_aqi <= 95):
        alerts.append({
            "severity": "positive",
            "title": "Improving Air Quality Window",
            "message": f"Cleaner conditions expected ahead, dropping toward AQI {end_aqi} ({get_aqi_category(end_aqi)['label']}).",
        })

    return insights, alerts


def _demo_prediction(current: Dict[str, Any], horizon: str, reason: str) -> Dict[str, Any]:
    now = datetime.now()
    base_aqi = current["aqi"]
    base_pm25 = current["pm25"]
    base_pm10 = current["pm10"]
    base_temp = current["temperature"]
    base_hum = current["humidity"]
    base_wind = current["wind_speed"]

    if horizon == "24h":
        steps = list(range(2, 25, 2))
    elif horizon == "3d":
        steps = list(range(6, 73, 6))
    else:
        steps = [d * 24 for d in range(1, 8)]

    points: List[Dict[str, Any]] = []
    for h in steps:
        dt = now + timedelta(hours=h)
        hr = dt.hour
        diurnal = 0.12 * math.sin((hr - 6) * math.pi / 12.0) + (0.08 if hr in (8, 9, 19, 20, 21) else -0.05)
        pred_aqi = max(10, min(480, int(round(base_aqi * (1.0 + diurnal)))))
        pred_pm25 = round(max(2.0, base_pm25 * (pred_aqi / max(1, base_aqi))), 1)
        pred_pm10 = round(max(4.0, base_pm10 * (pred_aqi / max(1, base_aqi))), 1)
        temp = round(base_temp + 3.0 * math.sin((hr - 9) * math.pi / 12.0), 1)
        hum = round(max(20.0, min(95.0, base_hum - 8.0 * math.sin((hr - 9) * math.pi / 12.0))), 0)
        cat = get_aqi_category(pred_aqi)
        points.append({
            "timestamp": dt.isoformat(timespec="minutes"),
            "label": dt.strftime("%H:%M") if horizon == "24h" else (dt.strftime("%a %H:%M") if horizon == "3d" else dt.strftime("%a %d %b")),
            "current_aqi": base_aqi,
            "predicted_aqi": pred_aqi,
            "predicted_pm25": pred_pm25,
            "predicted_pm10": pred_pm10,
            "temperature": temp,
            "humidity": hum,
            "wind_speed": base_wind,
            "weather_condition": current.get("weather_condition", "Partly Cloudy"),
            "severity": cat["label"],
            "severity_color": cat["color"],
        })

    insights, alerts = _generate_insights_and_alerts(current["city"], base_aqi, points)
    end_aqi = points[-1]["predicted_aqi"]
    avg_aqi = int(round(sum(p["predicted_aqi"] for p in points) / len(points)))
    cat_avg = get_aqi_category(avg_aqi)

    return {
        "city": current["city"],
        "region": current["region"],
        "horizon": horizon,
        "current": current,
        "predicted_summary": {
            "headline_aqi": points[0]["predicted_aqi"] if horizon == "24h" else avg_aqi,
            "avg_aqi": avg_aqi,
            "peak_aqi": max(p["predicted_aqi"] for p in points),
            "min_aqi": min(p["predicted_aqi"] for p in points),
            "end_aqi": end_aqi,
            "delta_from_current": end_aqi - base_aqi,
            "trend": "improving" if end_aqi - base_aqi <= -6 else ("worsening" if end_aqi - base_aqi >= 6 else "stable"),
            "severity": cat_avg["label"],
            "severity_color": cat_avg["color"],
            "avg_pm25": round(sum(p["predicted_pm25"] for p in points) / len(points), 1),
            "avg_pm10": round(sum(p["predicted_pm10"] for p in points) / len(points), 1),
            "avg_temperature": round(sum(p["temperature"] for p in points) / len(points), 1),
            "avg_humidity": round(sum(p["humidity"] for p in points) / len(points), 1),
        },
        "points": points,
        "insights": insights,
        "alerts": alerts,
        "model_info": {
            "algorithm_used": "Simulated Demo Forecast (Not a Trained AI Model)",
            "algorithm_key": "demo",
            "validated": False,
            "metrics": None,
            "note": f"Clearly labelled demo forecast shown because: {reason}",
        },
        "is_simulated": True,
    }


def predict_horizon(city: str, horizon: str = "24h", algorithm: str = "auto") -> Dict[str, Any]:
    if horizon not in ("24h", "3d", "7d"):
        horizon = "24h"

    current = get_current_aqi(city)
    bundle = load_or_train_bundle()

    if current.get("is_simulated") or not bundle:
        reason = "Live Open-Meteo telemetry unavailable" if current.get("is_simulated") else "No validated ML model bundle available"
        return _demo_prediction(current, horizon, reason)

    try:
        series_key = f"{current['lat']},{current['lon']}"
        cached_series = _SERIES_CACHE.get(series_key)
        if cached_series and (time.time() - cached_series[0]) < CACHE_TTL_SECONDS:
            raw = cached_series[1].copy()
        else:
            # Fetch recent 48h history + 7d weather forecast for the requested city
            raw = fetch_open_meteo_history_and_forecast(current["lat"], current["lon"], past_days=2, forecast_days=7)
            _SERIES_CACHE[series_key] = (time.time(), raw.copy())
        raw["aqi"] = pd.to_numeric(raw["aqi"], errors="coerce")
        raw["pm25"] = pd.to_numeric(raw["pm25"], errors="coerce")
        raw["pm10"] = pd.to_numeric(raw["pm10"], errors="coerce")
        raw["temperature"] = pd.to_numeric(raw["temperature"], errors="coerce").ffill().bfill()
        raw["humidity"] = pd.to_numeric(raw["humidity"], errors="coerce").ffill().bfill()
        raw["wind_speed"] = pd.to_numeric(raw["wind_speed"], errors="coerce").ffill().bfill()
        raw["surface_pressure"] = pd.to_numeric(raw["surface_pressure"], errors="coerce").ffill().bfill()
        raw["weather_code"] = pd.to_numeric(raw["weather_code"], errors="coerce").ffill().bfill()

        now_ts = pd.Timestamp.now().floor("h")
        hist_rows = raw[raw["time"] <= now_ts].dropna(subset=["aqi", "pm25", "pm10"]).copy()
        fut_rows = raw[raw["time"] > now_ts].copy().reset_index(drop=True)

        if len(hist_rows) < 24 or len(fut_rows) < 24:
            return _demo_prediction(current, horizon, "Insufficient recent history/weather forecast rows")

        chosen_key = algorithm if algorithm in bundle["candidates"] else bundle["best_model_key"]
        candidate = bundle["candidates"][chosen_key]
        models = candidate["models"]

        aqi_buffer = list(hist_rows["aqi"].astype(float).tail(30))
        pm25_curr = float(current["pm25"])
        pm10_curr = float(current["pm10"])

        total_hours = 24 if horizon == "24h" else (72 if horizon == "3d" else min(168, len(fut_rows)))
        hourly_preds: List[Dict[str, Any]] = []

        for step in range(min(total_hours, len(fut_rows))):
            row = fut_rows.iloc[step]
            ts = row["time"]
            hr = ts.hour
            dow = ts.dayofweek

            x_vec = np.array([[
                aqi_buffer[-1],
                aqi_buffer[-3],
                aqi_buffer[-6],
                aqi_buffer[-24],
                float(np.mean(aqi_buffer[-6:])),
                pm25_curr,
                pm10_curr,
                float(row["temperature"]),
                float(row["humidity"]),
                float(row["wind_speed"]),
                float(row["surface_pressure"]),
                float(row["weather_code"]),
                math.sin(2 * math.pi * hr / 24.0),
                math.cos(2 * math.pi * hr / 24.0),
                math.sin(2 * math.pi * dow / 7.0),
                math.cos(2 * math.pi * dow / 7.0),
            ]], dtype=float)

            next_aqi = float(np.clip(models["target_aqi"].predict(x_vec)[0], 8.0, 500.0))
            next_pm25 = float(np.clip(models["target_pm25"].predict(x_vec)[0], 1.0, 600.0))
            next_pm10 = float(np.clip(models["target_pm10"].predict(x_vec)[0], 2.0, 700.0))

            aqi_buffer.append(next_aqi)
            pm25_curr = next_pm25
            pm10_curr = next_pm10

            aqi_int = int(round(next_aqi))
            cat = get_aqi_category(aqi_int)
            hourly_preds.append({
                "dt": ts,
                "timestamp": ts.isoformat(),
                "current_aqi": current["aqi"],
                "predicted_aqi": aqi_int,
                "predicted_pm25": round(next_pm25, 1),
                "predicted_pm10": round(next_pm10, 1),
                "temperature": round(float(row["temperature"]), 1),
                "humidity": round(float(row["humidity"]), 0),
                "wind_speed": round(float(row["wind_speed"]), 1),
                "weather_condition": describe_weather_code(float(row["weather_code"])),
                "severity": cat["label"],
                "severity_color": cat["color"],
            })

        # Downsample cleanly by horizon for legible Recharts visualization
        if horizon == "24h":
            selected = [hourly_preds[i] for i in range(1, len(hourly_preds), 2)]
            for p in selected:
                p["label"] = p["dt"].strftime("%H:%M")
        elif horizon == "3d":
            selected = [hourly_preds[i] for i in range(5, len(hourly_preds), 6)]
            for p in selected:
                p["label"] = p["dt"].strftime("%a %H:%M")
        else:
            # Aggregate daily averages + peak-aware view for 7 days
            df_p = pd.DataFrame(hourly_preds)
            df_p["day"] = df_p["dt"].dt.date
            selected = []
            for day_val, grp in df_p.groupby("day", sort=True):
                mean_aqi = int(round(grp["predicted_aqi"].mean()))
                cat = get_aqi_category(mean_aqi)
                first_dt = grp["dt"].iloc[0]
                selected.append({
                    "timestamp": first_dt.isoformat(),
                    "label": first_dt.strftime("%a %d %b"),
                    "current_aqi": current["aqi"],
                    "predicted_aqi": mean_aqi,
                    "predicted_pm25": round(float(grp["predicted_pm25"].mean()), 1),
                    "predicted_pm10": round(float(grp["predicted_pm10"].mean()), 1),
                    "temperature": round(float(grp["temperature"].mean()), 1),
                    "humidity": round(float(grp["humidity"].mean()), 0),
                    "wind_speed": round(float(grp["wind_speed"].mean()), 1),
                    "weather_condition": grp["weather_condition"].mode().iloc[0],
                    "severity": cat["label"],
                    "severity_color": cat["color"],
                })

        # Remove non-JSON-serializable Timestamp object if present
        clean_points = []
        for p in selected:
            cp = dict(p)
            cp.pop("dt", None)
            clean_points.append(cp)

        insights, alerts = _generate_insights_and_alerts(current["city"], current["aqi"], clean_points)
        avg_aqi = int(round(sum(p["predicted_aqi"] for p in clean_points) / len(clean_points)))
        end_aqi = clean_points[-1]["predicted_aqi"]
        cat_avg = get_aqi_category(avg_aqi)

        return {
            "city": current["city"],
            "region": current["region"],
            "horizon": horizon,
            "current": current,
            "predicted_summary": {
                "headline_aqi": clean_points[0]["predicted_aqi"] if horizon == "24h" else avg_aqi,
                "avg_aqi": avg_aqi,
                "peak_aqi": max(p["predicted_aqi"] for p in clean_points),
                "min_aqi": min(p["predicted_aqi"] for p in clean_points),
                "end_aqi": end_aqi,
                "delta_from_current": end_aqi - current["aqi"],
                "trend": "improving" if end_aqi - current["aqi"] <= -6 else ("worsening" if end_aqi - current["aqi"] >= 6 else "stable"),
                "severity": cat_avg["label"],
                "severity_color": cat_avg["color"],
                "avg_pm25": round(sum(p["predicted_pm25"] for p in clean_points) / len(clean_points), 1),
                "avg_pm10": round(sum(p["predicted_pm10"] for p in clean_points) / len(clean_points), 1),
                "avg_temperature": round(sum(p["temperature"] for p in clean_points) / len(clean_points), 1),
                "avg_humidity": round(sum(p["humidity"] for p in clean_points) / len(clean_points), 1),
            },
            "points": clean_points,
            "insights": insights,
            "alerts": alerts,
            "model_info": {
                "algorithm_used": candidate["name"],
                "algorithm_key": chosen_key,
                "validated": True,
                "trained_at": bundle["trained_at"],
                "training_cities": bundle["training_cities"],
                "metrics": candidate["metrics"],
                "all_algorithms": {
                    k: {"name": v["name"], "metrics": v["metrics"]}
                    for k, v in bundle["candidates"].items()
                },
            },
            "is_simulated": False,
        }
    except Exception as exc:
        return _demo_prediction(current, horizon, str(exc))


def get_map_stations(extra_cities: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    base_cities = ["Bengaluru", "New Delhi", "Mumbai", "London", "Tokyo", "New York", "Zurich", "Singapore"]
    seen = set()
    ordered: List[str] = []
    for c in (extra_cities or []) + base_cities:
        key = c.strip().lower()
        if key and key not in seen:
            seen.add(key)
            ordered.append(c.strip())

    stations: List[Dict[str, Any]] = []
    for c in ordered[:12]:
        stations.append(get_current_aqi(c))
    return stations
