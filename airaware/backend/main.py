from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import database
import ml_pipeline
import pdf_report

FRONTEND_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="AirAware Smart Monitoring & AI Prediction API",
    description="FastAPI, Scikit-learn, and SQLite backend for AirAware.",
    version="2.0.0",
)

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allow_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    database.init_db()


# ---------- Request Schemas ----------

class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class PreferencesRequest(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=80)
    alert_threshold: Optional[int] = Field(None, ge=50, le=300)
    theme: Optional[str] = None
    temperature_unit: Optional[str] = None
    preferred_model: Optional[str] = None


class FavoriteRequest(BaseModel):
    city: str = Field(..., min_length=1, max_length=100)
    region: str = ""
    lat: float = 0.0
    lon: float = 0.0


# ---------- Auth Dependency ----------

def _extract_bearer(authorization: Optional[str] = Header(None)) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def require_user_id(token: Optional[str] = Depends(_extract_bearer)) -> int:
    user_id = database.get_user_id_from_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    return user_id


# ---------- Health & Config Status ----------

@app.get("/api/health")
def health_check():
    db_info = database.get_db_health()
    return {
        "status": "ok",
        "service": "AirAware Platform API",
        "database": db_info,
        "openweather_configured": bool(os.environ.get("OPENWEATHER_API_KEY", "").strip()),
        "ml_bundle_present": ml_pipeline.BUNDLE_PATH.exists(),
    }


# ---------- Auth & User Profile Endpoints ----------

@app.post("/api/auth/register")
def register(payload: RegisterRequest):
    if "@" not in payload.email or "." not in payload.email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    try:
        return database.create_user(payload.full_name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    result = database.authenticate_user(payload.email, payload.password)
    if not result:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return result


@app.post("/api/auth/logout")
def logout(token: Optional[str] = Depends(_extract_bearer)):
    if token:
        database.revoke_session(token)
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def get_me(user_id: int = Depends(require_user_id)):
    bundle = database.get_user_bundle(user_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="User not found.")
    return bundle


@app.put("/api/profile/preferences")
def update_preferences(payload: PreferencesRequest, user_id: int = Depends(require_user_id)):
    return database.update_user_preferences(
        user_id=user_id,
        full_name=payload.full_name,
        alert_threshold=payload.alert_threshold,
        theme=payload.theme,
        temperature_unit=payload.temperature_unit,
        preferred_model=payload.preferred_model,
    )


@app.get("/api/favorites")
def get_favorites(user_id: int = Depends(require_user_id)):
    return {"favorites": database.list_favorites(user_id)}


@app.post("/api/favorites")
def add_favorite(payload: FavoriteRequest, user_id: int = Depends(require_user_id)):
    favs = database.add_favorite(user_id, payload.city, payload.region, payload.lat, payload.lon)
    return {"favorites": favs}


@app.delete("/api/favorites/{city}")
def delete_favorite(city: str, user_id: int = Depends(require_user_id)):
    favs = database.remove_favorite(user_id, city)
    return {"favorites": favs}


# ---------- Air Quality, Map & PDF Report Endpoints ----------

@app.get("/api/current-aqi")
def current_aqi(
    city: str = Query("Bengaluru", min_length=1, max_length=100),
    refresh: bool = Query(False),
):
    try:
        return ml_pipeline.get_current_aqi(city, force_refresh=refresh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to fetch current AQI: {exc}")


@app.get("/api/map/stations")
def map_stations(cities: Optional[str] = Query(None)):
    extra = [c.strip() for c in cities.split(",") if c.strip()] if cities else []
    return {"stations": ml_pipeline.get_map_stations(extra_cities=extra)}


@app.get("/api/report/pdf")
def download_pdf_report(city: str = Query("Bengaluru", min_length=1, max_length=100)):
    current = ml_pipeline.get_current_aqi(city)
    forecast_24h = ml_pipeline.predict_horizon(city=city, horizon="24h", algorithm="auto")
    pdf_bytes = pdf_report.build_aqi_pdf_bytes(current, forecast_24h)
    safe_city = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in current.get("city", city))
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="AirAware-Report-{safe_city}.pdf"'},
    )


# ---------- AI / ML Prediction Endpoints ----------

@app.get("/api/predict/24h")
def predict_24h(
    city: str = Query("Bengaluru", min_length=1, max_length=100),
    model: str = Query("auto"),
):
    return ml_pipeline.predict_horizon(city=city, horizon="24h", algorithm=model)


@app.get("/api/predict/3d")
def predict_3d(
    city: str = Query("Bengaluru", min_length=1, max_length=100),
    model: str = Query("auto"),
):
    return ml_pipeline.predict_horizon(city=city, horizon="3d", algorithm=model)


@app.get("/api/predict/7d")
def predict_7d(
    city: str = Query("Bengaluru", min_length=1, max_length=100),
    model: str = Query("auto"),
):
    return ml_pipeline.predict_horizon(city=city, horizon="7d", algorithm=model)


@app.get("/api/predict/compare")
def compare_predictions(
    cities: str = Query("Bengaluru,New Delhi,London"),
    horizon: str = Query("24h"),
    model: str = Query("auto"),
):
    city_list = [c.strip() for c in cities.split(",") if c.strip()][:4]
    if not city_list:
        raise HTTPException(status_code=400, detail="Provide at least one city name.")

    results = []
    for c in city_list:
        res = ml_pipeline.predict_horizon(city=c, horizon=horizon, algorithm=model)
        results.append({
            "city": res["city"],
            "region": res["region"],
            "current_aqi": res["current"]["aqi"],
            "predicted_avg_aqi": res["predicted_summary"]["avg_aqi"],
            "predicted_peak_aqi": res["predicted_summary"]["peak_aqi"],
            "predicted_pm25": res["predicted_summary"]["avg_pm25"],
            "predicted_pm10": res["predicted_summary"]["avg_pm10"],
            "trend": res["predicted_summary"]["trend"],
            "severity": res["predicted_summary"]["severity"],
            "severity_color": res["predicted_summary"]["severity_color"],
            "is_simulated": res["is_simulated"],
            "points": res["points"],
        })
    return {"horizon": horizon, "cities": results}


@app.get("/api/model/status")
def model_status():
    return ml_pipeline.get_model_status()


@app.post("/api/model/train")
def train_models(cities: Optional[str] = Query(None)):
    city_list: Optional[List[str]] = None
    if cities:
        city_list = [c.strip() for c in cities.split(",") if c.strip()][:6]
    try:
        bundle = ml_pipeline.train_and_evaluate_models(training_cities=city_list)
        return {
            "status": "trained",
            "validated": True,
            "best_model_key": bundle["best_model_key"],
            "best_model_name": bundle["candidates"][bundle["best_model_key"]]["name"],
            "trained_at": bundle["trained_at"],
            "training_cities": bundle["training_cities"],
            "total_samples": bundle["total_samples"],
            "algorithms": {
                k: {"name": v["name"], "metrics": v["metrics"]}
                for k, v in bundle["candidates"].items()
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


# ---------- Static Frontend Serving ----------

@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/src", StaticFiles(directory=FRONTEND_DIR / "src"), name="src")


@app.get("/styles.css")
def serve_css():
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")
