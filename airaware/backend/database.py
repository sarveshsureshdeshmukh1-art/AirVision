from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "airaware.db"


def get_db_path() -> Path:
    custom = os.environ.get("DATABASE_PATH", "").strip()
    return Path(custom) if custom else DEFAULT_DB_PATH


def get_conn() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS favorites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                city TEXT NOT NULL,
                region TEXT DEFAULT '',
                lat REAL DEFAULT 0,
                lon REAL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, city),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS preferences (
                user_id INTEGER PRIMARY KEY,
                alert_threshold INTEGER NOT NULL DEFAULT 100,
                theme TEXT NOT NULL DEFAULT 'light',
                temperature_unit TEXT NOT NULL DEFAULT 'C',
                preferred_model TEXT NOT NULL DEFAULT 'auto',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_user(full_name: str, email: str, password: str) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    clean_email = email.strip().lower()
    clean_name = full_name.strip()
    pw_hash = hash_password(password)

    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if existing:
            raise ValueError("An account with this email already exists.")

        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (clean_name, clean_email, pw_hash, now),
        )
        user_id = cur.lastrowid
        conn.execute(
            "INSERT INTO preferences (user_id, alert_threshold, theme, temperature_unit, preferred_model, updated_at) VALUES (?, 100, 'light', 'C', 'auto', ?)",
            (user_id, now),
        )
        token = _create_session_in_conn(conn, user_id)

    return {
        "token": token,
        "user": get_user_bundle(user_id),
    }


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    clean_email = email.strip().lower()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        token = _create_session_in_conn(conn, row["id"])

    return {
        "token": token,
        "user": get_user_bundle(row["id"]),
    }


def _create_session_in_conn(conn: sqlite3.Connection, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=14)
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (token, user_id, now.isoformat(), expires.isoformat()),
    )
    return token


def revoke_session(token: str) -> None:
    if not token:
        return
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def get_user_id_from_token(token: Optional[str]) -> Optional[int]:
    if not token:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT user_id, expires_at FROM sessions WHERE token = ?",
            (token,),
        ).fetchone()
        if not row:
            return None
        try:
            if datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
        except Exception:
            return None
        return int(row["user_id"])


def get_user_bundle(user_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        user = conn.execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not user:
            return None

        prefs = conn.execute(
            "SELECT alert_threshold, theme, temperature_unit, preferred_model, updated_at FROM preferences WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        favs = conn.execute(
            "SELECT id, city, region, lat, lon, created_at FROM favorites WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()

        return {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "created_at": user["created_at"],
            "preferences": dict(prefs) if prefs else {
                "alert_threshold": 100,
                "theme": "light",
                "temperature_unit": "C",
                "preferred_model": "auto",
            },
            "favorites": [dict(f) for f in favs],
        }


def update_user_preferences(
    user_id: int,
    full_name: Optional[str] = None,
    alert_threshold: Optional[int] = None,
    theme: Optional[str] = None,
    temperature_unit: Optional[str] = None,
    preferred_model: Optional[str] = None,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        if full_name and full_name.strip():
            conn.execute("UPDATE users SET full_name = ? WHERE id = ?", (full_name.strip(), user_id))

        curr = conn.execute(
            "SELECT alert_threshold, theme, temperature_unit, preferred_model FROM preferences WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        new_thresh = int(alert_threshold) if alert_threshold is not None else (curr["alert_threshold"] if curr else 100)
        new_theme = theme if theme in ("light", "dark") else (curr["theme"] if curr else "light")
        new_unit = temperature_unit if temperature_unit in ("C", "F") else (curr["temperature_unit"] if curr else "C")
        new_model = preferred_model if preferred_model in ("auto", "random_forest", "linear_regression") else (curr["preferred_model"] if curr else "auto")

        conn.execute(
            """
            INSERT INTO preferences (user_id, alert_threshold, theme, temperature_unit, preferred_model, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                alert_threshold = excluded.alert_threshold,
                theme = excluded.theme,
                temperature_unit = excluded.temperature_unit,
                preferred_model = excluded.preferred_model,
                updated_at = excluded.updated_at
            """,
            (user_id, new_thresh, new_theme, new_unit, new_model, now),
        )
    return get_user_bundle(user_id) or {}


def list_favorites(user_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, city, region, lat, lon, created_at FROM favorites WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def add_favorite(user_id: int, city: str, region: str = "", lat: float = 0.0, lon: float = 0.0) -> List[Dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat()
    clean_city = city.strip()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO favorites (user_id, city, region, lat, lon, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, city) DO UPDATE SET
                region = excluded.region,
                lat = excluded.lat,
                lon = excluded.lon
            """,
            (user_id, clean_city, region.strip(), float(lat), float(lon), now),
        )
    return list_favorites(user_id)


def remove_favorite(user_id: int, city: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM favorites WHERE user_id = ? AND LOWER(city) = LOWER(?)",
            (user_id, city.strip()),
        )
    return list_favorites(user_id)


def get_db_health() -> Dict[str, Any]:
    db_path = get_db_path()
    with get_conn() as conn:
        user_count = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"]
        fav_count = conn.execute("SELECT COUNT(*) AS cnt FROM favorites").fetchone()["cnt"]
    return {
        "connected": True,
        "engine": "SQLite",
        "path": str(db_path.name),
        "users": int(user_count),
        "saved_favorites": int(fav_count),
    }
