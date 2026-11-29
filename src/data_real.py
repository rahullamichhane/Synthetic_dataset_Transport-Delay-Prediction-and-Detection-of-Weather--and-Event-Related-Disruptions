"""Real Toronto (TTC) operational delay data.

This module is the sole source of *training and evaluation* data. It downloads
the real TTC bus, streetcar and subway delay records published on the Toronto
Open Data portal (https://open.toronto.ca/), joins them with real daily weather
observations (Open-Meteo historical archive) and derives a real "event" feature
from Ontario public holidays. No synthetic data is used anywhere.

Every record is a real delay incident reported by the TTC. The binary target is

    delay_label = 1  if  Min Delay >= 10 minutes   (a "significantly delayed" trip)
    delay_label = 0  otherwise

The delay magnitude itself (``delay_minutes``) and the free-text incident / gap
columns are **never** used as model features: they are post-hoc descriptors of
the same event and would leak the target.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

# --------------------------------------------------------------------------- #
# Real TTC delay resources (Toronto Open Data, one workbook per year & mode).
# Only the 2024 files are used; the same schema exists for every year 2014-2024.
# --------------------------------------------------------------------------- #
TTC_BASE = "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset"
TTC_RESOURCES = {
    "bus": (
        f"{TTC_BASE}/e271cdae-8788-4980-96ce-6a5c95bc6618/resource/"
        "7823b829-9952-4e4c-ac8f-0fe2ef53901c/download/ttc-bus-delay-data-2024.xlsx"
    ),
    "streetcar": (
        f"{TTC_BASE}/b68cb71b-44a7-4394-97e2-5d2f41462a5d/resource/"
        "5f527714-2284-437b-958b-c02b6f21eb9d/download/ttc-streetcar-delay-data-2024.xlsx"
    ),
    "subway": (
        f"{TTC_BASE}/996cfe8d-fb35-40ce-b569-698d51fc683b/resource/"
        "2ee1a65c-da06-4ad1-bdfb-b1a57701e46a/download/ttc-subway-delay-2024.xlsx"
    ),
}

DATASET_YEAR = 2024
DELAY_THRESHOLD_MIN = 10.0
PEAK_HOURS = set(range(7, 10)) | set(range(16, 19))

# WMO weather code -> compact condition vocabulary (Open-Meteo ``weathercode``).
WEATHER_CODE_MAP = {
    0: "clear",
    1: "cloudy",
    2: "cloudy",
    3: "cloudy",
    45: "fog",
    48: "fog",
    51: "rain",
    53: "rain",
    55: "rain",
    56: "rain",
    57: "rain",
    61: "rain",
    63: "rain",
    65: "rain",
    66: "rain",
    67: "rain",
    71: "snow",
    73: "snow",
    75: "snow",
    77: "snow",
    80: "rain",
    81: "rain",
    82: "rain",
    85: "snow",
    86: "snow",
    95: "storm",
    96: "storm",
    99: "storm",
}

# Feature groups drive both the model matrix and the ablation study.
FEATURE_GROUPS: dict[str, list[str]] = {
    "time": ["hour", "day_of_week", "is_peak_hour", "is_weekend", "month"],
    "weather": ["temperature", "precipitation", "weather_condition"],
    "event": ["event_type"],
    "network": ["route_type", "direction", "route_id"],
}

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_peak_hour",
    "is_weekend",
    "month",
    "temperature",
    "precipitation",
]
CATEGORICAL_FEATURES = [
    "weather_condition",
    "event_type",
    "route_type",
    "direction",
    "route_id",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "delay_label"

# Columns that must never be used as predictors (target leakage / identifiers).
LEAKAGE_COLUMNS = ["delay_minutes", "incident", "min_gap", "vehicle_id", "timestamp"]


# --------------------------------------------------------------------------- #
# Download helpers
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"      downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ptdd-research/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as fh:
        fh.write(resp.read())
    return dest


def download_ttc_delay_data(year: int = DATASET_YEAR, force: bool = False) -> dict[str, Path]:
    """Download (and cache) the real per-mode delay workbooks for ``year``."""
    paths: dict[str, Path] = {}
    for mode, url in TTC_RESOURCES.items():
        dest = RAW_DIR / f"ttc_{mode}_delay_{year}.xlsx"
        if force and dest.exists():
            dest.unlink()
        paths[mode] = _download(url, dest)
    return paths


# --------------------------------------------------------------------------- #
# Loading + normalisation
# --------------------------------------------------------------------------- #
def _parse_time(series: pd.Series) -> pd.Series:
    """Parse a TTC ``Time`` column that may be ``HH:MM`` or ``hh:mm:ss AM/PM``."""
    out = pd.to_datetime(series.astype(str).str.strip(), format="%H:%M", errors="coerce")
    mask = out.isna()
    if mask.any():
        alt = pd.to_datetime(
            series[mask].astype(str).str.strip(), format="%I:%M:%S %p", errors="coerce"
        )
        out.loc[mask] = alt
    return out


def _load_mode(path: Path, mode: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [c.strip() for c in df.columns]

    route_col = {"bus": "Route", "streetcar": "Line", "subway": "Line"}[mode]
    dir_col = {"bus": "Direction", "streetcar": "Bound", "subway": "Bound"}[mode]
    loc_col = {"bus": "Location", "streetcar": "Location", "subway": "Station"}[mode]

    ts = pd.to_datetime(df["Date"], errors="coerce")
    tod = _parse_time(df["Time"])
    timestamp = ts + pd.to_timedelta(tod.dt.hour * 60 + tod.dt.minute, unit="m")

    direction = (
        df[dir_col].fillna("unknown").astype(str).str.strip()
        .replace({"": "unknown", "nan": "unknown", "None": "unknown"})
    )

    out = pd.DataFrame(
        {
            "timestamp": timestamp,
            "route_type": mode,
            "route_id": df[route_col].fillna("unknown").astype(str).str.strip()
            .replace({"": "unknown", "nan": "unknown", "None": "unknown"}),
            "direction": direction,
            "location": df[loc_col].astype(str).str.strip(),
            "incident": df["Incident"].astype(str) if "Incident" in df else df.get("Code"),
            "delay_minutes": pd.to_numeric(df["Min Delay"], errors="coerce"),
            "vehicle_id": df["Vehicle"].astype(str) if "Vehicle" in df else "unknown",
        }
    )
    out = out.dropna(subset=["timestamp", "delay_minutes"])
    return out


def load_ttc_records(year: int = DATASET_YEAR) -> pd.DataFrame:
    """Load and concatenate the real per-mode records into one frame."""
    paths = download_ttc_delay_data(year)
    frames = [_load_mode(paths[m], m) for m in ("bus", "streetcar", "subway")]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Weather (real, Open-Meteo historical archive)
# --------------------------------------------------------------------------- #
def fetch_weather(year: int = DATASET_YEAR, force: bool = False) -> pd.DataFrame:
    """Fetch real daily Toronto weather and cache it to ``data/raw``."""
    dest = RAW_DIR / f"weather_toronto_{year}.csv"
    if dest.exists() and not force:
        return pd.read_csv(dest, parse_dates=["date"])

    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=43.6532&longitude=-79.3832"
        f"&start_date={year}-01-01&end_date={year}-12-31"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode"
        "&timezone=America%2FToronto"
    )
    print("      downloading real daily weather (Open-Meteo archive) ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ptdd-research/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.load(resp)

    daily = payload["daily"]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "precipitation": daily["precipitation_sum"],
            "weathercode": daily["weathercode"],
        }
    )
    df["temperature"] = (df["temp_max"] + df["temp_min"]) / 2.0
    df["weather_condition"] = df["weathercode"].map(WEATHER_CODE_MAP).fillna("cloudy")
    df = df[["date", "temperature", "precipitation", "weather_condition"]]
    df.to_csv(dest, index=False)
    return df


# --------------------------------------------------------------------------- #
# Events (real Ontario public holidays)
# --------------------------------------------------------------------------- #
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the date of the ``n``-th ``weekday`` (Mon=0) of ``month``."""
    d = date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return date(year, month, 1 + offset + 7 * (n - 1))


def _last_weekday_before(year: int, month: int, day: int, weekday: int) -> date:
    from datetime import timedelta

    d = date(year, month, day)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def ontario_holidays(year: int) -> set[date]:
    """Real Ontario public holidays for ``year`` (deterministic, reproducible)."""
    from datetime import timedelta

    def observed(d: date) -> date:
        if d.weekday() == 5:  # Saturday -> Friday before
            return d - timedelta(days=1)
        if d.weekday() == 6:  # Sunday -> Monday after
            return d + timedelta(days=1)
        return d

    holidays = {
        observed(date(year, 1, 1)),          # New Year's Day
        _nth_weekday(year, 2, 0, 3),         # Family Day
        _last_weekday_before(year, 5, 24, 0),# Victoria Day
        observed(date(year, 7, 1)),          # Canada Day
        _nth_weekday(year, 8, 0, 1),         # Civic Holiday
        _nth_weekday(year, 9, 0, 1),         # Labour Day
        observed(date(year, 9, 30)),         # Truth & Reconciliation
        _nth_weekday(year, 10, 0, 2),        # Thanksgiving
        observed(date(year, 11, 11)),        # Remembrance Day
        observed(date(year, 12, 25)),        # Christmas
        observed(date(year, 12, 26)),        # Boxing Day
    }
    # Good Friday: two days before Easter Sunday (Anonymous Gregorian algorithm).
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    lam = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * lam) // 451
    month = (h + lam - 7 * m + 114) // 31
    day = ((h + lam - 7 * m + 114) % 31) + 1
    holidays.add(date(year, month, day) - timedelta(days=2))  # Good Friday
    return holidays


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def build_dataset(year: int = DATASET_YEAR, force_download: bool = False) -> pd.DataFrame:
    """Assemble the modelling dataset: real delays + weather + event + target."""
    delays = load_ttc_records(year)
    weather = fetch_weather(year, force=force_download)
    holidays = ontario_holidays(year)

    delays["date"] = delays["timestamp"].dt.normalize()
    delays = delays.merge(weather, on="date", how="left")
    delays["temperature"] = delays["temperature"].fillna(delays["temperature"].median())
    delays["precipitation"] = delays["precipitation"].fillna(0.0)
    delays["weather_condition"] = delays["weather_condition"].fillna("cloudy")

    delays["hour"] = delays["timestamp"].dt.hour
    delays["day_of_week"] = delays["timestamp"].dt.day_of_week
    delays["month"] = delays["timestamp"].dt.month
    delays["is_weekend"] = (delays["day_of_week"] >= 5).astype(int)
    delays["is_peak_hour"] = delays["hour"].isin(PEAK_HOURS).astype(int)
    delays["event_type"] = np.where(
        delays["date"].dt.date.isin(holidays), "holiday", "none"
    )
    delays["delay_label"] = (delays["delay_minutes"] >= DELAY_THRESHOLD_MIN).astype(int)

    # Normalise categorical dtypes to plain strings for the OneHotEncoder and
    # guard against NaN tokens that the CSV round-trip would otherwise create.
    for col in CATEGORICAL_FEATURES:
        delays[col] = (
            delays[col].astype(str).str.strip()
            .replace({"": "unknown", "nan": "unknown", "None": "unknown"})
        )
    delays["route_id"] = delays["route_id"].fillna("unknown")

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    delays.to_csv(PROC_DIR / f"ttc_real_{year}.csv", index=False)
    return delays


def load_dataset(year: int = DATASET_YEAR) -> pd.DataFrame:
    """Load the cached processed dataset, building it on first use."""
    path = PROC_DIR / f"ttc_real_{year}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["timestamp"])
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype(str)
        return df
    return build_dataset(year)


if __name__ == "__main__":  # pragma: no cover - manual cache build
    df = build_dataset()
    print(f"Built real dataset: {len(df):,} records "
          f"({df['delay_label'].mean():.1%} delayed)")
    print(df[ALL_FEATURES + [TARGET]].head())