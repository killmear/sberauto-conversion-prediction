from __future__ import annotations

from typing import Any, Dict, Iterable, List
import pandas as pd

RAW_DROP_COLUMNS = {
    "session_id",
    "client_id",
    "device_model",
    "target",
    "hit_count",
    "unique_pages_count",
    "unique_event_actions_count",
}

CATEGORICAL_COLUMNS = [
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "utm_keyword",
    "device_category",
    "device_os",
    "device_brand",
    "device_screen_resolution",
    "device_browser",
    "geo_country",
    "geo_city",
]


def _parse_visit_date(df: pd.DataFrame) -> pd.DataFrame:
    if "visit_date" in df.columns:
        visit_date = pd.to_datetime(df["visit_date"], errors="coerce")
        df["visit_month"] = visit_date.dt.month.fillna(0).astype(int)
        df["visit_day_of_week"] = visit_date.dt.dayofweek.fillna(-1).astype(int)
        df = df.drop(columns=["visit_date"])
    return df


def _parse_visit_time(df: pd.DataFrame) -> pd.DataFrame:
    if "visit_time" in df.columns:
        # The training notebook used HH:MM:SS strings.
        visit_time = pd.to_datetime(df["visit_time"], format="%H:%M:%S", errors="coerce")
        # fallback for values that pandas can parse with a date attached
        missing = visit_time.isna()
        if missing.any():
            fallback = pd.to_datetime(df.loc[missing, "visit_time"], errors="coerce")
            visit_time.loc[missing] = fallback
        df["visit_hour"] = visit_time.dt.hour.fillna(-1).astype(int)
        df = df.drop(columns=["visit_time"])
    return df


def prepare_features(records: List[Dict[str, Any]] | Dict[str, Any], features: List[str]) -> pd.DataFrame:
    """
    Converts raw visit dictionaries or already encoded dictionaries to the exact
    feature matrix expected by the saved model.

    The training notebook used pandas.get_dummies(). This function recreates the
    same column names and then aligns them to the saved feature list.
    Unknown categorical values are mapped to '<column>_other' when that column
    exists in the trained feature space; otherwise they are ignored.
    """
    if isinstance(records, dict):
        records = [records]

    df = pd.DataFrame(records)

    # If the user sends already encoded columns, keep them; raw helper columns are dropped later.
    df = _parse_visit_date(df)
    df = _parse_visit_time(df)

    if "visit_number" in df.columns:
        df["visit_number"] = pd.to_numeric(df["visit_number"], errors="coerce").fillna(0).clip(upper=20)

    feature_set = set(features)
    encoded = pd.DataFrame(0, index=df.index, columns=features)

    # Numeric/engineered columns copied directly when present.
    for col in ["visit_number", "visit_month", "visit_day_of_week", "visit_hour"]:
        if col in df.columns and col in encoded.columns:
            encoded[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Already encoded columns copied directly.
    for col in df.columns:
        if col in feature_set:
            encoded[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Raw categorical columns converted into one-hot columns.
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        values = df[col].fillna("other").astype(str).replace({"unknown": "other"})
        for idx, value in values.items():
            candidate = f"{col}_{value}"
            if candidate in feature_set:
                encoded.at[idx, candidate] = 1
            else:
                other_candidate = f"{col}_other"
                if other_candidate in feature_set:
                    encoded.at[idx, other_candidate] = 1

    return encoded
