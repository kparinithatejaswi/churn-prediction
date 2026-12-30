"""Self-contained demo API for ecommerce churn analytics."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.cluster import KMeans
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.metrics import roc_curve as sklearn_roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


logger = logging.getLogger(__name__)
DEFAULT_DB = os.path.join(os.path.dirname(__file__), "churn_demo.sqlite3")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_ROWS = 10_000
MIN_TRAINING_LABELS = 10
ANN_ARTIFACT_VERSION = 2
CORE_FIELDS = {
    "tenure_months",
    "monthly_spend",
    "total_orders",
    "days_since_last_purchase",
    "support_tickets",
}
RATE_FEATURES = ("cart_abandonment_rate", "return_rate", "email_open_rate", "discount_usage_rate")
COUNT_FEATURES = ("website_visits_30d", "loyalty_points")
ADDITIONAL_FEATURES = (
    "average_order_value", "purchase_frequency", *RATE_FEATURES, *COUNT_FEATURES,
    "satisfaction_score",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    gender TEXT NOT NULL,
    region TEXT NOT NULL,
    tenure_months REAL NOT NULL,
    monthly_spend REAL NOT NULL,
    total_orders INTEGER NOT NULL,
    days_since_last_purchase REAL NOT NULL,
    support_tickets INTEGER NOT NULL,
    payment_method TEXT NOT NULL,
    subscription_type TEXT NOT NULL,
    average_order_value REAL NOT NULL DEFAULT 0,
    purchase_frequency REAL NOT NULL DEFAULT 0,
    cart_abandonment_rate REAL NOT NULL DEFAULT 0,
    return_rate REAL NOT NULL DEFAULT 0,
    website_visits_30d INTEGER NOT NULL DEFAULT 0,
    email_open_rate REAL NOT NULL DEFAULT 0,
    loyalty_points INTEGER NOT NULL DEFAULT 0,
    satisfaction_score REAL NOT NULL DEFAULT 3,
    discount_usage_rate REAL NOT NULL DEFAULT 0,
    churned INTEGER NOT NULL CHECK (churned IN (0, 1)),
    churn_label_present INTEGER NOT NULL DEFAULT 0 CHECK (churn_label_present IN (0, 1)),
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_customers_churned ON customers(churned);
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_registry (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_snapshots (
    dataset_id TEXT PRIMARY KEY,
    customers_json TEXT NOT NULL,
    statuses_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retention_recommendation_status (
    customer_id TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'in_progress', 'completed', 'dismissed')),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (customer_id, action)
);
"""

FIELD_ALIASES = {
    "customer_id": {"customer_id", "customerid", "id", "client_id"},
    "name": {"name", "customer_name", "fullname"},
    "age": {"age", "customer_age"},
    "gender": {"gender", "sex"},
    "region": {"region", "country", "location", "city"},
    "tenure_months": {"tenure_months", "tenure", "months_as_customer", "customer_tenure"},
    "monthly_spend": {"monthly_spend", "monthlycharges", "monthly_charges", "spend", "monthly_revenue"},
    "total_orders": {"total_orders", "orders", "order_count", "number_of_orders"},
    "days_since_last_purchase": {
        "days_since_last_purchase", "days_since_last_order", "recency", "recency_days", "inactive_days",
    },
    "support_tickets": {"support_tickets", "tickets", "num_support_tickets", "complaints"},
    "payment_method": {"payment_method", "payment"},
    "subscription_type": {"subscription_type", "plan", "membership"},
    "average_order_value": {"average_order_value", "avg_order_value", "aov"},
    "purchase_frequency": {"purchase_frequency", "orders_per_month", "purchase_frequency_monthly"},
    "cart_abandonment_rate": {"cart_abandonment_rate", "cart_abandonment", "abandoned_cart_rate"},
    "return_rate": {"return_rate", "product_return_rate"},
    "website_visits_30d": {"website_visits_30d", "website_visits", "visits_last_30_days"},
    "email_open_rate": {"email_open_rate", "email_engagement_rate"},
    "loyalty_points": {"loyalty_points", "points_balance"},
    "satisfaction_score": {"satisfaction_score", "customer_satisfaction", "csat"},
    "discount_usage_rate": {"discount_usage_rate", "discount_rate", "promotion_usage_rate"},
    "churned": {"churned", "churn", "exited", "is_churned", "target"},
}
NUMERIC_FEATURES = (
    "tenure_months", "monthly_spend", "total_orders", "days_since_last_purchase", "support_tickets",
    *ADDITIONAL_FEATURES,
)
BEHAVIORAL_SEGMENT_FEATURES = NUMERIC_FEATURES
# The model feature allowlist is intentionally limited to behavioral/ecommerce
# fields; identity and demographic columns remain available only for display.
CATEGORICAL_FEATURES = ("payment_method", "subscription_type")
DEFAULT_FEATURE_FIELDS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
DEFAULT_TRAINING_CONFIG = {
    "test_size": 0.25,
    "max_epochs": 200,
    "patience": 15,
    "feature_fields": DEFAULT_FEATURE_FIELDS,
}
_MODEL_CONFIG = dict(DEFAULT_TRAINING_CONFIG)


class CustomerCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1, max_length=100)
    name: str = Field(default="New customer", min_length=1, max_length=200)
    age: int = Field(default=0, ge=0, strict=True)
    gender: str = Field(default="Unknown", min_length=1, max_length=50)
    region: str = Field(default="Unknown", min_length=1, max_length=100)
    tenure_months: float = Field(default=0, ge=0, allow_inf_nan=False, strict=True)
    monthly_spend: float = Field(default=0, ge=0, allow_inf_nan=False, strict=True)
    total_orders: int = Field(default=0, ge=0, strict=True)
    days_since_last_purchase: float = Field(default=0, ge=0, allow_inf_nan=False, strict=True)
    support_tickets: int = Field(default=0, ge=0, strict=True)
    payment_method: str = Field(default="Unknown", min_length=1, max_length=100)
    subscription_type: str = Field(default="Unknown", min_length=1, max_length=100)
    average_order_value: float = Field(default=0, ge=0, allow_inf_nan=False, strict=True)
    purchase_frequency: float = Field(default=0, ge=0, allow_inf_nan=False, strict=True)
    cart_abandonment_rate: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    return_rate: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    website_visits_30d: int = Field(default=0, ge=0, strict=True)
    email_open_rate: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    loyalty_points: int = Field(default=0, ge=0, strict=True)
    satisfaction_score: float = Field(default=3, ge=0, le=5, allow_inf_nan=False, strict=True)
    discount_usage_rate: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    churned: int = Field(default=0, ge=0, le=1, strict=True)

    @field_validator("*", mode="before")
    @classmethod
    def trim_and_reject_blank_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("Text fields must not be empty")
        return value


class CustomerChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=200)
    age: int | None = Field(default=None, ge=0, strict=True)
    gender: str | None = Field(default=None, min_length=1, max_length=50)
    region: str | None = Field(default=None, min_length=1, max_length=100)
    tenure_months: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    monthly_spend: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    total_orders: int | None = Field(default=None, ge=0, strict=True)
    days_since_last_purchase: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    support_tickets: int | None = Field(default=None, ge=0, strict=True)
    payment_method: str | None = Field(default=None, min_length=1, max_length=100)
    subscription_type: str | None = Field(default=None, min_length=1, max_length=100)
    average_order_value: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    purchase_frequency: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    cart_abandonment_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    return_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    website_visits_30d: int | None = Field(default=None, ge=0, strict=True)
    email_open_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    loyalty_points: int | None = Field(default=None, ge=0, strict=True)
    satisfaction_score: float | None = Field(default=None, ge=0, le=5, allow_inf_nan=False, strict=True)
    discount_usage_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)

    @field_validator("*", mode="before")
    @classmethod
    def validate_changes(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("Updated values must not be null")
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("Text fields must not be empty")
        return value


class CustomerUpdate(CustomerChanges):
    churned: int | None = Field(default=None, ge=0, le=1, strict=True)

    @field_validator("churned", mode="before")
    @classmethod
    def validate_churned(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("Updated values must not be null")
        return value


class RecommendationStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1, max_length=200)
    status: str = Field(pattern="^(pending|in_progress|completed|dismissed)$")

    @field_validator("action", mode="before")
    @classmethod
    def trim_action(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("Action must not be empty")
        return value


class TrainingConfigUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_size: float = Field(default=0.25, gt=0.1, le=0.4, allow_inf_nan=False)
    max_epochs: int = Field(default=200, ge=20, le=500, strict=True)
    patience: int = Field(default=15, ge=2, le=50, strict=True)
    feature_fields: list[str] = Field(default_factory=lambda: DEFAULT_FEATURE_FIELDS.copy(), min_length=3)

    @field_validator("feature_fields")
    @classmethod
    def validate_feature_fields(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Feature fields must not contain duplicates")
        allowed = set(DEFAULT_FEATURE_FIELDS)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unsupported ANN feature fields: {', '.join(sorted(unknown))}")
        return values


class RiskThresholdUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    low_max: float = Field(ge=0, le=1, allow_inf_nan=False)
    high_min: float = Field(ge=0, le=1, allow_inf_nan=False)

    @field_validator("high_min")
    @classmethod
    def require_ordered_thresholds(cls, value: float, info: Any) -> float:
        low_max = info.data.get("low_max")
        if low_max is not None and low_max >= value:
            raise ValueError("low_max must be lower than high_min")
        return value


class DatasetActivation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=100)
    confirm_replace: bool = False


class ExplainabilityQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=500)


_MODEL_STATE: dict[str, Any] = {
    "estimator": None,
    "trained": False,
    "status": "untrained",
    "unavailable_reason": "Model has not been initialized.",
    "training_at": None,
    "metrics": {},
}
_RISK_THRESHOLDS = {"low_max": 0.4, "high_min": 0.7}
SAMPLE_DATASETS = (
    {"dataset_id": "sample_ecommerce_500", "name": "E-commerce Core (500)", "record_count": 500, "seed": 41},
    {"dataset_id": "sample_subscription_750", "name": "Subscription Retail (750)", "record_count": 750, "seed": 73},
    {"dataset_id": "sample_marketplace_1000", "name": "Marketplace Engagement (1,000)", "record_count": 1000, "seed": 109},
)


def _db_path() -> str:
    return os.environ.get("CHURN_DB_PATH", DEFAULT_DB)


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_db_path(), timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _demo_customers() -> list[dict[str, Any]]:
    """Generate a stable, varied demo cohort without external data or model assets."""
    first_names = ["Avery", "Jordan", "Taylor", "Morgan", "Riley", "Casey", "Quinn", "Cameron"]
    last_names = ["Patel", "Kim", "Garcia", "Brown", "Singh", "Chen", "Wilson", "Lopez"]
    regions = ["North", "South", "East", "West", "Central"]
    rows = []
    for i in range(1, 201):
        tenure = 1 + (i * 7) % 48
        spend = round(24 + (i * 17 % 180) + (i % 5) * 2.5, 2)
        orders = 1 + (i * 3) % 35
        recency = 3 + (i * 11) % 115
        tickets = (i * 5) % 7
        churned = int(
            (recency > 75 and tenure < 24)
            or (tickets >= 5 and recency > 40)
            or (tenure < 6 and orders < 5 and recency > 28)
        )
        rows.append({
            "customer_id": f"CUST-{i:04d}",
            "name": f"{first_names[i % len(first_names)]} {last_names[(i // 3) % len(last_names)]}",
            "age": 20 + (i * 13) % 55,
            "gender": ["Female", "Male", "Non-binary"][i % 3],
            "region": regions[i % len(regions)],
            "tenure_months": tenure,
            "monthly_spend": spend,
            "total_orders": orders,
            "days_since_last_purchase": recency,
            "support_tickets": tickets,
            "payment_method": ["Card", "PayPal", "Wallet"][i % 3],
            "subscription_type": ["Basic", "Plus", "Premium"][i % 3],
            "average_order_value": round(spend * 12 / max(orders, 1), 2),
            "purchase_frequency": round(orders / max(tenure, 1), 2),
            "cart_abandonment_rate": round(((i * 7) % 70) / 100, 2),
            "return_rate": round(((i * 3) % 30) / 100, 2),
            "website_visits_30d": 2 + (i * 5) % 60,
            "email_open_rate": round(((i * 11) % 90) / 100, 2),
            "loyalty_points": (i * 37) % 2400,
            "satisfaction_score": round(2.2 + ((i * 7) % 28) / 10, 1),
            "discount_usage_rate": round(((i * 13) % 80) / 100, 2),
            "churned": churned,
        })
    return rows


def _snapshot_current_dataset(connection: sqlite3.Connection, dataset_id: str) -> None:
    customers = [
        dict(row) for row in connection.execute(
            "SELECT * FROM customers ORDER BY customer_id",
        ).fetchall()
    ]
    statuses = [
        dict(row) for row in connection.execute(
            "SELECT * FROM retention_recommendation_status ORDER BY customer_id, action",
        ).fetchall()
    ]
    now = datetime.now(timezone.utc).isoformat()
    connection.execute(
        """INSERT INTO dataset_snapshots (dataset_id,customers_json,statuses_json,updated_at)
           VALUES (?,?,?,?)
           ON CONFLICT(dataset_id) DO UPDATE SET
           customers_json=excluded.customers_json,
           statuses_json=excluded.statuses_json, updated_at=excluded.updated_at""",
        (dataset_id, json.dumps(customers), json.dumps(statuses), now),
    )
    connection.execute(
        """UPDATE dataset_registry SET updated_at = ? WHERE dataset_id = ?""",
        (now, dataset_id),
    )


def _initialize() -> None:
    with _connect() as connection:
        connection.executescript(SCHEMA)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(customers)")}
        if "churn_label_present" not in columns:
            connection.execute(
                "ALTER TABLE customers ADD COLUMN churn_label_present INTEGER NOT NULL DEFAULT 0"
            )
            # Rows from the original generated cohort have known synthetic labels.
            connection.execute(
                "UPDATE customers SET churn_label_present = 1 WHERE customer_id LIKE 'CUST-%'"
            )
        migrations = {
            "average_order_value": "REAL NOT NULL DEFAULT 0",
            "purchase_frequency": "REAL NOT NULL DEFAULT 0",
            "cart_abandonment_rate": "REAL NOT NULL DEFAULT 0",
            "return_rate": "REAL NOT NULL DEFAULT 0",
            "website_visits_30d": "INTEGER NOT NULL DEFAULT 0",
            "email_open_rate": "REAL NOT NULL DEFAULT 0",
            "loyalty_points": "INTEGER NOT NULL DEFAULT 0",
            "satisfaction_score": "REAL NOT NULL DEFAULT 3",
            "discount_usage_rate": "REAL NOT NULL DEFAULT 0",
        }
        for field, column_type in migrations.items():
            if field not in columns:
                connection.execute(f"ALTER TABLE customers ADD COLUMN {field} {column_type}")
        connection.execute(
            """INSERT OR IGNORE INTO dataset_registry
               (dataset_id,name,source,created_at,updated_at)
               VALUES ('dataset_default','Current workspace data','local',?,?)""",
            (datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
        )
        connection.execute(
            "INSERT OR IGNORE INTO app_settings (key,value) VALUES ('active_dataset','dataset_default')",
        )
        connection.execute(
            "INSERT OR IGNORE INTO app_settings (key,value) VALUES ('risk_low_max','0.4')",
        )
        connection.execute(
            "INSERT OR IGNORE INTO app_settings (key,value) VALUES ('risk_high_min','0.7')",
        )
        connection.execute(
            "INSERT OR IGNORE INTO app_settings (key,value) VALUES ('ann_training_config',?)",
            (json.dumps(DEFAULT_TRAINING_CONFIG),),
        )
        active_id = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'active_dataset'",
        ).fetchone()["value"]
        connection.execute(
            """INSERT OR IGNORE INTO dataset_registry
               (dataset_id,name,source,created_at,updated_at)
               VALUES (?, 'Restored dataset', 'restored', ?, ?)""",
            (active_id, datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
        )
        count = connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if count == 0:
            now = datetime.now(timezone.utc).isoformat()
            connection.executemany(
                """INSERT INTO customers
                   (customer_id,name,age,gender,region,tenure_months,monthly_spend,total_orders,
                   days_since_last_purchase,support_tickets,payment_method,subscription_type,
                   average_order_value,purchase_frequency,cart_abandonment_rate,return_rate,
                   website_visits_30d,email_open_rate,loyalty_points,satisfaction_score,
                   discount_usage_rate,churned,
                    churn_label_present,updated_at)
                   VALUES (:customer_id,:name,:age,:gender,:region,:tenure_months,:monthly_spend,:total_orders,
                   :days_since_last_purchase,:support_tickets,:payment_method,:subscription_type,
                   :average_order_value,:purchase_frequency,:cart_abandonment_rate,:return_rate,
                   :website_visits_30d,:email_open_rate,:loyalty_points,:satisfaction_score,
                   :discount_usage_rate,:churned,1,:updated_at)""",
                [dict(row, updated_at=now) for row in _demo_customers()],
            )
        _snapshot_current_dataset(connection, active_id)
        settings = {
            row["key"]: row["value"] for row in connection.execute(
                "SELECT key,value FROM app_settings WHERE key IN ('risk_low_max','risk_high_min')",
            ).fetchall()
        }
        _RISK_THRESHOLDS.update({
            "low_max": float(settings["risk_low_max"]),
            "high_min": float(settings["risk_high_min"]),
        })
        training_config_row = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'ann_training_config'",
        ).fetchone()
        stored_config = json.loads(training_config_row["value"])
        _MODEL_CONFIG.clear()
        _MODEL_CONFIG.update(TrainingConfigUpdate(**stored_config).model_dump())
    _refresh_model()


def _risk_level(score: float | None) -> str:
    if score is None:
        return "unavailable"
    if score >= _RISK_THRESHOLDS["high_min"]:
        return "high"
    return "medium" if score >= _RISK_THRESHOLDS["low_max"] else "low"


def _feature_row(
    customer: dict[str, Any],
    feature_fields: list[str] | None = None,
) -> dict[str, Any]:
    selected_fields = set(feature_fields or DEFAULT_FEATURE_FIELDS)
    features: dict[str, Any] = {}
    for field in NUMERIC_FEATURES:
        if field not in selected_fields:
            continue
        try:
            value = float(customer.get(field, 0) or 0)
            features[field] = value if math.isfinite(value) else 0.0
        except (TypeError, ValueError):
            features[field] = 0.0
    for field in CATEGORICAL_FEATURES:
        if field not in selected_fields:
            continue
        value = customer.get(field)
        features[field] = str(value).strip() if value is not None and str(value).strip() else "Unknown"
    return features


def _predict_probabilities(customers: list[dict[str, Any]]) -> list[float | None]:
    if not customers:
        return []
    estimator = _MODEL_STATE.get("estimator")
    if estimator is None:
        return [None for _ in customers]
    classifier_classes = list(estimator.named_steps["classifier"].classes_)
    positive_index = classifier_classes.index(1)
    probabilities = estimator.predict_proba([
        _feature_row(customer, _MODEL_STATE["feature_fields"]) for customer in customers
    ])
    return [round(float(probability[positive_index]), 4) for probability in probabilities]


def _row_dict(row: sqlite3.Row | dict[str, Any], probability: float | None = None) -> dict[str, Any]:
    result = dict(row)
    label_present = bool(result.get("churn_label_present", 1))
    result["churn_label_present"] = label_present
    if not label_present:
        result["churned"] = None
    result["churn_probability"] = (
        probability if probability is not None else _predict_probabilities([result])[0]
    )
    result["risk"] = _risk_level(result["churn_probability"])
    result["prediction_method"] = "ann" if _MODEL_STATE.get("trained") else None
    return result


def _all_customers() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM customers ORDER BY customer_id").fetchall()
    records = [dict(row) for row in rows]
    probabilities = _predict_probabilities(records)
    return [_row_dict(record, probability) for record, probability in zip(records, probabilities)]


def _model_artifact_path() -> str:
    if os.path.abspath(_db_path()) == os.path.abspath(DEFAULT_DB):
        return os.path.join(os.path.dirname(__file__), "saved_models", "ann", "ann_pipeline.joblib")
    return f"{os.path.abspath(_db_path())}.ann.joblib"


def _model_fingerprint(records: list[dict[str, Any]]) -> str:
    payload = {
        "artifact_version": ANN_ARTIFACT_VERSION,
        "records": records,
        "training_config": _MODEL_CONFIG,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _initial_model_status(records: list[dict[str, Any]], reason: str) -> dict[str, Any]:
    labels = [int(record["churned"]) for record in records]
    return {
        "estimator": None,
        "trained": False,
        "status": "untrained",
        "unavailable_reason": reason,
        "training_at": None,
        "metrics": {},
        "training_history": [],
        "model_architecture": [],
        "training_config": dict(_MODEL_CONFIG),
        "labeled_count": len(records),
        "feature_fields": list(_MODEL_CONFIG["feature_fields"]),
        "class_distribution": {
            "active": labels.count(0),
            "churned": labels.count(1),
        },
        "train_count": 0,
        "validation_count": 0,
        "test_count": 0,
        "best_epoch": None,
    }


def _restore_saved_model(fingerprint: str) -> dict[str, Any] | None:
    path = _model_artifact_path()
    if not os.path.exists(path):
        return None
    try:
        artifact = joblib.load(path)
    except (OSError, EOFError, ValueError, KeyError, AttributeError, ImportError):
        logger.exception("Could not load persisted ANN artifact at %s; retraining it.", path)
        return None
    if not isinstance(artifact, dict) or not {"fingerprint", "estimator", "state"} <= artifact.keys():
        logger.error("Persisted ANN artifact at %s has an invalid structure; retraining it.", path)
        return None
    if not isinstance(artifact["state"], dict):
        logger.error("Persisted ANN artifact at %s has invalid training metadata; retraining it.", path)
        return None
    if artifact["fingerprint"] != fingerprint:
        return None
    restored = dict(artifact["state"])
    restored["estimator"] = artifact["estimator"]
    restored["status"] = "trained"
    restored["trained"] = True
    restored["unavailable_reason"] = None
    restored["artifact_reused"] = True
    return restored


def _refresh_model(force: bool = False) -> None:
    with _connect() as connection:
        records = [
            dict(row) for row in connection.execute(
                "SELECT * FROM customers WHERE churn_label_present = 1 ORDER BY customer_id",
            ).fetchall()
        ]
    labels = [int(record["churned"]) for record in records]
    class_counts = {label: labels.count(label) for label in set(labels)}
    fingerprint = _model_fingerprint(records)
    if (
        not force
        and len(records) >= MIN_TRAINING_LABELS
        and len(class_counts) == 2
        and min(class_counts.values()) >= 2
    ):
        restored = _restore_saved_model(fingerprint)
        if restored is not None:
            _MODEL_STATE.clear()
            _MODEL_STATE.update(restored)
            return

    if len(records) < MIN_TRAINING_LABELS:
        reason = (
            f"At least {MIN_TRAINING_LABELS} explicitly labeled customers are required; "
            f"found {len(records)}."
        )
    elif len(class_counts) < 2:
        reason = "Training requires labeled examples from both churn classes."
    elif min(class_counts.values()) < 2:
        reason = "Training requires at least two labeled examples in each churn class."
    else:
        reason = None
    if reason:
        _MODEL_STATE.clear()
        _MODEL_STATE.update(_initial_model_status(records, reason))
        return

    feature_fields = list(_MODEL_CONFIG["feature_fields"])
    rows = [_feature_row(record, feature_fields) for record in records]
    test_size = float(_MODEL_CONFIG["test_size"])
    try:
        x_train_validation, x_test, y_train_validation, y_test = train_test_split(
            rows, labels, test_size=test_size, random_state=42, stratify=labels,
        )
        x_train, x_validation, y_train, y_validation = train_test_split(
            x_train_validation,
            y_train_validation,
            test_size=0.2,
            random_state=42,
            stratify=y_train_validation,
        )
    except ValueError as exc:
        reason = f"Training could not create stratified train, validation, and test splits: {exc}"
        _MODEL_STATE.clear()
        _MODEL_STATE.update(_initial_model_status(records, reason))
        return

    vectorizer = DictVectorizer(sparse=False)
    train_encoded = vectorizer.fit_transform(x_train)
    validation_encoded = vectorizer.transform(x_validation)
    test_encoded = vectorizer.transform(x_test)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_encoded)
    validation_scaled = scaler.transform(validation_encoded)
    test_scaled = scaler.transform(test_encoded)

    class_indices = {0: [], 1: []}
    for index, label in enumerate(y_train):
        class_indices[label].append(index)
    target_class_count = max(map(len, class_indices.values()))
    balanced_indices = []
    rng = random.Random(42)
    for label, indices in class_indices.items():
        balanced_indices.extend(indices)
        balanced_indices.extend(
            rng.choices(indices, k=target_class_count - len(indices)),
        )
    rng.shuffle(balanced_indices)
    balanced_x = train_scaled[balanced_indices]
    balanced_y = [y_train[index] for index in balanced_indices]

    classifier = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=1,
        random_state=42,
        shuffle=True,
        early_stopping=False,
        tol=0,
    )
    history = []
    best_loss = math.inf
    best_weights = None
    best_epoch = 0
    epochs_without_improvement = 0
    training_started = time.perf_counter()
    for epoch in range(int(_MODEL_CONFIG["max_epochs"])):
        classifier.partial_fit(
            balanced_x,
            balanced_y,
            classes=[0, 1] if epoch == 0 else None,
        )
        train_probabilities = classifier.predict_proba(train_scaled)[:, 1]
        validation_probabilities = classifier.predict_proba(validation_scaled)[:, 1]
        train_predictions = (train_probabilities >= 0.5).astype(int).tolist()
        validation_predictions = (validation_probabilities >= 0.5).astype(int).tolist()
        validation_loss = float(sklearn_log_loss(y_validation, validation_probabilities, labels=[0, 1]))
        history.append({
            "epoch": epoch + 1,
            "training_loss": round(float(sklearn_log_loss(y_train, train_probabilities, labels=[0, 1])), 6),
            "validation_loss": round(validation_loss, 6),
            "training_accuracy": round(sum(a == b for a, b in zip(y_train, train_predictions)) / len(y_train), 4),
            "validation_accuracy": round(sum(a == b for a, b in zip(y_validation, validation_predictions)) / len(y_validation), 4),
        })
        if validation_loss < best_loss - 0.0001:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_weights = (
                [weights.copy() for weights in classifier.coefs_],
                [biases.copy() for biases in classifier.intercepts_],
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= int(_MODEL_CONFIG["patience"]):
            break
    if best_weights is None:
        raise RuntimeError("ANN training completed without a valid validation checkpoint.")
    training_time_ms = (time.perf_counter() - training_started) * 1000
    classifier.coefs_, classifier.intercepts_ = best_weights
    pipeline = Pipeline([
        ("features", vectorizer),
        ("scaler", scaler),
        ("classifier", classifier),
    ])

    prediction_started = time.perf_counter()
    test_probabilities = classifier.predict_proba(test_scaled)[:, 1].tolist()
    prediction_time_ms = (time.perf_counter() - prediction_started) * 1000
    test_predictions = [int(probability >= 0.5) for probability in test_probabilities]
    metrics = _classification_metrics(y_test, test_predictions)
    metrics.update({
        "roc_auc": _roc_auc(y_test, test_probabilities),
        "roc_curve": _roc_curve_data(y_test, test_probabilities),
        "training_time_ms": round(training_time_ms, 3),
        "prediction_time_ms": round(prediction_time_ms, 3),
        "log_loss": round(float(sklearn_log_loss(y_test, test_probabilities, labels=[0, 1])), 5),
        "evaluated_samples": len(y_test),
    })
    architecture = [
        {"layer": "Input", "units": len(vectorizer.feature_names_), "activation": "scaled features"},
        {"layer": "Dense hidden 1", "units": 32, "activation": "ReLU"},
        {"layer": "Dense hidden 2", "units": 16, "activation": "ReLU"},
        {"layer": "Output", "units": 1, "activation": "Sigmoid"},
    ]
    state = {
        "trained": True,
        "status": "trained",
        "unavailable_reason": None,
        "training_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {"ann": metrics},
        "training_history": history,
        "model_architecture": architecture,
        "training_config": dict(_MODEL_CONFIG),
        "labeled_count": len(records),
        "feature_fields": feature_fields,
        "class_distribution": {"active": labels.count(0), "churned": labels.count(1)},
        "train_count": len(y_train),
        "validation_count": len(y_validation),
        "test_count": len(y_test),
        "best_epoch": best_epoch,
        "artifact_reused": False,
    }
    _MODEL_STATE.clear()
    _MODEL_STATE.update(state)
    _MODEL_STATE["estimator"] = pipeline
    artifact_path = _model_artifact_path()
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    temporary_path = f"{artifact_path}.tmp"
    try:
        joblib.dump({
            "fingerprint": fingerprint,
            "estimator": pipeline,
            "state": state,
        }, temporary_path, compress=3)
        os.replace(temporary_path, artifact_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _classification_metrics(actual: list[int], predicted: list[int]) -> dict[str, Any]:
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    total = max(len(actual), 1)
    return {
        "accuracy": round((tp + tn) / total, 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
    }


def _roc_auc(actual: list[int], scores: list[float]) -> float | None:
    positives = [score for label, score in zip(actual, scores) if label == 1]
    negatives = [score for label, score in zip(actual, scores) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum(1 if positive > negative else 0.5 if positive == negative else 0
               for positive in positives for negative in negatives)
    return round(wins / (len(positives) * len(negatives)), 4)


def _roc_curve_data(actual: list[int], scores: list[float]) -> dict[str, list[Any]] | None:
    if not actual or len(set(actual)) < 2:
        return None
    false_positive, true_positive, thresholds = sklearn_roc_curve(actual, scores)
    return {
        "false_positive_rate": [round(float(value), 5) for value in false_positive],
        "true_positive_rate": [round(float(value), 5) for value in true_positive],
        "thresholds": [
            round(float(value), 5) if math.isfinite(float(value)) else None
            for value in thresholds
        ],
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    _initialize()
    yield


app = FastAPI(
    title="Ecommerce Churn Prediction API",
    description="E-commerce churn analytics using a persistent artificial neural network.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    with _connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        active = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'active_dataset'",
        ).fetchone()
    return {
        "status": "ok",
        "service": "ecommerce-churn-api",
        "customer_count": count,
        "active_dataset": active["value"] if active else "dataset_default",
    }


@app.get("/api/risk-thresholds")
def get_risk_thresholds() -> dict[str, float]:
    return dict(_RISK_THRESHOLDS)


@app.put("/api/risk-thresholds")
def set_risk_thresholds(payload: RiskThresholdUpdate) -> dict[str, float]:
    updated = {"low_max": payload.low_max, "high_min": payload.high_min}
    with _connect() as connection:
        connection.executemany(
            """INSERT INTO app_settings (key,value) VALUES (?,?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            [
                ("risk_low_max", str(payload.low_max)),
                ("risk_high_min", str(payload.high_min)),
            ],
        )
    _RISK_THRESHOLDS.update(updated)
    return dict(updated)


def _sample_customers(sample_id: str) -> list[dict[str, Any]]:
    sample = next((item for item in SAMPLE_DATASETS if item["dataset_id"] == sample_id), None)
    if sample is None:
        raise HTTPException(status_code=404, detail="Sample dataset was not found")
    rng = random.Random(sample["seed"])
    rows = []
    regions = ("North", "South", "East", "West", "Central")
    plans = ("Basic", "Plus", "Premium")
    payments = ("Card", "UPI", "Wallet", "Net banking")
    for index in range(1, sample["record_count"] + 1):
        tenure = rng.randint(1, 60)
        orders = rng.randint(1, 60)
        recency = rng.randint(1, 150)
        tickets = rng.randint(0, 8)
        abandonment = round(rng.random(), 3)
        satisfaction = round(rng.uniform(1, 5), 1)
        churned = int(
            (recency > 85 and tenure < 30)
            or (tickets >= 5 and satisfaction < 3.4)
            or (abandonment > 0.72 and orders < 18)
        )
        spend = round(rng.uniform(450, 18000), 2)
        rows.append({
            "customer_id": f"{sample_id.upper()}-{index:05d}",
            "name": f"Sample Customer {index:04d}",
            "age": rng.randint(18, 75),
            "gender": rng.choice(("Female", "Male", "Non-binary", "Unknown")),
            "region": rng.choice(regions),
            "tenure_months": tenure,
            "monthly_spend": spend,
            "total_orders": orders,
            "days_since_last_purchase": recency,
            "support_tickets": tickets,
            "payment_method": rng.choice(payments),
            "subscription_type": rng.choice(plans),
            "average_order_value": round(spend * 12 / max(orders, 1), 2),
            "purchase_frequency": round(orders / max(tenure, 1), 2),
            "cart_abandonment_rate": abandonment,
            "return_rate": round(rng.random() * 0.35, 3),
            "website_visits_30d": rng.randint(1, 100),
            "email_open_rate": round(rng.random(), 3),
            "loyalty_points": rng.randint(0, 5000),
            "satisfaction_score": satisfaction,
            "discount_usage_rate": round(rng.random(), 3),
            "churned": churned,
            "churn_label_present": 1,
        })
    return rows


def _dataset_count(dataset_id: str, connection: sqlite3.Connection) -> int:
    active = connection.execute(
        "SELECT value FROM app_settings WHERE key = 'active_dataset'",
    ).fetchone()
    if active and active["value"] == dataset_id:
        return int(connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
    snapshot = connection.execute(
        "SELECT customers_json FROM dataset_snapshots WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()
    return len(json.loads(snapshot["customers_json"])) if snapshot else 0


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    with _connect() as connection:
        active_row = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'active_dataset'",
        ).fetchone()
        active_id = active_row["value"] if active_row else "dataset_default"
        registered = connection.execute(
            "SELECT dataset_id,name,source,created_at,updated_at FROM dataset_registry ORDER BY created_at",
        ).fetchall()
        datasets = [
            {
                **dict(row),
                "record_count": _dataset_count(row["dataset_id"], connection),
                "active": row["dataset_id"] == active_id,
                "synthetic": row["source"] == "sample",
            }
            for row in registered
        ]
    known = {item["dataset_id"] for item in datasets}
    datasets.extend({
        **sample,
        "source": "sample",
        "created_at": None,
        "updated_at": None,
        "active": False,
        "synthetic": True,
        "loaded": False,
    } for sample in SAMPLE_DATASETS if sample["dataset_id"] not in known)
    return {"active_dataset": active_id, "datasets": datasets}


@app.get("/api/datasets/samples/{sample_id}/download")
def download_sample_dataset(sample_id: str) -> StreamingResponse:
    rows = _sample_customers(sample_id)
    fields = [
        "customer_id", "name", "age", "gender", "region", "tenure_months", "monthly_spend",
        "total_orders", "days_since_last_purchase", "support_tickets", "payment_method",
        "subscription_type", *ADDITIONAL_FEATURES, "churned",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: row.get(field) for field in fields} for row in rows)
    stream.seek(0)
    return StreamingResponse(
        iter([stream.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{sample_id}.csv"'},
    )


@app.post("/api/datasets/activate")
def activate_dataset(payload: DatasetActivation) -> dict[str, Any]:
    if not payload.confirm_replace:
        raise HTTPException(
            status_code=400,
            detail="Confirm dataset switching to save the current dataset and activate another one.",
        )
    sample = next(
        (item for item in SAMPLE_DATASETS if item["dataset_id"] == payload.dataset_id),
        None,
    )
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        active_row = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'active_dataset'",
        ).fetchone()
        current_id = active_row["value"] if active_row else "dataset_default"
        target = connection.execute(
            "SELECT dataset_id,name,source FROM dataset_registry WHERE dataset_id = ?",
            (payload.dataset_id,),
        ).fetchone()
        if payload.dataset_id == current_id:
            return {"active_dataset": current_id, "customer_count": _dataset_count(current_id, connection)}
        if target is None and sample is None:
            raise HTTPException(status_code=404, detail="Dataset was not found")

        _snapshot_current_dataset(connection, current_id)
        if target is None and sample is not None:
            sample_rows = [
                dict(row, updated_at=now) for row in _sample_customers(payload.dataset_id)
            ]
            connection.execute(
                """INSERT INTO dataset_registry
                   (dataset_id,name,source,created_at,updated_at) VALUES (?,?,?,?,?)""",
                (sample["dataset_id"], sample["name"], "sample", now, now),
            )
            connection.execute(
                "INSERT INTO dataset_snapshots (dataset_id,customers_json,statuses_json,updated_at) VALUES (?,?,?,?)",
                (payload.dataset_id, json.dumps(sample_rows), "[]", now),
            )
        snapshot = connection.execute(
            "SELECT customers_json,statuses_json FROM dataset_snapshots WHERE dataset_id = ?",
            (payload.dataset_id,),
        ).fetchone()
        if snapshot is None:
            raise HTTPException(status_code=409, detail="Dataset snapshot is not available")
        customer_rows = json.loads(snapshot["customers_json"])
        status_rows = json.loads(snapshot["statuses_json"])
        connection.execute("DELETE FROM retention_recommendation_status")
        connection.execute("DELETE FROM customers")
        customer_fields = [
            "customer_id", "name", "age", "gender", "region", "tenure_months", "monthly_spend",
            "total_orders", "days_since_last_purchase", "support_tickets", "payment_method",
            "subscription_type", *ADDITIONAL_FEATURES, "churned", "churn_label_present", "updated_at",
        ]
        placeholders = ",".join("?" for _ in customer_fields)
        connection.executemany(
            f"INSERT INTO customers ({','.join(customer_fields)}) VALUES ({placeholders})",
            [
                tuple(row.get(field, 3 if field == "satisfaction_score" else 0) for field in customer_fields)
                for row in customer_rows
            ],
        )
        if status_rows:
            connection.executemany(
                """INSERT INTO retention_recommendation_status
                   (customer_id,action,status,updated_at) VALUES (:customer_id,:action,:status,:updated_at)""",
                status_rows,
            )
        connection.execute(
            """INSERT INTO app_settings (key,value) VALUES ('active_dataset',?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            (payload.dataset_id,),
        )
        connection.execute(
            "UPDATE dataset_registry SET updated_at = ? WHERE dataset_id = ?",
            (now, payload.dataset_id),
        )
        count = len(customer_rows)
    _refresh_model()
    return {"active_dataset": payload.dataset_id, "customer_count": count}


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    customers = _all_customers()
    total = len(customers)
    labeled_customers = [customer for customer in customers if customer["churn_label_present"]]
    churned = sum(customer["churned"] for customer in labeled_customers)
    active = len(labeled_customers) - churned
    risk_counts = {
        risk: sum(customer["risk"] == risk for customer in customers)
        for risk in ("high", "medium", "low", "unavailable")
    }
    avg_spend = round(sum(customer["monthly_spend"] for customer in customers) / max(total, 1), 2)
    avg_tenure = round(sum(customer["tenure_months"] for customer in customers) / max(total, 1), 1)
    monthly = {}
    for customer in customers:
        key = customer["subscription_type"]
        monthly[key] = monthly.get(key, 0) + 1
    risk_distribution = [
        {"name": risk, "count": risk_counts[risk]}
        for risk in ("high", "medium", "low", "unavailable")
    ]
    at_risk = [customer for customer in customers if customer["risk"] in {"high", "medium"}]
    revenue_at_risk = (
        round(sum(customer["monthly_spend"] for customer in at_risk) * 3, 2)
        if _MODEL_STATE["trained"] else None
    )
    return {
        "total_customers": total,
        "churned_customers": churned,
        "active_customers": active,
        "churn_rate": round(churned / len(labeled_customers), 4) if labeled_customers else None,
        "labeled_customers": len(labeled_customers),
        "risk_distribution": risk_distribution,
        "risk_counts": risk_counts,
        "high_risk_customers": risk_counts["high"],
        "unscored_customers": risk_counts["unavailable"],
        "at_risk_customers": len(at_risk),
        "revenue_at_risk": revenue_at_risk,
        "average_monthly_spend": avg_spend,
        "average_tenure_months": avg_tenure,
        "subscription_distribution": [{"subscription_type": key, "count": value} for key, value in sorted(monthly.items())],
        "analytics": {
            "churn_by_region": _group_churn(customers, "region"),
            "churn_by_subscription": _group_churn(customers, "subscription_type"),
        },
    }


def _group_churn(customers: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for customer in customers:
        values = groups.setdefault(str(customer[field]), [])
        if customer["churn_label_present"]:
            values.append(int(customer["churned"]))
    return [
        {"name": name, "customers": sum(str(customer[field]) == name for customer in customers),
         "labeled_customers": len(values), "churned": sum(values),
         "churn_rate": round(sum(values) / len(values), 4) if values else None}
        for name, values in sorted(groups.items())
    ]


@app.get("/api/predictions")
def predictions(
    risk: str = Query("all", pattern="^(all|high|medium|low|unavailable)$"),
    search: str = "",
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    membership: str | None = None,
    subscription_type: str | None = None,
    churn_status: str = Query("all", pattern="^(all|churned|active|unlabeled)$"),
    min_monthly_spend: float | None = Query(None, ge=0, allow_inf_nan=False),
    max_monthly_spend: float | None = Query(None, ge=0, allow_inf_nan=False),
    sort_by: str = Query(
        "customer_id",
        pattern="^(customer_id|name|monthly_spend|tenure_months|total_orders|"
                "days_since_last_purchase|support_tickets|churn_probability|risk)$",
    ),
    order: str = Query("asc", pattern="^(asc|desc)$"),
) -> dict[str, Any]:
    if membership is not None and subscription_type is not None and membership != subscription_type:
        raise HTTPException(
            status_code=422,
            detail="membership and subscription_type must match when both are provided",
        )
    selected_membership = subscription_type if subscription_type is not None else membership
    if min_monthly_spend is not None and max_monthly_spend is not None:
        if min_monthly_spend > max_monthly_spend:
            raise HTTPException(
                status_code=422,
                detail="min_monthly_spend must not exceed max_monthly_spend",
            )
    normalized_search = search.casefold().strip()
    matches = [
        customer for customer in _all_customers()
        if (risk == "all" or customer["risk"] == risk)
        and (selected_membership is None or customer["subscription_type"].casefold() == selected_membership.casefold())
        and (
            churn_status == "all"
            or (churn_status == "churned" and customer["churn_label_present"] and customer["churned"] == 1)
            or (churn_status == "active" and customer["churn_label_present"] and customer["churned"] == 0)
            or (churn_status == "unlabeled" and not customer["churn_label_present"])
        )
        and (min_monthly_spend is None or customer["monthly_spend"] >= min_monthly_spend)
        and (max_monthly_spend is None or customer["monthly_spend"] <= max_monthly_spend)
        and (not normalized_search or normalized_search in " ".join(
            str(customer[field]) for field in ("customer_id", "name", "region", "subscription_type")
        ).casefold())
    ]
    risk_rank = {"unavailable": -1, "low": 0, "medium": 1, "high": 2}
    matches.sort(
        key=lambda customer: (
            risk_rank.get(customer["risk"], -1) if sort_by == "risk"
            else customer[sort_by].casefold() if sort_by in {"customer_id", "name"}
            else customer[sort_by]
        ),
        reverse=order == "desc",
    )
    total = len(matches)
    start = (page - 1) * page_size
    return {
        "customers": [_prediction_payload(customer) for customer in matches[start:start + page_size]],
        "items": matches[start:start + page_size],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": math.ceil(total / page_size),
        "filters": {"risk": risk, "search": search},
    }


@app.post("/api/predictions/batch")
async def batch_predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not _MODEL_STATE["trained"]:
        raise HTTPException(
            status_code=409,
            detail=_MODEL_STATE["unavailable_reason"] or "Train the ANN before requesting batch predictions.",
        )
    records = _records_from_csv(await _csv_upload_text(file))
    probabilities = _predict_probabilities(records)
    scored = [
        _prediction_payload(_row_dict(record, probability))
        for record, probability in zip(records, probabilities)
    ]
    risk_distribution = {
        level: sum(item["risk"] == level for item in scored)
        for level in ("high", "medium", "low")
    }
    return {
        "model": "ann",
        "count": len(scored),
        "risk_distribution": risk_distribution,
        "predictions": scored,
    }


def _prediction_payload(customer: dict[str, Any]) -> dict[str, Any]:
    """Include explicit frontend names while retaining the original API fields."""
    return {
        **customer,
        "risk_level": customer["risk"],
        "email": f"{customer['customer_id'].casefold()}@example.com",
        "lifetime_value": round(customer["monthly_spend"] * customer["tenure_months"], 2),
        "days_since_last_order": customer["days_since_last_purchase"],
    }


@app.get("/api/customers/{customer_id}")
def customer_detail(customer_id: str) -> dict[str, Any]:
    with _connect() as connection:
        row = connection.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
    customer = _row_dict(row)
    customer["explanation"] = _explain_customer(customer)
    customer["explanation_method"] = (
        "permutation_shapley_values" if _MODEL_STATE["trained"] else "unavailable"
    )
    customer["recommendations"] = _customer_recommendations(customer)
    return customer


@app.post("/api/customers", status_code=201)
def create_customer(payload: CustomerCreate) -> dict[str, Any]:
    customer = payload.model_dump()
    now = datetime.now(timezone.utc).isoformat()
    customer["churn_label_present"] = int("churned" in payload.model_fields_set)
    customer["updated_at"] = now
    with _connect() as connection:
        try:
            connection.execute(
                """INSERT INTO customers
                   (customer_id,name,age,gender,region,tenure_months,monthly_spend,total_orders,
                    days_since_last_purchase,support_tickets,payment_method,subscription_type,
                    average_order_value,purchase_frequency,cart_abandonment_rate,return_rate,
                    website_visits_30d,email_open_rate,loyalty_points,satisfaction_score,
                    discount_usage_rate,churned,churn_label_present,updated_at)
                   VALUES (:customer_id,:name,:age,:gender,:region,:tenure_months,:monthly_spend,:total_orders,
                    :days_since_last_purchase,:support_tickets,:payment_method,:subscription_type,
                    :average_order_value,:purchase_frequency,:cart_abandonment_rate,:return_rate,
                    :website_visits_30d,:email_open_rate,:loyalty_points,:satisfaction_score,
                    :discount_usage_rate,:churned,:churn_label_present,:updated_at)""",
                customer,
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="A customer with this customer_id already exists") from exc
    _refresh_model()
    return customer_detail(payload.customer_id)


@app.put("/api/customers/{customer_id}")
def update_customer(customer_id: str, payload: CustomerUpdate) -> dict[str, Any]:
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=422, detail="At least one customer field must be provided")
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone() is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
        if "churned" in changes:
            changes["churn_label_present"] = 1
        changes["updated_at"] = datetime.now(timezone.utc).isoformat()
        assignments = ", ".join(f"{field} = ?" for field in changes)
        values = [*changes.values(), customer_id]
        connection.execute(
            f"UPDATE customers SET {assignments} WHERE customer_id = ?",
            values,
        )
    _refresh_model()
    return customer_detail(customer_id)


@app.delete("/api/customers/{customer_id}", status_code=204)
def delete_customer(customer_id: str) -> None:
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone() is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
        connection.execute(
            "DELETE FROM retention_recommendation_status WHERE customer_id = ?", (customer_id,),
        )
        connection.execute("DELETE FROM customers WHERE customer_id = ?", (customer_id,))
    _refresh_model()


@app.post("/api/customers/{customer_id}/predict")
def predict_customer(
    customer_id: str, changes: CustomerChanges | None = None,
) -> dict[str, Any]:
    if not _MODEL_STATE["trained"]:
        raise HTTPException(
            status_code=409,
            detail=_MODEL_STATE["unavailable_reason"] or "Train the ANN before requesting predictions.",
        )
    updates = changes.model_dump(exclude_unset=True) if changes is not None else {}
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
    proposed_customer = dict(row)
    proposed_customer.update(updates)
    prediction = _row_dict(proposed_customer)
    return {
        **_prediction_payload(prediction),
        "explanation": _explain_customer(prediction),
        "explanation_method": "permutation_shapley_values",
        "recommendations": _customer_recommendations(prediction),
        "persisted": False,
    }


@app.get("/api/customers/{customer_id}/recommendation-status")
def get_recommendation_status(customer_id: str) -> dict[str, Any]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
        saved = {
            entry["action"]: {
                "status": entry["status"],
                "updated_at": entry["updated_at"],
            }
            for entry in connection.execute(
                """SELECT action,status,updated_at FROM retention_recommendation_status
                   WHERE customer_id = ?""",
                (customer_id,),
            ).fetchall()
        }
    recommendations = _customer_recommendations(_row_dict(dict(row)))
    return {
        "customer_id": customer_id,
        "statuses": [
            {
                **recommendation,
                "status": saved.get(recommendation["action"], {}).get("status", "pending"),
                "updated_at": saved.get(recommendation["action"], {}).get("updated_at"),
            }
            for recommendation in recommendations
        ],
    }


@app.put("/api/customers/{customer_id}/recommendation-status")
def update_recommendation_status(
    customer_id: str, payload: RecommendationStatusUpdate,
) -> dict[str, Any]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
        valid_actions = {
            recommendation["action"]
            for recommendation in _customer_recommendations(_row_dict(dict(row)))
        }
        if payload.action not in valid_actions:
            raise HTTPException(
                status_code=422,
                detail="Action is not an active retention recommendation for this customer",
            )
        updated_at = datetime.now(timezone.utc).isoformat()
        connection.execute(
            """INSERT INTO retention_recommendation_status (customer_id,action,status,updated_at)
               VALUES (?,?,?,?)
               ON CONFLICT(customer_id,action) DO UPDATE SET
               status=excluded.status, updated_at=excluded.updated_at""",
            (customer_id, payload.action, payload.status, updated_at),
        )
    return {
        "customer_id": customer_id,
        "action": payload.action,
        "status": payload.status,
        "updated_at": updated_at,
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    values = _MODEL_STATE["metrics"].get("ann", {})
    available = bool(_MODEL_STATE["trained"])
    ann_model = {
        "name": "Artificial Neural Network (MLPClassifier)",
        "type": "ann",
        "description": "A feed-forward neural network trained and evaluated on the current labeled dataset.",
        "trained": available,
        "available": available,
        "unavailable_reason": None if available else _MODEL_STATE["unavailable_reason"],
        "accuracy": values.get("accuracy"),
        "precision": values.get("precision"),
        "recall": values.get("recall"),
        "f1": values.get("f1"),
        "f1_score": values.get("f1"),
        "roc_auc": values.get("roc_auc"),
        "log_loss": values.get("log_loss"),
        "training_time_ms": values.get("training_time_ms"),
        "prediction_time_ms": values.get("prediction_time_ms"),
        "confusion_matrix": values.get("confusion_matrix"),
        "roc_curve": values.get("roc_curve"),
        "metrics": values or None,
    }
    return {
        "algorithm": "ann",
        "name": "Artificial Neural Network (MLPClassifier)",
        "trained": available,
        "status": _MODEL_STATE["status"],
        "available": available,
        "unavailable_reason": _MODEL_STATE["unavailable_reason"],
        "training": _public_training_status(),
        "training_history": _MODEL_STATE["training_history"],
        "architecture": _MODEL_STATE["model_architecture"],
        "available_feature_fields": DEFAULT_FEATURE_FIELDS,
        "evaluation": {
            "sample_count": _MODEL_STATE["labeled_count"],
            "positive_count": _MODEL_STATE["class_distribution"]["churned"],
            "positive_rate": round(
                _MODEL_STATE["class_distribution"]["churned"] / max(_MODEL_STATE["labeled_count"], 1), 4,
            ),
            "train_count": _MODEL_STATE.get("train_count"),
            "validation_count": _MODEL_STATE.get("validation_count"),
            "test_count": _MODEL_STATE.get("test_count"),
            "note": (
                "Metrics are measured on a stratified, held-out test split. Training history uses a separate validation split."
                if available else _MODEL_STATE["unavailable_reason"]
            ),
        },
        "models": [ann_model],
    }


@app.post("/api/models/train")
def train_ann(payload: TrainingConfigUpdate | None = None) -> dict[str, Any]:
    if payload is not None:
        config = payload.model_dump()
        with _connect() as connection:
            connection.execute(
                """INSERT INTO app_settings (key,value) VALUES ('ann_training_config',?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                (json.dumps(config),),
            )
        _MODEL_CONFIG.clear()
        _MODEL_CONFIG.update(config)
    _refresh_model(force=True)
    return models()


@app.get("/api/segments")
def customer_segments(
    clusters: int = Query(4, ge=2, le=10),
) -> dict[str, Any]:
    customers = _all_customers()
    if len(customers) < clusters:
        raise HTTPException(
            status_code=422,
            detail=f"At least {clusters} customers are required for this segmentation.",
        )
    feature_rows = [
        [float(customer[field]) for field in BEHAVIORAL_SEGMENT_FEATURES]
        for customer in customers
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_rows)
    model = KMeans(n_clusters=clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    grouped: dict[int, list[dict[str, Any]]] = {cluster: [] for cluster in range(clusters)}
    for customer, label in zip(customers, labels):
        grouped[int(label)].append(customer)
    summaries = []
    for cluster_id, members in grouped.items():
        if not members:
            continue
        labeled_members = [customer for customer in members if customer["churn_label_present"]]
        churned_members = sum(int(customer["churned"]) for customer in labeled_members)
        summaries.append({
            "cluster_id": cluster_id,
            "customer_count": len(members),
            "labeled_customers": len(labeled_members),
            "churned_customers": churned_members,
            "churn_rate": (
                round(churned_members / len(labeled_members), 4) if labeled_members else None
            ),
            "centroid": {
                field: round(
                    sum(float(customer[field]) for customer in members) / len(members), 2,
                )
                for field in BEHAVIORAL_SEGMENT_FEATURES
            },
        })
    return {
        "method": "kmeans",
        "feature_fields": list(BEHAVIORAL_SEGMENT_FEATURES),
        "cluster_count": clusters,
        "customer_count": len(customers),
        "inertia": round(float(model.inertia_), 4),
        "clusters": summaries,
        "customers": [
            {"customer_id": customer["customer_id"], "cluster_id": int(label)}
            for customer, label in zip(customers, labels)
        ],
    }


def _public_training_status() -> dict[str, Any]:
    return {
        key: value for key, value in _MODEL_STATE.items()
        if key != "estimator"
    }


@app.get("/api/explainability")
def explainability() -> dict[str, Any]:
    if not _MODEL_STATE["trained"]:
        return {
            "available": False,
            "method": "unavailable",
            "formula": None,
            "features": [],
            "top_risk_customers": [],
            "disclaimer": "Train the ANN on labeled examples from both classes before requesting SHAP values.",
            "training_status": _MODEL_STATE["status"],
            "sample_count": 0,
            "risk_thresholds": dict(_RISK_THRESHOLDS),
        }
    customers = _all_customers()
    feature_labels = {
        "days_since_last_purchase": ("Days since last purchase", "higher values generally increase risk"),
        "tenure_months": ("Customer tenure", "lower values generally increase risk"),
        "total_orders": ("Total orders", "lower values generally increase risk"),
        "support_tickets": ("Support tickets", "higher values generally increase risk"),
        "monthly_spend": ("Monthly spend", "direction depends on the customer cohort"),
        "payment_method": ("Payment method", "categorical association varies by category"),
        "subscription_type": ("Subscription type", "categorical association varies by category"),
    }
    ranked_sample = sorted(customers, key=lambda customer: customer["customer_id"])
    step = max(1, len(ranked_sample) // 12)
    shap_rows = [
        _calculate_shap(customer, permutation_count=12)
        for customer in ranked_sample[::step][:12]
    ]
    feature_fields = _MODEL_STATE["feature_fields"]
    mean_absolute = {
        field: sum(abs(item["contributions"][field]) for item in shap_rows) / max(len(shap_rows), 1)
        for field in feature_fields
    }
    mean_signed = {
        field: sum(item["contributions"][field] for item in shap_rows) / max(len(shap_rows), 1)
        for field in mean_absolute
    }
    total_importance = sum(mean_absolute.values()) or 1.0
    importance = [
        {
            "feature": field,
            "label": feature_labels.get(field, (field.replace("_", " ").title(), ""))[0],
            "importance": round(mean_absolute[field] / total_importance, 4),
            "mean_absolute_shap": round(mean_absolute[field], 5),
            "mean_shap_value": round(mean_signed[field], 5),
            "direction": (
                "increases predicted churn on average"
                if mean_signed[field] > 0 else "reduces predicted churn on average"
            ),
        }
        for field in mean_absolute
    ]
    importance.sort(key=lambda item: item["mean_absolute_shap"], reverse=True)
    method = "permutation_shapley_values"
    formula = (
        "Model-agnostic Shapley attributions estimated by averaging feature "
        "marginal contributions over deterministic random feature permutations."
    )
    ranked = sorted(
        (customer for customer in customers if customer["churn_probability"] is not None),
        key=lambda customer: customer["churn_probability"],
        reverse=True,
    )[:5]
    return {
        "available": True,
        "method": method,
        "formula": formula,
        "features": importance,
        "top_risk_customers": [
            {"customer_id": c["customer_id"], "name": c["name"], "risk": c["risk"],
             "churn_probability": c["churn_probability"]} for c in ranked
        ],
        "disclaimer": "Demo churn estimates support product analytics and are not guaranteed outcomes.",
        "training_status": _MODEL_STATE["status"],
        "sample_count": min(12, len(customers)) if _MODEL_STATE["trained"] else 0,
        "risk_thresholds": dict(_RISK_THRESHOLDS),
    }


def _calculate_shap(
    customer: dict[str, Any],
    permutation_count: int = 24,
) -> dict[str, Any]:
    if not _MODEL_STATE["trained"] or _MODEL_STATE.get("estimator") is None:
        raise HTTPException(
            status_code=409,
            detail="Model-based SHAP explanations require a trained model with both churn classes.",
        )
    fields = _MODEL_STATE["feature_fields"]
    with _connect() as connection:
        rows = [
            dict(row) for row in connection.execute(
                """SELECT * FROM customers WHERE churn_label_present = 1
                   ORDER BY customer_id""",
            ).fetchall()
        ]
    if not rows:
        raise HTTPException(status_code=409, detail="No labeled background data is available for SHAP.")
    if len(rows) > 12:
        indices = sorted({
            round(index * (len(rows) - 1) / 11) for index in range(12)
        })
        rows = [rows[index] for index in indices]

    rng = random.Random(2027)
    feature_target = _feature_row(customer, fields)
    states: list[dict[str, Any]] = []
    paths: list[tuple[int, list[tuple[str, int, int]]]] = []
    for baseline in rows:
        for _ in range(permutation_count):
            order = fields.copy()
            rng.shuffle(order)
            current = _feature_row(baseline)
            start_index = len(states)
            states.append(current.copy())
            changes: list[tuple[str, int, int]] = []
            previous_index = start_index
            for field in order:
                current[field] = feature_target[field]
                next_index = len(states)
                states.append(current.copy())
                changes.append((field, previous_index, next_index))
                previous_index = next_index
            paths.append((start_index, changes))

    estimator = _MODEL_STATE["estimator"]
    classes = list(estimator.named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    probabilities = estimator.predict_proba(states)[:, positive_index].tolist()
    contributions = {field: 0.0 for field in fields}
    for _, changes in paths:
        for field, before, after in changes:
            contributions[field] += probabilities[after] - probabilities[before]
    divisor = max(len(paths), 1)
    contributions = {
        field: value / divisor for field, value in contributions.items()
    }
    background_indices = [start for start, _ in paths]
    expected_value = sum(probabilities[index] for index in background_indices) / divisor
    predicted_probability = float(
        estimator.predict_proba([feature_target])[0][positive_index]
    )
    labels = {
        "days_since_last_purchase": "Days since last purchase",
        "tenure_months": "Customer tenure",
        "total_orders": "Total orders",
        "monthly_spend": "Monthly spend",
        "support_tickets": "Support tickets",
        "average_order_value": "Average order value",
        "purchase_frequency": "Purchase frequency",
        "cart_abandonment_rate": "Cart abandonment rate",
        "return_rate": "Product return rate",
        "website_visits_30d": "Website visits (30 days)",
        "email_open_rate": "Email open rate",
        "loyalty_points": "Loyalty points",
        "satisfaction_score": "Satisfaction score",
        "discount_usage_rate": "Discount usage rate",
        "payment_method": "Payment method",
        "subscription_type": "Subscription type",
    }
    ordered = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    effects = [
        {
            "feature": field,
            "label": labels.get(field, field.replace("_", " ").title()),
            "value": feature_target[field],
            "contribution": round(value, 5),
            "direction": "increases" if value > 0 else "reduces",
            "reason": (
                f"{labels.get(field, field.replace('_', ' ').title())} "
                f"{'increases' if value > 0 else 'reduces'} the model's churn probability."
            ),
        }
        for field, value in ordered
    ]
    return {
        "method": "permutation_shapley_values",
        "expected_value": round(expected_value, 5),
        "prediction": round(predicted_probability, 5),
        "contributions": contributions,
        "effects": effects,
        "background_count": len(rows),
        "permutations_per_background": permutation_count,
        "disclaimer": (
            "Attributions are model explanations estimated with a deterministic permutation "
            "Shapley method; they describe associations, not causes."
        ),
    }


@app.get("/api/customers/{customer_id}/explainability")
def customer_explainability(customer_id: str) -> dict[str, Any]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' was not found")
    return {
        "customer_id": customer_id,
        **_calculate_shap(_row_dict(row)),
    }


@app.post("/api/explainability/ask")
def explainability_question(payload: ExplainabilityQuestion) -> dict[str, Any]:
    if not _MODEL_STATE["trained"]:
        raise HTTPException(
            status_code=409,
            detail=_MODEL_STATE["unavailable_reason"] or "Train the ANN before requesting explanations.",
        )
    question = payload.question.strip()
    normalized = question.casefold()
    with _connect() as connection:
        ids = [
            row["customer_id"] for row in connection.execute(
                "SELECT customer_id FROM customers ORDER BY customer_id",
            ).fetchall()
        ]
    mentioned_id = next(
        (customer_id for customer_id in ids if customer_id.casefold() in normalized),
        None,
    )
    if mentioned_id:
        detail = customer_explainability(mentioned_id)
        top_effects = [
            effect for effect in detail["effects"]
            if effect["contribution"] != 0
        ][:3]
        summary = ", ".join(
            f"{effect['label']} {effect['direction']} risk ({effect['contribution']:+.3f})"
            for effect in top_effects
        ) or "No material feature effects were estimated."
        return {
            "answer": (
                f"{mentioned_id} has a predicted churn probability of "
                f"{detail['prediction']:.1%}. The largest estimated feature effects are: {summary}"
            ),
            "customer_id": mentioned_id,
            "sources": ["selected model prediction", "permutation SHAP attribution"],
            "explanation": detail,
        }

    if any(token in normalized for token in ("risk", "high-risk", "high risk", "threshold")):
        data = dashboard()
        return {
            "answer": (
                f"The current dataset contains {data['high_risk_customers']} high-risk customers "
                f"out of {data['total_customers']}. High risk starts at "
                f"{_RISK_THRESHOLDS['high_min']:.0%}; medium risk starts at "
                f"{_RISK_THRESHOLDS['low_max']:.0%}."
            ),
            "sources": ["current dataset risk scores", "configured risk thresholds"],
        }
    if any(token in normalized for token in ("feature", "factor", "important", "why")):
        data = explainability()
        top = data["features"][:3]
        return {
            "answer": "Top global model signals: " + "; ".join(
                f"{item['label']} ({item['importance']:.1%} relative importance)"
                for item in top
            ),
            "sources": [data["method"], "current labeled customer sample"],
        }
    return {
        "answer": (
            "I can answer questions grounded in this local dataset about a customer's churn "
            "probability and SHAP effects, current risk counts and thresholds, or the most "
            "important model features. Include a customer ID for an individual explanation."
        ),
        "sources": ["supported local dataset and model fields"],
    }


def _explain_customer(customer: dict[str, Any]) -> list[dict[str, Any]]:
    if _MODEL_STATE["trained"]:
        return _calculate_shap(customer)["effects"]
    return []


def _customer_recommendations(customer: dict[str, Any]) -> list[dict[str, str]]:
    actions = []
    if customer["days_since_last_purchase"] >= 45:
        actions.append({"action": "Send a personalized win-back message", "reason": "No recent purchase activity."})
    if customer["support_tickets"] >= 3:
        actions.append({"action": "Offer proactive support follow-up", "reason": "Multiple support tickets indicate friction."})
    if customer["total_orders"] < 6:
        actions.append({"action": "Share a relevant first-repeat-purchase offer", "reason": "Order history is limited."})
    if customer["tenure_months"] < 12:
        actions.append({"action": "Provide an onboarding or loyalty benefit", "reason": "Customer tenure is under one year."})
    if not actions:
        actions.append({"action": "Continue regular engagement", "reason": "No strong heuristic risk signal was detected."})
    return actions


@app.get("/api/recommendations")
def recommendations() -> dict[str, Any]:
    if not _MODEL_STATE["trained"]:
        return {
            "available": False,
            "message": "Train the ANN on labeled examples from both classes before ranking customers by churn risk.",
            "recommendations": [],
            "summary": {
                "customers_needing_attention": 0,
                "high_risk_customers": 0,
                "medium_risk_customers": 0,
            },
            "customers": [],
        }
    customers = _all_customers()
    at_risk = [c for c in customers if c["risk"] in {"high", "medium"}]
    prioritized = sorted(
        at_risk,
        key=lambda item: (0 if item["risk"] == "high" else 1, -item["churn_probability"]),
    )[:50]
    return {
        "available": True,
        "recommendations": [
            {"risk": strategy["risk"], "title": strategy["title"], "action": strategy["action"],
             "customer_count": strategy["customer_count"]}
            for strategy in [
                {"risk": "high", "title": "Immediate win-back",
                 "action": "Prioritize a personalized outreach and resolve open support issues.",
                 "customer_count": sum(c["risk"] == "high" for c in customers)},
                {"risk": "medium", "title": "Strengthen engagement",
                 "action": "Use relevant product education, loyalty benefits, or a targeted reminder.",
                 "customer_count": sum(c["risk"] == "medium" for c in customers)},
                {"risk": "low", "title": "Maintain loyalty",
                 "action": "Continue useful updates and recognize repeat-purchase behavior.",
                 "customer_count": sum(c["risk"] == "low" for c in customers)},
            ]
        ],
        "summary": {
            "customers_needing_attention": len(at_risk),
            "high_risk_customers": sum(c["risk"] == "high" for c in customers),
            "medium_risk_customers": sum(c["risk"] == "medium" for c in customers),
        },
        "strategies": [
            {"risk": "high", "title": "Immediate win-back", "action": "Prioritize a personalized outreach and resolve open support issues.",
             "customer_count": sum(c["risk"] == "high" for c in customers)},
            {"risk": "medium", "title": "Strengthen engagement", "action": "Use relevant product education, loyalty benefits, or a targeted reminder.",
             "customer_count": sum(c["risk"] == "medium" for c in customers)},
            {"risk": "low", "title": "Maintain loyalty", "action": "Continue useful updates and recognize repeat-purchase behavior.",
             "customer_count": sum(c["risk"] == "low" for c in customers)},
        ],
        "customers": [
            {
                "customer_id": customer["customer_id"],
                "name": customer["name"],
                "risk": customer["risk"],
                "churn_probability": customer["churn_probability"],
                "priority_rank": index + 1,
                "actions": _customer_recommendations(customer),
            }
            for index, customer in enumerate(prioritized)
        ],
    }


def _normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().casefold()).strip("_")


def _parse_number(value: str | None, field: str, row_number: int, default: float | None = None) -> float:
    if value is None or value.strip() == "":
        if default is not None:
            return default
        raise ValueError(f"row {row_number}: '{field}' is required")
    try:
        number = float(value.strip())
    except ValueError as exc:
        raise ValueError(f"row {row_number}: '{field}' must be numeric") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"row {row_number}: '{field}' must be a non-negative finite number")
    if field in RATE_FEATURES and number > 1:
        raise ValueError(f"row {row_number}: '{field}' must be between 0 and 1")
    if field == "satisfaction_score" and number > 5:
        raise ValueError(f"row {row_number}: 'satisfaction_score' must be between 0 and 5")
    return number


def _parse_churn(value: str | None, row_number: int, required: bool = False) -> int:
    if value is None or value.strip() == "":
        if required:
            raise ValueError(f"row {row_number}: 'churned' is required when the CSV includes a churn label column")
        return 0
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "y", "churned"}:
        return 1
    if normalized in {"0", "false", "no", "n", "active", "not churned"}:
        return 0
    try:
        number = float(normalized)
        if number in {0, 1}:
            return int(number)
    except ValueError:
        pass
    raise ValueError(f"row {row_number}: 'churned' must be 0/1, true/false, yes/no")


def _records_from_csv(text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or any(not heading or not heading.strip() for heading in reader.fieldnames):
        raise HTTPException(status_code=422, detail="CSV must include a header row with named columns")
    mapped_headers: dict[str, str] = {}
    aliases = {alias: field for field, names in FIELD_ALIASES.items() for alias in names}
    for heading in reader.fieldnames:
        canonical = aliases.get(_normalize_header(heading))
        if canonical:
            mapped_headers[canonical] = heading
    available_core = CORE_FIELDS.intersection(mapped_headers)
    if len(available_core) < 3:
        raise HTTPException(
            status_code=422,
            detail="CSV must include at least three predictive fields: tenure_months, monthly_spend, "
                   "total_orders, days_since_last_purchase, support_tickets (common aliases are accepted)",
        )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row_number, raw in enumerate(reader, start=2):
        if None in raw:
            raise HTTPException(status_code=422, detail=f"row {row_number}: more values than CSV headers")
        if not raw or all(value is None or not value.strip() for value in raw.values()):
            continue
        if len(records) >= MAX_UPLOAD_ROWS:
            raise HTTPException(status_code=413, detail=f"CSV exceeds the {MAX_UPLOAD_ROWS} row limit")
        values = {key: raw.get(header) for key, header in mapped_headers.items()}
        try:
            customer_id = (values.get("customer_id") or f"UPLOAD-{row_number - 1:06d}").strip()
            if not customer_id:
                raise ValueError(f"row {row_number}: customer_id must not be empty")
            if customer_id in seen:
                raise ValueError(f"row {row_number}: duplicate customer_id '{customer_id}'")
            seen.add(customer_id)
            numbers = {}
            for field in CORE_FIELDS | {"age", *ADDITIONAL_FEATURES}:
                default = None if field in mapped_headers else 0
                if field == "satisfaction_score" and field not in mapped_headers:
                    default = 3
                numbers[field] = _parse_number(values.get(field), field, row_number, default)
            tenure = numbers["tenure_months"]
            spend = numbers["monthly_spend"]
            orders = numbers["total_orders"]
            recency = numbers["days_since_last_purchase"]
            tickets = numbers["support_tickets"]
            age = numbers["age"]
            for field, number in (
                ("age", age), ("total_orders", orders), ("support_tickets", tickets),
                *[(field, numbers[field]) for field in COUNT_FEATURES],
            ):
                if not number.is_integer():
                    raise ValueError(f"row {row_number}: '{field}' must be a whole number")
            record = {
                "customer_id": customer_id,
                "name": (values.get("name") or f"Customer {customer_id}").strip() or f"Customer {customer_id}",
                "age": int(age),
                "gender": (values.get("gender") or "Unknown").strip(),
                "region": (values.get("region") or "Unknown").strip(),
                "tenure_months": tenure,
                "monthly_spend": spend,
                "total_orders": int(orders),
                "days_since_last_purchase": recency,
                "support_tickets": int(tickets),
                "payment_method": (values.get("payment_method") or "Unknown").strip(),
                "subscription_type": (values.get("subscription_type") or "Unknown").strip(),
                **{field: int(numbers[field]) if field in COUNT_FEATURES else numbers[field]
                   for field in ADDITIONAL_FEATURES},
                "churned": _parse_churn(
                    values.get("churned"), row_number, required="churned" in mapped_headers,
                ),
                "churn_label_present": int("churned" in mapped_headers),
            }
            records.append(record)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not records:
        raise HTTPException(status_code=422, detail="CSV contains no customer rows")
    return records


async def _csv_upload_text(file: UploadFile) -> str:
    filename = file.filename or ""
    if not filename.casefold().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a .csv file")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="CSV must be encoded as UTF-8") from exc


@app.post("/api/datasets/preview")
async def preview_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    text = await _csv_upload_text(file)
    records = _records_from_csv(text)
    reader = csv.DictReader(io.StringIO(text))
    aliases = {alias: field for field, names in FIELD_ALIASES.items() for alias in names}
    mapped = {
        aliases[normalized]: heading
        for heading in (reader.fieldnames or [])
        if (normalized := _normalize_header(heading)) in aliases
    }
    rows = list(reader)
    missing_values = {
        field: sum(not (row.get(heading) or "").strip() for row in rows)
        for field, heading in mapped.items()
    }
    labeled = sum(record["churn_label_present"] for record in records)
    return {
        "row_count": len(records),
        "columns": list(mapped),
        "preview": records[:5],
        "quality": {
            "labeled_count": labeled,
            "unlabeled_count": len(records) - labeled,
            "missing_values": missing_values,
            "missing_optional_fields": [
                field for field in ADDITIONAL_FEATURES if field not in mapped
            ],
            "warnings": (
                ["No churn labels were supplied; records will not be treated as active training examples."]
                if labeled == 0 else []
            ),
        },
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    text = await _csv_upload_text(file)
    records = _records_from_csv(text)
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        connection.executemany(
            """INSERT INTO customers
               (customer_id,name,age,gender,region,tenure_months,monthly_spend,total_orders,
                days_since_last_purchase,support_tickets,payment_method,subscription_type,
                average_order_value,purchase_frequency,cart_abandonment_rate,return_rate,
                website_visits_30d,email_open_rate,loyalty_points,satisfaction_score,
                discount_usage_rate,churned,churn_label_present,updated_at)
               VALUES (:customer_id,:name,:age,:gender,:region,:tenure_months,:monthly_spend,:total_orders,
                :days_since_last_purchase,:support_tickets,:payment_method,:subscription_type,
                :average_order_value,:purchase_frequency,:cart_abandonment_rate,:return_rate,
                :website_visits_30d,:email_open_rate,:loyalty_points,:satisfaction_score,
                :discount_usage_rate,:churned,:churn_label_present,:updated_at)
               ON CONFLICT(customer_id) DO UPDATE SET
               name=excluded.name, age=excluded.age, gender=excluded.gender, region=excluded.region,
               tenure_months=excluded.tenure_months, monthly_spend=excluded.monthly_spend,
               total_orders=excluded.total_orders, days_since_last_purchase=excluded.days_since_last_purchase,
               support_tickets=excluded.support_tickets, payment_method=excluded.payment_method,
               subscription_type=excluded.subscription_type,
               average_order_value=excluded.average_order_value,
               purchase_frequency=excluded.purchase_frequency,
               cart_abandonment_rate=excluded.cart_abandonment_rate,
               return_rate=excluded.return_rate,
               website_visits_30d=excluded.website_visits_30d,
               email_open_rate=excluded.email_open_rate,
               loyalty_points=excluded.loyalty_points,
               satisfaction_score=excluded.satisfaction_score,
               discount_usage_rate=excluded.discount_usage_rate,
               churned=excluded.churned,
               churn_label_present=excluded.churn_label_present, updated_at=excluded.updated_at""",
            [dict(record, updated_at=now) for record in records],
        )
        total = connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    _refresh_model()
    if _MODEL_STATE["trained"] and not _MODEL_STATE.get("artifact_reused"):
        message = "CSV imported successfully; customer records upserted and the ANN retrained."
    elif _MODEL_STATE["trained"]:
        message = "CSV imported successfully; customer records upserted and the saved ANN reused."
    else:
        message = (
            "CSV imported successfully; customer records upserted, but no ANN could be trained from the available labels."
        )
    with _connect() as connection:
        active = connection.execute(
            "SELECT value FROM app_settings WHERE key = 'active_dataset'",
        ).fetchone()
    return {
        "message": message,
        "imported_count": len(records),
        "customer_count": total,
        "dataset_id": active["value"] if active else "dataset_default",
        "trained": _MODEL_STATE["trained"],
        "status": _MODEL_STATE["status"],
        "training": _public_training_status(),
    }


@app.get("/api/export")
def export_csv() -> StreamingResponse:
    customers = _all_customers()
    fields = [
        "customer_id", "name", "age", "gender", "region", "tenure_months", "monthly_spend",
        "total_orders", "days_since_last_purchase", "support_tickets", "payment_method",
        "subscription_type", *ADDITIONAL_FEATURES, "churned", "churn_probability", "risk",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for customer in customers:
        writer.writerow({field: customer[field] for field in fields})
    stream.seek(0)
    return StreamingResponse(
        iter([stream.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="churn_predictions.csv"'},
    )
