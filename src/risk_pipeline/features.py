"""Feature engineering and model preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .nlp import PATTERNS, extract_structured_text_features

BASE_NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilization",
    "late_payments_12m",
    "account_tenure_months",
    "transaction_velocity_24h",
    "cross_border_ratio",
    "prior_alerts",
    "pep_flag",
    "high_risk_country",
]
DERIVED_NUMERIC_FEATURES = [
    "log_annual_income",
    "utilization_dti_interaction",
    "velocity_per_tenure",
]
NLP_NUMERIC_FEATURES = list(PATTERNS) + ["nlp_note_word_count"]
CATEGORICAL_FEATURES = ["declared_funds_source", "application_channel", "region"]
TEXT_FEATURE = "normalized_compliance_note"


def prepare_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Create numerical interactions and auditable NLP features."""
    prepared = frame.copy()
    nlp_features = extract_structured_text_features(prepared["compliance_note"])
    prepared = pd.concat([prepared, nlp_features], axis=1)
    prepared["log_annual_income"] = np.log1p(prepared["annual_income"].clip(lower=0))
    prepared["utilization_dti_interaction"] = (
        prepared["credit_utilization"] * prepared["debt_to_income"]
    )
    prepared["velocity_per_tenure"] = prepared["transaction_velocity_24h"] / (
        1.0 + prepared["account_tenure_months"]
    )
    return prepared


def build_preprocessor(max_tfidf_features: int = 80) -> ColumnTransformer:
    """Build a shared, leakage-safe preprocessing graph for GLM and GBM models."""
    numeric = BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES + NLP_NUMERIC_FEATURES
    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
            (
                "text",
                TfidfVectorizer(
                    max_features=max_tfidf_features,
                    ngram_range=(1, 2),
                    min_df=4,
                    sublinear_tf=True,
                ),
                TEXT_FEATURE,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
