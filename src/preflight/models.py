"""Source-view models (C, V, F) with source-only probability calibration.

LightGBM is the primary estimator; logistic regression is a robustness check
(and a small GRU is reserved for T2 time series). The imputer/scaler and
classifier are fitted on source fit patients only, and the Platt calibrator is
fitted on held-out source calibration patients only.

Views (OSF j254u): ``C`` clinical state, ``V`` values (C + labs,
time series only), ``F`` full (C or V + practice signals).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VIEWS: tuple[str, ...] = ("C", "V", "F")
PRIMARY_MODEL = "lightgbm"
KEY_COLUMNS: tuple[str, ...] = (
    "record_id",
    "patientunitstayid",
    "hospitalid",
    "prediction_hour",
)
NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "record_id",
        "patientunitstayid",
        "hospitalid",
        "prediction_hour",
        "admission_date",
        "quarter",
        "quarter_index",
        "y_t1",
        "y_t2",
        "y",
        "t2_eligible",
        "has_followup_creatinine",
        "outcome_known",
        "outcome_code",
        "sepsis_label",
    }
)


def _as_design_matrix(feature_table: pl.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    if not feature_names:
        raise ValueError("No feature columns supplied")
    missing = [name for name in feature_names if name not in feature_table.columns]
    if missing:
        raise ValueError(f"Feature table missing columns: {missing}")
    selected = feature_table.select(
        [
            pl.col(name).cast(pl.Float64, strict=False).fill_null(float("nan"))
            for name in feature_names
        ]
    )
    return selected.to_numpy().astype(float)


class PlattCalibrator:
    """Logistic (Platt) calibration of raw probabilities on held-out source rows."""

    def __init__(self) -> None:
        self.model_: LogisticRegression | None = None
        self.identity_: bool = True

    def fit(self, raw_probabilities: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
        raw = np.clip(np.asarray(raw_probabilities, dtype=float).reshape(-1), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int).reshape(-1)
        if raw.shape[0] != y.shape[0]:
            raise ValueError("raw_probabilities and y_true must have the same length")
        if np.unique(y).size < 2:
            self.identity_ = True
            self.model_ = None
            return self
        features = logit(raw).reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        model.fit(features, y)
        self.model_ = model
        self.identity_ = False
        return self

    def transform(self, raw_probabilities: np.ndarray) -> np.ndarray:
        raw = np.clip(np.asarray(raw_probabilities, dtype=float).reshape(-1), 1e-6, 1.0 - 1e-6)
        if self.identity_ or self.model_ is None:
            return raw
        features = logit(raw).reshape(-1, 1)
        return np.asarray(self.model_.predict_proba(features)[:, 1], dtype=float)


@dataclass
class ViewModel:
    """Fitted C/V/F model with stored feature schema and source calibrator."""

    view: str
    model_kind: str
    feature_names: tuple[str, ...]
    preprocessor: object
    classifier: object
    calibrator: PlattCalibrator
    seed: int
    label_col: str = "y_t1"
    id_column: str = "record_id"

    def predict_proba(self, feature_table: pl.DataFrame) -> np.ndarray:
        matrix = _as_design_matrix(feature_table, self.feature_names)
        transformed = self.preprocessor.transform(matrix)
        raw = np.asarray(self.classifier.predict_proba(transformed)[:, 1], dtype=float)
        return self.calibrator.transform(raw)


def make_classifier(model_kind: str, seed: int):
    """Create the base estimator for a model kind."""
    if model_kind == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover - environment guard
            raise ImportError("lightgbm is required for the primary model") from exc
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=int(seed),
            n_jobs=1,
            verbosity=-1,
        )
    if model_kind == "logistic_regression":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=int(seed))
    if model_kind == "gru":
        raise NotImplementedError(
            "GRU robustness model is reserved for T2 time series and is not enabled in core"
        )
    raise ValueError(f"Unknown model kind: {model_kind}")


def _feature_columns(feature_table: pl.DataFrame) -> tuple[str, ...]:
    return tuple(
        column
        for column in feature_table.columns
        if column not in NON_FEATURE_COLUMNS
        and not column.endswith(("_right", "_left"))
        and not column.startswith(("y_t1", "y_t2"))
        and feature_table.schema[column].is_numeric()
    )


def _resolve_id_column(feature_table: pl.DataFrame, labels: pl.DataFrame) -> str:
    for candidate in ("record_id", "patientunitstayid"):
        if candidate in feature_table.columns and candidate in labels.columns:
            return candidate
    raise ValueError("feature_table and labels need a shared record_id or patientunitstayid")


def _join_keys(feature_table: pl.DataFrame, labels: pl.DataFrame, id_column: str) -> list[str]:
    keys = [id_column]
    if "prediction_hour" in feature_table.columns and "prediction_hour" in labels.columns:
        keys.append("prediction_hour")
    return keys


def train_view_model(
    feature_table: pl.DataFrame,
    labels: pl.DataFrame,
    view: str,
    label_col: str = "y_t1",
    model_kind: str = PRIMARY_MODEL,
    seed: int = 20261215,
    calibration_fraction: float = 0.30,
    feature_names: tuple[str, ...] | None = None,
    id_column: str | None = None,
) -> ViewModel:
    """Fit a view model on source patients and calibrate on held-out source patients."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if label_col not in labels.columns:
        raise ValueError(f"labels missing {label_col!r}")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")
    resolved_id = id_column or _resolve_id_column(feature_table, labels)
    join_keys = _join_keys(feature_table, labels, resolved_id)
    # The feature table may carry a label column for convenience; the label
    # frame is the single source of truth for fitting.
    if label_col in feature_table.columns:
        feature_table = feature_table.drop(label_col)
    label_frame = labels.select(
        *join_keys,
        pl.col(label_col).cast(pl.Int64, strict=False).alias(label_col),
    ).drop_nulls(label_col)
    data = feature_table.join(label_frame, on=join_keys, how="inner")
    data = data.filter(pl.col(label_col).is_in([0, 1]))
    if data.is_empty():
        raise ValueError("No labelled rows after joining features and labels")

    names = tuple(feature_names) if feature_names is not None else _feature_columns(data)
    if not names:
        raise ValueError("No numeric feature columns available for training")

    patients = data[resolved_id].unique().sort().to_numpy()
    if patients.size < 3:
        raise ValueError("At least three source patients are needed for fit/calibration split")
    rng = np.random.default_rng(int(seed))
    shuffled = patients[rng.permutation(patients.size)]
    n_cal = max(1, int(round(calibration_fraction * shuffled.size)))
    n_cal = min(n_cal, shuffled.size - 1)
    cal_patients = set(int(v) for v in shuffled[:n_cal])
    fit_mask = ~data[resolved_id].is_in(list(cal_patients))
    fit_data = data.filter(fit_mask)
    cal_data = data.filter(~fit_mask)
    if fit_data.is_empty() or cal_data.is_empty():
        raise ValueError("Source fit/calibration split produced an empty side")

    X_fit = _as_design_matrix(fit_data, names)
    y_fit = fit_data[label_col].to_numpy().astype(int)
    X_cal = _as_design_matrix(cal_data, names)
    y_cal = cal_data[label_col].to_numpy().astype(int)
    if np.unique(y_fit).size < 2:
        raise ValueError("Source fit split has only one outcome class; cannot fit classifier")

    if model_kind == "lightgbm":
        preprocessor: object = SimpleImputer(strategy="median")
    elif model_kind == "logistic_regression":
        preprocessor = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        make_classifier(model_kind, seed)
        preprocessor = SimpleImputer(strategy="median")

    classifier = make_classifier(model_kind, seed)
    X_fit_transformed = preprocessor.fit_transform(X_fit)
    classifier.fit(X_fit_transformed, y_fit)
    raw_cal = np.asarray(classifier.predict_proba(preprocessor.transform(X_cal))[:, 1], dtype=float)
    calibrator = PlattCalibrator().fit(raw_cal, y_cal)
    return ViewModel(
        view=view,
        model_kind=model_kind,
        feature_names=names,
        preprocessor=preprocessor,
        classifier=classifier,
        calibrator=calibrator,
        seed=int(seed),
        label_col=label_col,
        id_column=resolved_id,
    )


def predict_view_table(
    model: ViewModel, feature_table: pl.DataFrame, probability_column: str | None = None
) -> pl.DataFrame:
    """Return key columns plus predicted probabilities for a fitted view model."""
    probabilities = model.predict_proba(feature_table)
    column = probability_column or f"p_{model.view}"
    keys = [c for c in KEY_COLUMNS if c in feature_table.columns]
    out = feature_table.select(keys).with_columns(pl.Series(name=column, values=probabilities))
    return out


def fit_seed_pair(
    feature_table: pl.DataFrame,
    labels: pl.DataFrame,
    view: str = "F",
    label_col: str = "y_t1",
    model_kind: str = PRIMARY_MODEL,
    seed_a: int = 20261215,
    seed_b: int = 20261216,
    calibration_fraction: float = 0.30,
    feature_names: tuple[str, ...] | None = None,
) -> tuple[ViewModel, ViewModel]:
    """Fit two same-view models with different seeds for seed-disagreement Z_h."""
    model_a = train_view_model(
        feature_table,
        labels,
        view=view,
        label_col=label_col,
        model_kind=model_kind,
        seed=seed_a,
        calibration_fraction=calibration_fraction,
        feature_names=feature_names,
    )
    model_b = train_view_model(
        feature_table,
        labels,
        view=view,
        label_col=label_col,
        model_kind=model_kind,
        seed=seed_b,
        calibration_fraction=calibration_fraction,
        feature_names=feature_names,
    )
    return model_a, model_b


