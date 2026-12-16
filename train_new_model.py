"""Train triage and specialty models from the medical ED triage CSV.

The models use intake-time demographic, clinical, and reason-for-visit fields.
Post-intake outcomes and visit timing fields are excluded to reduce leakage.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "nhamcs_2022_ed_with_specialty_processed.csv"

NUMERIC_FEATURES = [
    "AGE", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT",
    "PAINSCALE", "HTN", "DIABTYP2", "COPD", "CHF", "CAD", "ASTHMA",
    "DEPRN", "CANCER", "TOTCHRON",
]
CATEGORICAL_FEATURES = [
    "SEX", "RACERETH", "ARREMS", "PAYTYPER", "RFV1", "INJURY",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TRIAGE_LABELS = [1, 2, 3, 4, 5]


def plot_confusion_matrix(matrix, labels, title, output_path):
    figure_size = max(6, len(labels) * 0.7)
    plt.figure(figsize=(figure_size, figure_size))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_class_counts(actual, predictions, labels, title, output_path):
    counts = pd.DataFrame({
        "Class": [str(label) for label in labels],
        "Actual": pd.Series(actual).value_counts().reindex(
            labels, fill_value=0
        ).to_numpy(),
        "Predicted": pd.Series(predictions).value_counts().reindex(
            labels, fill_value=0
        ).to_numpy(),
    }).melt(
        id_vars="Class",
        var_name="Result",
        value_name="Count",
    )
    plt.figure(figsize=(max(8, len(labels) * 0.7), 6))
    sns.barplot(data=counts, x="Class", y="Count", hue="Result")
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of cases")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_class_f1(labels, scores, title, output_path):
    results = pd.DataFrame({
        "Class": [str(label) for label in labels],
        "F1-score": scores,
    }).sort_values("F1-score")
    plt.figure(figsize=(10, max(5, len(labels) * 0.35)))
    sns.barplot(data=results, x="F1-score", y="Class", color="teal")
    plt.title(title)
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_importance(model, title, output_path):
    preprocessing = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessing.get_feature_names_out()
    importances = classifier.feature_importances_
    top_features = np.argsort(importances)[-15:]
    results = pd.DataFrame({
        "Feature": feature_names[top_features],
        "Importance": importances[top_features],
    }).sort_values("Importance")
    plt.figure(figsize=(10, max(5, len(results) * 0.35)))
    sns.barplot(data=results, x="Importance", y="Feature", color="steelblue")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def prepare_features(frame):
    features = frame[FEATURES].copy()
    # These are numeric codes, not continuous measurements.
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].apply(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
    return features


def make_model(target, training_labels):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    if target == "IMMEDR":
        counts = training_labels.value_counts()
        class_weight = {
            label: float((len(training_labels) / (len(counts) * count)) ** 0.4)
            for label, count in counts.items()
        }
        classifier = RandomForestClassifier(
            n_estimators=180,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )
    else:
        classifier = ExtraTreesClassifier(
            n_estimators=180,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier),
    ])


def make_param_grid(target):
    if target == "IMMEDR":
        return {
            "classifier__n_estimators": [0, 300],
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_leaf": [1, 2],
        }
    return {
        "classifier__n_estimators": [0, 300],
        "classifier__max_depth": [None, 20],
        "classifier__min_samples_leaf": [1, 2],
    }


def train_model(frame, target, model_file, metrics_file, task_name):
    clean = frame.dropna(subset=[target]).copy()
    labels = clean[target]
    counts = labels.value_counts()
    supported = counts[counts >= 2].index
    clean = clean[labels.isin(supported)].copy()
    y = clean[target]
    x = prepare_features(clean)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.10, random_state=54, stratify=y
    )
    model = make_model(target, y_train)
    print(
        f"Training {task_name}: {len(x_train):,} training rows, "
        f"{len(x_test):,} test rows"
    )
    search = GridSearchCV(
        model,
        param_grid=make_param_grid(target),
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    model = search.best_estimator_
    print(
        f"{task_name}: best CV macro-F1="
        f"{search.best_score_:.4f}, parameters={search.best_params_}"
    )
    predictions = model.predict(x_test)
    classes = model.named_steps["classifier"].classes_.tolist()
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    plot_file = Path(model_file).stem.replace("_model", "")
    plot_confusion_matrix(
        matrix,
        classes,
        f"{task_name} confusion matrix",
        BASE_DIR / f"{plot_file}_confusion_matrix.png",
    )
    plot_class_counts(
        y_test,
        predictions,
        classes,
        f"{task_name} actual vs predicted counts",
        BASE_DIR / f"{plot_file}_class_counts.png",
    )
    plot_class_f1(
        classes,
        f1_score(
            y_test, predictions, labels=classes, average=None, zero_division=0
        ),
        f"{task_name} F1-score by class",
        BASE_DIR / f"{plot_file}_class_f1.png",
    )
    plot_feature_importance(
        model,
        f"{task_name} top feature importances",
        BASE_DIR / f"{plot_file}_feature_importance.png",
    )

    metrics = {
        "task": task_name,
        "target": target,
        "rows_used": int(len(clean)),
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "number_of_classes": int(len(classes)),
        "grid_search": {
            "cv_folds": 3,
            "scoring": "f1_macro",
            "best_cv_macro_f1": round(float(search.best_score_), 4),
            "best_parameters": search.best_params_,
        },
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(
            y_test, predictions, average="macro"
        )), 4),
        "weighted_f1": round(float(f1_score(
            y_test, predictions, average="weighted"
        )), 4),
        "class_distribution": {
            str(key): int(value) for key, value in y.value_counts().items()
        },
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": classes,
        "confusion_matrix": matrix.tolist(),
        "note": (
            "Held-out evaluation on medical data; this is not clinical "
            "validation."
        ),
    }

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "classes": classes,
    }, BASE_DIR / model_file)
    (BASE_DIR / metrics_file).write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(
        f"{task_name}: accuracy={metrics['accuracy']}, "
        f"macro-F1={metrics['macro_f1']}"
    )
    return metrics


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Place {DATA_PATH.name} beside train_new_model.py."
        )
    data = pd.read_csv(DATA_PATH, low_memory=False)

    required = FEATURES + ["IMMEDR", "primary_specialty"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    triage_data = data[data["IMMEDR"].isin(TRIAGE_LABELS)].copy()
    specialty_data = data[
        data["primary_specialty"].notna()
        & (data["primary_specialty"].astype(str) != "Unknown")
    ].copy()

    train_model(
        triage_data,
        "IMMEDR",
        "medical_triage_model.joblib",
        "medical_triage_metrics.json",
        "Medical triage immediacy",
    )
    train_model(
        specialty_data,
        "primary_specialty",
        "medical_specialty_model.joblib",
        "medical_specialty_metrics.json",
        "Medical primary specialty",
    )


if __name__ == "__main__":
    main()
