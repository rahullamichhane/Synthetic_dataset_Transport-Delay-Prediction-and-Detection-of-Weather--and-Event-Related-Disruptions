"""Entry point for the real-data TTC delay study (real data only).

Pipeline
--------
1. Load the real TTC bus/streetcar/subway delay records (2024) joined with real
   weather and public-holiday event features.
2. Chronological train/test split (earlier 2/3 -> train, later 1/3 -> test).
3. Train six imbalance-aware models plus a majority-class baseline.
4. Report accuracy *and* balanced accuracy, macro F1, specificity, ROC-AUC and
   precision-recall (PR-AUC).
5. Leave-one-group-out ablation (weather / event / time).
6. Save every table and figure to ``output/``.

No synthetic data is used anywhere in this pipeline.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from src.ablation import run_ablation
from src.data_real import ALL_FEATURES, DATASET_YEAR, TARGET, load_dataset
from src.metrics import curve_data
from src.models import (
    MODEL_NAMES,
    save_pipeline,
    train_and_evaluate,
    train_majority_baseline,
)
from src.preprocessing import build_preprocessor, chronological_split

OUTPUT_DIR = Path("output")
MODELS_DIR = OUTPUT_DIR / "models"
TABLES_DIR = OUTPUT_DIR / "tables"
IMAGES_DIR = OUTPUT_DIR / "images"


def _ensure_dirs() -> None:
    for d in [OUTPUT_DIR, MODELS_DIR, TABLES_DIR, IMAGES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _metrics_row(name: str, m: dict) -> dict:
    return {
        "Model": name,
        "Accuracy": round(m["accuracy"], 4),
        "Balanced Accuracy": round(m["balanced_accuracy"], 4),
        "Precision": round(m["precision"], 4),
        "Recall": round(m["recall"], 4),
        "Specificity": round(m["specificity"], 4),
        "F1": round(m["f1"], 4),
        "Macro F1": round(m["macro_f1"], 4),
        "ROC-AUC": round(m["roc_auc"], 4) if pd.notna(m["roc_auc"]) else None,
        "PR-AUC": round(m["pr_auc"], 4) if pd.notna(m["pr_auc"]) else None,
    }


def _save_dataset_summary(df: pd.DataFrame) -> None:
    total = len(df)
    delayed = int(df[TARGET].sum())
    summary = pd.DataFrame(
        [
            {"metric": "records", "value": total},
            {"metric": "delayed_records", "value": delayed},
            {"metric": "delayed_rate", "value": round(delayed / total, 4)},
            {"metric": "date_start", "value": str(df["timestamp"].min())},
            {"metric": "date_end", "value": str(df["timestamp"].max())},
            {"metric": "n_route_ids", "value": int(df["route_id"].nunique())},
        ]
    )
    summary.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)

    by_mode = (
        df.groupby("route_type")[TARGET].agg(["size", "mean"]).reset_index()
        .rename(columns={"mean": "delayed_rate"})
    )
    by_mode["delayed_rate"] = by_mode["delayed_rate"].round(4)
    by_mode.to_csv(TABLES_DIR / "delay_by_route_type.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(x="route_type", hue=TARGET, data=df, ax=ax, palette="Set2")
    ax.set_title("Delay label distribution by transport mode (real TTC data)")
    ax.set_xlabel("Mode")
    ax.set_ylabel("Records")
    fig.savefig(IMAGES_DIR / "delay_by_route_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    df[TARGET].value_counts().sort_index().plot(
        kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"]
    )
    ax.set_title("Delay label distribution (0 = on time, 1 = delayed)")
    ax.set_xlabel("Delay label")
    ax.set_ylabel("Records")
    ax.set_xticklabels(["On time", "Delayed"], rotation=0)
    fig.savefig(IMAGES_DIR / "delay_label_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_comparison(results: dict, baseline: dict) -> pd.DataFrame:
    rows = [_metrics_row(name, m) for name, m in results.items()]
    rows.append(_metrics_row("Majority-class baseline", baseline))
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

    plot_df = df[df["Model"] != "Majority-class baseline"].set_index("Model")
    metrics = ["Balanced Accuracy", "Macro F1", "ROC-AUC", "PR-AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, metric in zip(axes.flat, metrics):
        d = plot_df[metric].dropna().sort_values()
        sns.barplot(x=d.values, y=d.index, ax=ax, palette="viridis", hue=d.index, legend=False)
        ax.set_title(metric)
        ax.set_xlim(0, 1)
    fig.suptitle("Model comparison on real TTC data (chronological test set)")
    fig.savefig(IMAGES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


def _save_model_details(name, y_test, y_pred, y_prob) -> None:
    safe = name.lower().replace(" ", "_")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, ax=ax, cmap="Blues", values_format="d"
    )
    ax.set_title(f"Confusion matrix - {name}")
    fig.savefig(IMAGES_DIR / f"confusion_matrix_{safe}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if y_prob is not None and pd.notna(y_prob).all():
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
        ax.set_title(f"ROC curve - {name}")
        fig.savefig(IMAGES_DIR / f"roc_curve_{safe}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        curves = curve_data(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(curves["recall"], curves["precision"], color="#1f77b4")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall curve - {name}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.savefig(IMAGES_DIR / f"pr_curve_{safe}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _save_ablation(ablation_df: pd.DataFrame) -> None:
    ablation_df.to_csv(TABLES_DIR / "ablation.csv", index=False)
    d = ablation_df.set_index("config")
    fig, ax = plt.subplots(figsize=(9, 5))
    d[["macro_f1", "balanced_accuracy"]].plot(kind="bar", ax=ax, rot=20)
    ax.set_title("Leave-one-group-out ablation (macro F1 / balanced accuracy)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    fig.savefig(IMAGES_DIR / "ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("  Public Transport Delay Detection - REAL Toronto (TTC) open data")
    print("  Essential for Data Science - ML Project")
    print("=" * 72)

    _ensure_dirs()

    # 1. Real dataset -------------------------------------------------------- #
    df = load_dataset(DATASET_YEAR)
    print(f"[1/5] Loaded {len(df):,} real TTC records "
          f"({df[TARGET].mean():.1%} delayed).")
    _save_dataset_summary(df)

    # 2. Chronological split ------------------------------------------------- #
    X_train, X_test, y_train, y_test, tr_end, te_start = chronological_split(df)
    print(f"[2/5] Chronological split: train < {tr_end}, test >= {te_start}")
    print(f"      train={len(X_train):,}  test={len(X_test):,}")

    # 3. Train models + baseline -------------------------------------------- #
    print("[3/5] Training models (imbalance-aware)...")
    preprocessor = build_preprocessor(ALL_FEATURES)
    results: dict = {}
    prob_by_model: dict = {}
    pred_by_model: dict = {}
    pipelines: dict = {}

    _, base_metrics = train_majority_baseline(
        preprocessor, X_train, y_train, X_test, y_test
    )
    print(f"      Majority baseline accuracy={base_metrics['accuracy']:.4f}")

    for name in MODEL_NAMES:
        pipeline, metrics = train_and_evaluate(
            name, preprocessor, X_train, y_train, X_test, y_test
        )
        pipelines[name] = pipeline
        results[name] = metrics
        pred_by_model[name] = pipeline.predict(X_test)
        clf = pipeline.named_steps["classifier"]
        prob_by_model[name] = (
            pipeline.predict_proba(X_test)[:, 1]
            if hasattr(clf, "predict_proba")
            else None
        )
        print(f"      {name:24s} Acc={metrics['accuracy']:.4f} "
              f"BalAcc={metrics['balanced_accuracy']:.4f} "
              f"MacroF1={metrics['macro_f1']:.4f} ROC={metrics['roc_auc']:.4f}")

    # 4. Tables + figures ---------------------------------------------------- #
    _save_comparison(results, base_metrics)
    for name, pipeline in pipelines.items():
        save_pipeline(pipeline, MODELS_DIR / f"{name.lower().replace(' ', '_')}.pkl")
    save_pipeline(preprocessor, MODELS_DIR / "preprocessor.pkl")
    for name in MODEL_NAMES:
        _save_model_details(name, y_test, pred_by_model[name], prob_by_model[name])
    print("[4/5] Saved comparison table + figures to output/.")

    # 5. Ablation ------------------------------------------------------------ #
    best_model = max(results, key=lambda k: results[k]["macro_f1"])
    print(f"[5/5] Ablation study using best model: {best_model}")
    _save_ablation(run_ablation(df, best_model))

    print("\n" + "=" * 72)
    print("All outputs saved to output/:")
    print(f"  {TABLES_DIR}/   model_comparison.csv, ablation.csv, dataset_summary.csv")
    print(f"  {IMAGES_DIR}/   comparison, confusion/ROC/PR curves, ablation")
    print(f"  {MODELS_DIR}/   trained pipelines (.pkl)")
    print("=" * 72)


if __name__ == "__main__":
    main()