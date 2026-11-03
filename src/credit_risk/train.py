"""CLI experiment; avoids importing serialized models from untrusted sources."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .data import load_resolved_loans
from .model import make_pipeline


def run(data_path: str, output: str, seed: int = 42) -> dict:
    X, y, info = load_resolved_loans(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = make_pipeline()
    model.fit(X_train, y_train)
    score = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, score)
    results = {
        "study_type": "historical resolved-loan classification, NOT prospective underwriting",
        "source": str(Path(data_path).name),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "base_rate_test": round(float(y_test.mean()), 6),
        "roc_auc": round(float(roc_auc_score(y_test, score)), 6),
        "average_precision": round(float(average_precision_score(y_test, score)), 6),
        "brier_score": round(float(brier_score_loss(y_test, score)), 6),
        "confusion_matrix_threshold_0_5": confusion_matrix(
            y_test, score >= 0.5
        ).tolist(),
        "dataset": info,
        "caveats": [
            "Single issue-quarter source: no out-of-time validation",
            "Resolved-only outcome-selection bias",
            "No causal, fairness, or deployment validation",
            "Features are a conservative allowlist but require final timestamp audit",
        ],
    }
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label="Logistic regression")
    ax.axhline(y_test.mean(), ls="--", label="Positive class prevalence")
    ax.set(
        xlabel="Recall (Charged Off)",
        ylabel="Precision (Charged Off)",
        title="Holdout precision–recall curve",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "precision_recall.png", dpi=180)
    plt.close(fig)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to supplied original raw CSV")
    p.add_argument("--output", default="reports/latest")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    results = run(args.data, args.output, args.seed)
    print(
        json.dumps(
            {
                k: results[k]
                for k in [
                    "train_rows",
                    "test_rows",
                    "base_rate_test",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
