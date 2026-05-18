from argparse import ArgumentParser
from pathlib import Path
import json
import pickle
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


CLASSIFIERS = ("logreg", "linearsvm")
SELECTION_METRICS = ("balanced_acc", "f1", "accuracy", "precision", "recall")


def parse_args():
    parser = ArgumentParser(
        "Train/evaluate an offline classifier on extracted event-level features"
    )
    parser.add_argument("--feature_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--classifier", type=str, choices=CLASSIFIERS, required=True)
    parser.add_argument("--c_values", type=str, default="0.01,0.1,1,10,100")
    parser.add_argument("--class_weight", type=str, default="none")
    parser.add_argument("--max_iter", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--select_metric",
        type=str,
        choices=SELECTION_METRICS,
        default="balanced_acc",
        help="Validation metric used to pick the best hyperparameter setting.",
    )
    parser.add_argument(
        "--tune_threshold",
        type=int,
        default=1,
        help="1: tune threshold on validation set, 0: use the classifier default.",
    )
    parser.add_argument(
        "--threshold_points",
        type=int,
        default=401,
        help="Number of threshold points for validation search.",
    )
    return parser.parse_args()


def load_npz_split(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D X in {path}, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"Expected 1D y in {path}, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Mismatched lengths in {path}: X={X.shape}, y={y.shape}")
    return X, y


def parse_c_values(raw: str) -> List[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip() != ""]
    if len(values) == 0:
        raise ValueError("No valid C values parsed from --c_values")
    return values


def parse_class_weight(raw: str):
    if raw.lower() == "none":
        return None
    if raw.lower() == "balanced":
        return "balanced"
    raise ValueError("--class_weight must be 'none' or 'balanced'")


def build_classifier(
    classifier_type: str,
    c_value: float,
    class_weight,
    max_iter: int,
    seed: int,
):
    if classifier_type == "logreg":
        return LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=seed,
            solver="liblinear",
        )
    if classifier_type == "linearsvm":
        return LinearSVC(
            C=c_value,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=seed,
        )
    raise ValueError(f"Unsupported classifier type: {classifier_type}")


def get_scores(model, X: np.ndarray) -> Tuple[np.ndarray, str, float]:
    if hasattr(model, "decision_function"):
        return model.decision_function(X), "decision", 0.0
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], "probability", 0.5
    raise ValueError("Model does not expose decision_function or predict_proba")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def find_best_threshold(
    scores: np.ndarray, y_true: np.ndarray, n_points: int, metric_name: str
) -> Tuple[float, Dict[str, float]]:
    if scores.size == 0:
        return 0.0, {metric_name: 0.0}

    smin = float(scores.min())
    smax = float(scores.max())
    if smin == smax:
        pred = np.zeros_like(y_true, dtype=np.int64)
        metrics = compute_metrics(y_true, pred)
        return 0.0, metrics

    thresholds = np.linspace(smin, smax, num=n_points, dtype=np.float64)
    thresholds = np.unique(np.concatenate([thresholds, np.array([0.0], dtype=np.float64)]))

    best_thr = 0.0
    best_metrics = None
    best_score = -1.0
    for thr in thresholds:
        pred = (scores >= thr).astype(np.int64)
        metrics = compute_metrics(y_true, pred)
        score = metrics[metric_name]
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_metrics = metrics

    return best_thr, best_metrics


def make_confusion_figure(output_path: Path, classifier_name: str, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Neg", "Pos"])
    disp.plot()
    plt.title(f"{classifier_name} Confusion Matrix (Test)")
    plt.savefig(output_path)
    plt.close()
    return cm


def main():
    args = parse_args()
    feature_dir = Path(args.feature_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = feature_dir / "features_train.npz"
    val_path = feature_dir / "features_val.npz"
    test_path = feature_dir / "features_test.npz"

    X_train, y_train = load_npz_split(train_path)
    X_val, y_val = load_npz_split(val_path)
    X_test, y_test = load_npz_split(test_path)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    c_values = parse_c_values(args.c_values)
    class_weight = parse_class_weight(args.class_weight)

    tuning_rows: List[Dict[str, float]] = []
    models = {}
    score_kind = None

    for c_value in c_values:
        clf = build_classifier(
            classifier_type=args.classifier,
            c_value=c_value,
            class_weight=class_weight,
            max_iter=args.max_iter,
            seed=args.seed,
        )
        clf.fit(X_train_s, y_train)
        val_scores, current_score_kind, default_threshold = get_scores(clf, X_val_s)
        score_kind = current_score_kind

        if args.tune_threshold == 1:
            threshold, val_metrics = find_best_threshold(
                val_scores,
                y_val,
                n_points=args.threshold_points,
                metric_name=args.select_metric,
            )
        else:
            threshold = float(default_threshold)
            val_pred = (val_scores >= threshold).astype(np.int64)
            val_metrics = compute_metrics(y_val, val_pred)

        tuning_rows.append(
            {
                "classifier": args.classifier,
                "C": c_value,
                "threshold": threshold,
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_acc": val_metrics["balanced_acc"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
            }
        )
        models[c_value] = (clf, threshold)

    tune_df = pd.DataFrame(tuning_rows).sort_values(
        by=[f"val_{args.select_metric}", "val_f1", "C"],
        ascending=[False, False, True],
    )
    tune_df.to_csv(output_dir / "tuning.csv", index=False)

    best_row = tune_df.iloc[0]
    best_c = float(best_row["C"])
    best_clf, best_threshold = models[best_c]

    test_scores, _, _ = get_scores(best_clf, X_test_s)
    test_pred = (test_scores >= best_threshold).astype(np.int64)
    test_metrics = compute_metrics(y_test, test_pred)

    cm = make_confusion_figure(
        output_dir / "confusion_matrix_test.png",
        args.classifier,
        y_test,
        test_pred,
    )

    metrics_out = {
        "classifier": args.classifier,
        "score_kind": score_kind,
        "selection_metric": args.select_metric,
        "best_C": best_c,
        "best_threshold": float(best_threshold),
        "class_weight": "none" if class_weight is None else str(class_weight),
        "n_train": int(X_train.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_test.shape[0]),
        "train_pos": int((y_train == 1).sum()),
        "train_neg": int((y_train == 0).sum()),
        "val_pos": int((y_val == 1).sum()),
        "val_neg": int((y_val == 0).sum()),
        "test_pos": int((y_test == 1).sum()),
        "test_neg": int((y_test == 0).sum()),
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "cm_tn": int(cm[0, 0]),
        "cm_fp": int(cm[0, 1]),
        "cm_fn": int(cm[1, 0]),
        "cm_tp": int(cm[1, 1]),
    }
    pd.DataFrame([metrics_out]).to_csv(output_dir / "score.csv", index=False)

    np.save(output_dir / "y_true_test.npy", y_test)
    np.save(output_dir / "y_pred_test.npy", test_pred)
    np.save(output_dir / "score_test.npy", test_scores)

    with open(output_dir / "model.pkl", "wb") as f:
        pickle.dump(
            {
                "classifier_type": args.classifier,
                "scaler": scaler,
                "model": best_clf,
                "threshold": best_threshold,
                "score_kind": score_kind,
            },
            f,
        )

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_dir": str(feature_dir),
                "output_dir": str(output_dir),
                "classifier": args.classifier,
                "c_values": c_values,
                "class_weight": "none" if class_weight is None else str(class_weight),
                "max_iter": args.max_iter,
                "seed": args.seed,
                "select_metric": args.select_metric,
                "tune_threshold": int(args.tune_threshold),
                "threshold_points": int(args.threshold_points),
            },
            f,
            indent=2,
        )

    print("Saved:")
    print(f"- {output_dir / 'tuning.csv'}")
    print(f"- {output_dir / 'score.csv'}")
    print(f"- {output_dir / 'confusion_matrix_test.png'}")
    print(f"- {output_dir / 'model.pkl'}")


if __name__ == "__main__":
    main()
