"""Classification metrics shared by the suite evaluator and comparison report."""

try:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - fallback for lightweight environments without scikit-learn
    _HAS_SKLEARN = False


def _roc_auc_fallback(y_true_list: list[int], y_score_list: list[float]) -> float | None:
    n_pos = sum(1 for y in y_true_list if y == 1)
    n_neg = len(y_true_list) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(y_score_list, y_true_list), key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        pos_in_tie = sum(1 for k in range(i, j + 1) if paired[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j + 1
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def evaluate_predictions(y_true, y_pred, y_score):
    if not len(y_true):
        return {key: None for key in (
            "accuracy", "precision", "recall", "f1", "fpr", "fnr",
            "balanced_accuracy", "auroc", "majority_accuracy", "positive_rate",
        )} | {"n": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}
    if _HAS_SKLEARN:
        tn, fp, fn, tp = (
            int(value) for value in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        )
        positives, negatives = tp + fn, tn + fp
        recall = recall_score(y_true, y_pred, zero_division=0) if positives else None
        fpr = fp / negatives if negatives else None
        return {
            "n": len(y_true), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall) if recall is not None else None,
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "fpr": fpr, "fnr": fn / positives if positives else None,
            "balanced_accuracy": (recall + 1 - fpr) / 2 if positives and negatives else None,
            "auroc": float(roc_auc_score(y_true, y_score)) if positives and negatives else None,
            "majority_accuracy": max(positives, negatives) / len(y_true),
            "positive_rate": (tp + fp) / len(y_true),
        }

    yt = [int(v) for v in y_true]
    yp = [int(v) for v in y_pred]
    ys = [float(v) for v in y_score]
    tp = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 0)
    positives, negatives = tp + fn, tn + fp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / positives if positives else None
    rec_for_f1 = tp / positives if positives else 0.0
    f1 = (2 * precision * rec_for_f1 / (precision + rec_for_f1)) if (precision + rec_for_f1) else 0.0
    fpr = fp / negatives if negatives else None
    return {
        "n": len(yt), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": float((tp + tn) / len(yt)),
        "precision": float(precision),
        "recall": float(recall) if recall is not None else None,
        "f1": float(f1),
        "fpr": fpr, "fnr": fn / positives if positives else None,
        "balanced_accuracy": (recall + 1 - fpr) / 2 if (recall is not None and fpr is not None) else None,
        "auroc": _roc_auc_fallback(yt, ys),
        "majority_accuracy": max(positives, negatives) / len(yt),
        "positive_rate": (tp + fp) / len(yt),
    }
