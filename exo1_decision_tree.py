import json
import os
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

OUT_DIR = r"C:\Users\PC\Documents\tp_ai_cyber\prepared_data"
SEED = 42


def load_prepared(choice, out_dir=OUT_DIR):
    dataset_dir = os.path.join(out_dir, choice)

    X_train = pd.read_pickle(os.path.join(dataset_dir, "X_train.pkl"))
    X_test = pd.read_pickle(os.path.join(dataset_dir, "X_test.pkl"))

    yb_train = pd.read_pickle(os.path.join(dataset_dir, "yb_train.pkl"))
    yb_test = pd.read_pickle(os.path.join(dataset_dir, "yb_test.pkl"))
    ym_train = pd.read_pickle(os.path.join(dataset_dir, "ym_train.pkl"))
    ym_test = pd.read_pickle(os.path.join(dataset_dir, "ym_test.pkl"))

    with open(os.path.join(dataset_dir, "random_sets.json"), "r", encoding="utf-8") as f:
        random_sets = {int(k): v for k, v in json.load(f).items()}

    return {
        "X_train": X_train,
        "X_test": X_test,
        "yb_train": yb_train,
        "yb_test": yb_test,
        "ym_train": ym_train,
        "ym_test": ym_test,
        "random_sets": random_sets,
    }


def evaluate_dt(y_true, y_pred, y_proba=None):
    is_binary = len(np.unique(y_true)) == 2
    avg = "binary" if is_binary else "macro"

    res = {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "rec": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

    if is_binary:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        res["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        res["detection_rate"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if y_proba is not None:
            res["roc_auc"] = roc_auc_score(y_true, y_proba)
            res["pr_auc"] = average_precision_score(y_true, y_proba)
    else:
        cm = confusion_matrix(y_true, y_pred)
        fp_total = cm.sum(axis=0) - np.diag(cm)
        tn_total = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
        fpr_per_class = np.where((fp_total + tn_total) > 0, fp_total / (fp_total + tn_total), 0.0)
        res["fpr"] = float(np.mean(fpr_per_class))

    return res


def run_part1_random8(X_train, X_test, y_train, y_test, random_sets, max_depth=15):
    rows = []
    for seed_k, cols in random_sets.items():
        valid_cols = [c for c in cols if c in X_train.columns]
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            random_state=SEED,
        )
        clf.fit(X_train[valid_cols], y_train)
        y_pred = clf.predict(X_test[valid_cols])

        y_proba = None
        if len(np.unique(y_train)) == 2 and hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_test[valid_cols])[:, 1]

        m = evaluate_dt(y_test, y_pred, y_proba=y_proba)
        m["seed"] = seed_k
        rows.append(m)

    df_res = pd.DataFrame(rows)
    mean_s = df_res.drop(columns=["seed"]).mean(numeric_only=True)
    std_s = df_res.drop(columns=["seed"]).std(numeric_only=True)
    return df_res, mean_s, std_s


data = load_prepared("cic")
X_train, X_test = data["X_train"], data["X_test"]
yb_train, yb_test = data["yb_train"], data["yb_test"]
ym_train, ym_test = data["ym_train"], data["ym_test"]
random_sets = data["random_sets"]

for task_name, (y_tr, y_te) in [
    ("Tâche A (Binaire)", (yb_train, yb_test)),
    ("Tâche B (Multi-classe)", (ym_train, ym_test)),
]:
    _, mean_s, std_s = run_part1_random8(X_train, X_test, y_tr, y_te, random_sets, max_depth=15)
    print(f"\n=== Random 8 (5 seeds) — {task_name} ===")
    for metric in mean_s.index:
        print(f"  {metric:15s}: {mean_s[metric]:.4f} ± {std_s[metric]:.4f}")


def run_part2_top8(X_train, X_test, y_train, y_test, max_depth=15, top_k=8):
    # 1. Train on all features (train split only)
    full_clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        random_state=SEED,
    )
    full_clf.fit(X_train, y_train)

    # 2. Rank features by feature_importances_ and select the Top 8
    importances = pd.Series(full_clf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    top8_cols = importances.head(top_k).index.tolist()

    # 3. Retrain on Top 8 features only and evaluate on X_test[top8_cols]
    top_clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        random_state=SEED,
    )
    top_clf.fit(X_train[top8_cols], y_train)
    y_pred = top_clf.predict(X_test[top8_cols])

    # Extract positive-class probabilities for binary evaluation
    y_proba = None
    if len(np.unique(y_train)) == 2 and hasattr(top_clf, "predict_proba"):
        y_proba = top_clf.predict_proba(X_test[top8_cols])[:, 1]

    metrics = evaluate_dt(y_test, y_pred, y_proba=y_proba)
    return top8_cols, importances, top_clf, metrics


# Run Top 8 evaluation for both binary and multiclass tasks
for task_name, (y_tr, y_te) in [
    ("Task A (Binary)", (yb_train, yb_test)),
    ("Task B (Multiclass)", (ym_train, ym_test)),
]:
    top8_cols, imp, _, top_m = run_part2_top8(X_train, X_test, y_tr, y_te, max_depth=15, top_k=8)
    print(f"\n=== Top 8 (Importance) — {task_name} ===")
    print("Top 8 features:", top8_cols)
    for k, v in top_m.items():
        print(f"  {k:15s}: {v:.4f}")


def run_dt_additions(X_train, X_test, y_train, y_test, top8_cols, max_depth=15, is_multiclass=False):
    print("\n--- Criterion & class_weight comparison (on Top 8) ---")
    models_cache = {}
    # Compare split criteria and class weighting options on the Top 8 features
    for crit in ["gini", "entropy"]:
        for cw in [None, "balanced"]:
            clf = DecisionTreeClassifier(
                criterion=crit,
                max_depth=max_depth,
                class_weight=cw,
                random_state=SEED,
            )
            clf.fit(X_train[top8_cols], y_train)
            y_pred = clf.predict(X_test[top8_cols])

            # Compute probabilities only for binary classification
            y_proba = None
            if not is_multiclass and hasattr(clf, "predict_proba"):
                y_proba = clf.predict_proba(X_test[top8_cols])[:, 1]

            m = evaluate_dt(y_test, y_pred, y_proba=y_proba)
            models_cache[(crit, cw)] = (clf, y_pred, m)

            print(
                f"crit={crit:7s} | cw={str(cw):8s} -> "
                f"acc={m['acc']:.4f} | f1_macro={m['f1_macro']:.4f} | "
                f"f1_weighted={m['f1_weighted']:.4f} | fpr={m['fpr']:.4f} | "
                f"depth={clf.get_depth()} | leaves={clf.get_n_leaves()}"
            )

    # Display detailed per-class metrics for the balanced multiclass model
    if is_multiclass:
        _, y_pred_bal, _ = models_cache[("gini", "balanced")]
        print("\n--- Per-class report (Multiclass, Top 8, gini, class_weight='balanced') ---")
        rep = classification_report(y_test, y_pred_bal, output_dict=True, zero_division=0)
        df_rep = pd.DataFrame(rep).T.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
        print(df_rep[["precision", "recall", "f1-score", "support"]].round(4))

    # Print top levels of the default Gini tree rules
    best_clf, _, _ = models_cache[("gini", None)]
    print("\n--- Tree decision rules (max displayed depth = 3) ---")
    print(export_text(best_clf, feature_names=top8_cols, max_depth=3))


# Run DT additions on Task A (binary) and Task B (multiclass) using their respective Top 8 sets
top8_a, _, _, _ = run_part2_top8(X_train, X_test, yb_train, yb_test, max_depth=15, top_k=8)
print("\n================ DT ADDITIONS — TASK A (BINARY) ================")
run_dt_additions(X_train, X_test, yb_train, yb_test, top8_a, max_depth=15, is_multiclass=False)

top8_b, _, _, _ = run_part2_top8(X_train, X_test, ym_train, ym_test, max_depth=15, top_k=8)
print("\n================ DT ADDITIONS — TASK B (MULTICLASS) ================")
run_dt_additions(X_train, X_test, ym_train, ym_test, top8_b, max_depth=15, is_multiclass=True)

