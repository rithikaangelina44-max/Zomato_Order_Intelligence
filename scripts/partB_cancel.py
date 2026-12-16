import json
import os

import imblearn
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    LEAKAGE_REGISTER,
    build_features,
    make_model_pipeline,
    make_preprocessor,
    training_frequency_counts,
)


SEED = 42
ALPHA = 0.05
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}
def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(str(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(value) for value in row) + " |"
        )
    return "\n".join(lines)


def metric_summary(actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    hand_precision = tp / (tp + fp) if tp + fp else 0.0
    hand_recall = tp / (tp + fn) if tp + fn else 0.0
    hand_f1 = (
        2 * hand_precision * hand_recall / (hand_precision + hand_recall)
        if hand_precision + hand_recall else 0.0
    )
    assert np.isclose(hand_precision, precision)
    assert np.isclose(hand_recall, recall)
    assert np.isclose(hand_f1, f1)
    return {
        "matrix": matrix,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "hand_metrics_verified": True,
    }


def cost_per_1000(actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return float(
        (FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp)
        / len(actual) * 1000
    )


def make_imbalance_pipeline(model, freq_counts, sampler=None):
    steps = [
        (
            "build_features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocess", make_preprocessor(drop_first=True)),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return ImbalancedPipeline(steps)


def evaluate_at_threshold(actual, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    metrics = metric_summary(actual, predictions)
    metrics["cost_per_1000"] = cost_per_1000(actual, predictions)
    return metrics


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y_train = train["cancelled"].astype(int)
    y_test = test["cancelled"].astype(int)
    x_train = train.drop(columns=["cancelled"])
    x_test = test.drop(columns=["cancelled"])
    freq_counts = training_frequency_counts(train)
    fold_indices = list(CV.split(x_train, y_train))

    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    positive_rate = float(y_train.mean())
    dummy_accuracy = float((y_test == 0).mean())
    print("Positive class: cancelled = 1")
    print("Training class counts:", train_counts.to_dict())
    print("Test class counts:", test_counts.to_dict())
    print("Never-cancelled dummy test accuracy:", dummy_accuracy)
    print("No-skill PR-AUC (training positive rate):", positive_rate)

    # Show how outcome-time fields inflate a deliberately leaky test score.
    leaky_numeric = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "delivery_time_min",
        "refund_issued",
    ]
    leaky_categorical = ["city", "weather", "payment_mode"]
    leaky_preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            leaky_numeric,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            leaky_categorical,
        ),
    ])
    leaky_model = Pipeline([
        ("preprocess", leaky_preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    leaky_model.fit(train, y_train)
    leaky_test_auc = float(
        roc_auc_score(y_test, leaky_model.predict_proba(test)[:, 1])
    )

    # Use the exact same stratified folds for each candidate.
    candidates = [
        (
            "LogisticRegression default",
            make_imbalance_pipeline(
                LogisticRegression(), freq_counts
            ),
        ),
        (
            "LogisticRegression balanced",
            make_imbalance_pipeline(
                LogisticRegression(class_weight="balanced"), freq_counts
            ),
        ),
        (
            "LogisticRegression SMOTE",
            make_imbalance_pipeline(
                LogisticRegression(),
                freq_counts,
                sampler=SMOTE(random_state=SEED),
            ),
        ),
        (
            "RandomForest balanced",
            make_imbalance_pipeline(
                RandomForestClassifier(
                    n_estimators=160,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=1,
                ),
                freq_counts,
            ),
        ),
    ]
    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    positive_weight = negative_count / positive_count
    xgb_classifier = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    candidates.append((
        "XGBoost weighted",
        make_imbalance_pipeline(xgb_classifier, freq_counts),
    ))

    cv_results = []
    candidate_prototypes = {}
    for name, pipeline in candidates:
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            scoring=SCORING,
            cv=fold_indices,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        result = {
            "name": name,
            "pipeline": pipeline,
            "pr_auc_mean": float(scores["test_pr_auc"].mean()),
            "pr_auc_std": float(scores["test_pr_auc"].std(ddof=1)),
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
            "f1": float(scores["test_f1"].mean()),
            "roc_auc": float(scores["test_roc_auc"].mean()),
        }
        cv_results.append(result)
        candidate_prototypes[name] = pipeline
        print(
            name,
            "CV PR-AUC:",
            f"{result['pr_auc_mean']:.4f}",
            "+/-",
            f"{result['pr_auc_std']:.4f}",
        )

    chosen_cv = max(cv_results, key=lambda result: result["pr_auc_mean"])
    chosen_name = chosen_cv["name"]
    best_two = sorted(
        cv_results,
        key=lambda result: result["pr_auc_mean"],
        reverse=True,
    )[:2]
    top_two_difference = (
        best_two[0]["pr_auc_mean"] - best_two[1]["pr_auc_mean"]
    )
    top_two_sd = max(
        best_two[0]["pr_auc_std"], best_two[1]["pr_auc_std"]
    )
    near_tie = (
        len(best_two) == 2
        and best_two[0]["pr_auc_mean"] - best_two[1]["pr_auc_mean"]
        < max(best_two[0]["pr_auc_std"], best_two[1]["pr_auc_std"])
    )
    print("Selected by mean 5-fold PR-AUC:", chosen_name)
    print("Top-two difference below one fold SD:", near_tie)

    # Default and inverse-frequency class-weight logistic test metrics.
    logistic_test_results = {}
    five_order_examples = None
    for name, pipeline in candidates[:2]:
        fitted = clone(pipeline).fit(x_train, y_train)
        probabilities = fitted.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        result = metric_summary(y_test, predictions)
        result["probabilities"] = probabilities
        logistic_test_results[name] = result
        if name == "LogisticRegression default":
            class_predictions = fitted.predict(x_test)
            five_order_examples = [
                (
                    int(test.iloc[index]["order_id"]),
                    int(class_predictions[index]),
                    float(probabilities[index]),
                )
                for index in range(5)
            ]

    # Decision-tree complexity comparison and hand-checked root Gini.
    tree_unpruned = make_imbalance_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=SEED),
        freq_counts,
    )
    tree_unpruned.fit(x_train, y_train)
    unpruned_train_pr = average_precision_score(
        y_train, tree_unpruned.predict_proba(x_train)[:, 1]
    )
    unpruned_test_pr = average_precision_score(
        y_test, tree_unpruned.predict_proba(x_test)[:, 1]
    )
    class_shares = y_train.value_counts(normalize=True).to_numpy()
    hand_root_gini = float(1 - np.square(class_shares).sum())
    library_root_gini = float(
        tree_unpruned.named_steps["model"].tree_.impurity[0]
    )
    assert np.isclose(hand_root_gini, library_root_gini, atol=1e-9)

    tree_pruned = make_imbalance_pipeline(
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=50,
            random_state=SEED,
        ),
        freq_counts,
    )
    tree_pruned.fit(x_train, y_train)
    pruned_train_pr = average_precision_score(
        y_train, tree_pruned.predict_proba(x_train)[:, 1]
    )
    pruned_test_pr = average_precision_score(
        y_test, tree_pruned.predict_proba(x_test)[:, 1]
    )
    pruned_feature_names = tree_pruned.named_steps[
        "preprocess"
    ].get_feature_names_out()
    pruned_rules = export_text(
        tree_pruned.named_steps["model"],
        feature_names=list(pruned_feature_names),
        max_depth=4,
    ).rstrip()

    # OOF probabilities from the chosen CV approach are the only threshold
    # selection input. Test labels are not consulted until after selection.
    chosen_prototype = candidate_prototypes[chosen_name]
    oof_probabilities = cross_val_predict(
        clone(chosen_prototype),
        x_train,
        y_train,
        cv=fold_indices,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    threshold_rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        prediction = (oof_probabilities >= threshold).astype(int)
        threshold_rows.append((
            float(threshold),
            cost_per_1000(y_train, prediction),
        ))
    selected_threshold, selected_oof_cost = min(
        threshold_rows, key=lambda row: (row[1], row[0])
    )

    # Fit the chosen CV model on all training rows; now evaluate the fixed
    # training-OOF threshold on the untouched test set.
    final_cancel_pipeline = clone(chosen_prototype).fit(x_train, y_train)
    test_probabilities = final_cancel_pipeline.predict_proba(x_test)[:, 1]
    selected_test_metrics = evaluate_at_threshold(
        y_test, test_probabilities, selected_threshold
    )
    default_test_metrics = evaluate_at_threshold(
        y_test, test_probabilities, 0.5
    )

    # Use XGBoost for the required additive SHAP explanation even if another
    # approach wins the cross-validation comparison.
    if chosen_name == "XGBoost weighted":
        shap_pipeline = final_cancel_pipeline
    else:
        shap_pipeline = make_imbalance_pipeline(
            clone(xgb_classifier), freq_counts
        ).fit(x_train, y_train)
    shap_features = build_features(x_test, freq_counts)
    shap_encoded = shap_pipeline.named_steps["preprocess"].transform(
        shap_features
    )
    shap_model = shap_pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(shap_model, model_output="raw")
    shap_values = explainer.shap_values(shap_encoded)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    feature_names = shap_pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()
    global_importance = np.mean(np.abs(shap_values), axis=0)
    top_feature_indices = np.argsort(global_importance)[::-1][:5]
    shap_top_five = [
        (str(feature_names[index]), float(global_importance[index]))
        for index in top_feature_indices
    ]

    shap_probabilities = shap_pipeline.predict_proba(x_test)[:, 1]
    risk_order = np.argsort(shap_probabilities)
    selected_indices = [
        int(risk_order[-1]),
        int(risk_order[len(risk_order) // 2]),
        int(risk_order[0]),
    ]
    shap_base = np.asarray(explainer.expected_value).reshape(-1)
    base_value = float(shap_base[-1])
    shap_cases = []
    shap_raw_margin = shap_model.predict(
        shap_encoded, output_margin=True
    )
    for label, index in zip(
        ["Highest risk", "Near-median risk", "Lowest risk"],
        selected_indices,
    ):
        contributions = shap_values[index]
        assert np.isclose(
            base_value + contributions.sum(),
            shap_raw_margin[index],
            atol=1e-4,
        )
        top_three = sorted(
            zip(feature_names, contributions),
            key=lambda pair: abs(pair[1]),
            reverse=True,
        )[:3]
        shap_cases.append({
            "label": label,
            "order_id": int(test.iloc[index]["order_id"]),
            "probability": float(shap_probabilities[index]),
            "base": base_value,
            "contributions": [
                (str(name), float(value)) for name, value in top_three
            ],
            "margin": float(shap_raw_margin[index]),
        })

    cancel_model_path = "models/cancel_pipeline.joblib"
    joblib.dump(final_cancel_pipeline, cancel_model_path, compress=3)
    cancel_model_size = os.path.getsize(cancel_model_path) / (1024 * 1024)
    assert cancel_model_size < 25
    with open("models/cancel_threshold.json", "w", encoding="utf-8") as file:
        json.dump({
            "threshold": float(selected_threshold),
            "selection": "minimum expected cost from training out-of-fold probabilities",
            "false_negative_cost_inr": FALSE_NEGATIVE_COST,
            "false_positive_cost_inr": FALSE_POSITIVE_COST,
            "oof_cost_inr_per_1000": float(selected_oof_cost),
        }, file, indent=2)

    class_metrics_rows = []
    for name, metrics in logistic_test_results.items():
        class_metrics_rows.append((
            name,
            str(metrics["matrix"].tolist()),
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}",
        ))
    cv_table = markdown_table(
        [
            "Approach",
            "Precision",
            "Recall",
            "F1",
            "PR-AUC",
            "PR-AUC fold SD",
            "ROC-AUC",
        ],
        [[
            result["name"],
            f"{result['precision']:.4f}",
            f"{result['recall']:.4f}",
            f"{result['f1']:.4f}",
            f"{result['pr_auc_mean']:.4f}",
            f"{result['pr_auc_std']:.4f}",
            f"{result['roc_auc']:.4f}",
        ] for result in cv_results],
    )
    threshold_table = markdown_table(
        ["Threshold", "OOF cost (INR per 1,000 orders)"],
        [[f"{threshold:.2f}", f"{cost:.2f}"]
         for threshold, cost in threshold_rows],
    )
    threshold_comparison = markdown_table(
        ["Threshold", "Cost/1,000 INR", "Precision", "Recall", "Confusion matrix"],
        [
            [
                f"{threshold:.2f}",
                f"{metrics['cost_per_1000']:.2f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                str(metrics["matrix"].tolist()),
            ]
            for threshold, metrics in [
                (float(selected_threshold), selected_test_metrics),
                (0.5, default_test_metrics),
            ]
        ],
    )
    leakage_rows = [
        (
            column,
            (
                "Observed after the order outcome; unavailable at prediction "
                "time and excluded to prevent leakage."
            )
            if column in {"delivery_time_min", "refund_issued"}
            else reason,
        )
        for column, reason in LEAKAGE_REGISTER
    ]
    leakage_table = markdown_table(["Excluded columns", "Reason"], leakage_rows)
    shap_table = markdown_table(
        ["Feature", "Mean absolute SHAP value"],
        [[name, f"{value:.6f}"] for name, value in shap_top_five],
    )
    shap_case_rows = []
    for case in shap_cases:
        contributions = "; ".join(
            f"{name}: {value:+.5f}"
            for name, value in case["contributions"]
        )
        shap_case_rows.append((
            case["label"],
            case["order_id"],
            f"{case['probability']:.4f}",
            f"{case['base']:.5f}",
            contributions,
            f"{case['margin']:.5f}",
        ))
    tree_table = markdown_table(
        ["Tree", "Train PR-AUC", "Test PR-AUC"],
        [
            ["Unpruned", f"{unpruned_train_pr:.4f}", f"{unpruned_test_pr:.4f}"],
            ["Pruned (depth 4, leaf 50)", f"{pruned_train_pr:.4f}", f"{pruned_test_pr:.4f}"],
        ],
    )
    logistic_table = markdown_table(
        ["Model", "Confusion matrix [[TN, FP], [FN, TP]]", "Precision", "Recall", "F1"],
        class_metrics_rows,
    )

    report = f"""# Part B — Stage 2: Cancellation risk

## Framing and imbalance

The positive class is `cancelled = 1`. Training counts are
{train_counts.to_dict()}; test counts are {test_counts.to_dict()}. The
never-cancelled dummy accuracy is {dummy_accuracy:.4f}. The no-skill
precision-recall AUC equals the training positive rate, {positive_rate:.4f}.
Accuracy hides minority-class failures, and ROC-AUC can look strong despite
poor precision on rare positives; PR-AUC focuses on precision/recall for the
cancelled class and is the selection metric.

## Leakage audit

The deliberately leaky logistic regression had test ROC-AUC
{leaky_test_auc:.4f}. `delivery_time_min` is only observed after delivery and
`refund_issued` is recorded after the outcome, so neither is available at order
time. Both are excluded from all leak-free models. `prep_time_min` is also
excluded because it is an observed post-order duration; `rider_load` is kept
because it is observable by the time the order is dispatched.

{leakage_table}

## Test-set logistic regression metrics

The following confusion-matrix hand calculations were asserted equal to the
scikit-learn precision, recall and F1 values.

{logistic_table}

Five default-logistic predictions are shown as (order id, class at 0.5,
positive probability); they demonstrate that a class label is not a
probability:

{five_order_examples}

## Stratified 5-fold comparison

All approaches use the same `StratifiedKFold(n_splits=5, shuffle=True,
random_state=42)` splits. The SMOTE step is inside an
`imblearn.pipeline.Pipeline`, so it is fit only on each training fold. The
test set is never resampled or used for selection.

{cv_table}

The chosen approach is **{chosen_name}**, selected by its highest mean
cross-validated PR-AUC ({chosen_cv['pr_auc_mean']:.4f}). The top two are
{best_two[0]['name']} and {best_two[1]['name']}; their mean difference is
{top_two_difference:.4f}, compared with a top-two fold standard deviation of
{top_two_sd:.4f}. This is
{"a near-tie; the highest mean PR-AUC still wins" if near_tie else
 "not within one fold standard deviation"}.

## Tree pruning

The hand-computed root Gini impurity is {hand_root_gini:.8f}; the tree reports
{library_root_gini:.8f}; the assertion within 1e-9 passed.

{tree_table}

The train-test PR-AUC gap changed from
{unpruned_train_pr - unpruned_test_pr:.4f} (unpruned) to
{pruned_train_pr - pruned_test_pr:.4f} (pruned).

Pruned tree rules (depth at most four):

```text
{pruned_rules}
```

## Business-cost threshold

False negatives cost INR {FALSE_NEGATIVE_COST}; false positives cost INR
{FALSE_POSITIVE_COST}. Threshold selection used only training out-of-fold
probabilities, sweeping 0.05 to 0.95 in increments of 0.01. The selected
threshold is {selected_threshold:.2f}; its OOF cost was
INR {selected_oof_cost:.2f} per 1,000 orders.

{threshold_table}

Applying the fixed threshold and, for comparison, 0.5 to the test set:

{threshold_comparison}

The threshold is stored in `models/cancel_threshold.json`.

## SHAP explanation

The XGBoost tree explainer reports raw-margin contributions; for each example,
base value plus all feature SHAP values was asserted to equal the raw log-odds
margin within 1e-4.

{shap_table}

{markdown_table(
    ["Test order", "Order ID", "Risk probability", "Base value",
     "Top three signed contributions", "Raw margin"],
    shap_case_rows,
)}

{" ".join(
    f"{case['label']} order {case['order_id']} has a model risk of "
    f"{case['probability']:.1%}; the largest drivers are "
    + ", ".join(name for name, _ in case["contributions"]) + "."
    for case in shap_cases
)}

## Saved model

The selected pipeline is `{chosen_name}` with `build_features` as its first
step. `models/cancel_pipeline.joblib` is {cancel_model_size:.2f} MB; the saved
threshold contains the explicit business costs. Models should only be loaded
from trusted project artifacts.
"""
    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as file:
        file.write(report)

    print("Chosen cancellation model:", chosen_name)
    print("Chosen threshold:", selected_threshold)
    print("Test cost at selected threshold:", selected_test_metrics["cost_per_1000"])
    print("SHAP global top features:", shap_top_five)
    print("Saved model size (MB):", cancel_model_size)
    print("Cancellation report saved.")


if __name__ == "__main__":
    main()
