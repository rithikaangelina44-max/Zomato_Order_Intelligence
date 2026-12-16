import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    LEAKAGE_REGISTER,
    build_features,
    make_model_pipeline,
    make_preprocessor,
    training_frequency_counts,
)


SEED = 42
TARGET = "delivery_time_min"
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]
experiment_rows = []
run_number = 0


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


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


def record_run(
    model_name,
    data_version,
    params,
    cv_mean=None,
    cv_std=None,
    val_score=None,
    notes="",
    final=False,
    test_metrics=None,
):
    global run_number
    run_number += 1
    row = {
        "run_id": "FINAL" if final else f"R{run_number:03d}",
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True, default=str),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_score,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": notes,
    }
    if final:
        row.update({
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
        })
    experiment_rows.append(row)


def fit_validation_candidate(pipeline, x_fit, y_fit, x_val, y_val):
    fitted = clone(pipeline)
    fitted.fit(x_fit, y_fit)
    validation_rmse = rmse(y_val, fitted.predict(x_val))
    return fitted, validation_rmse


def search_grid_family(
    name,
    base_pipeline,
    parameter_grid,
    x_fit,
    y_fit,
    x_val,
    y_val,
    data_version,
):
    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=CV,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    search.fit(x_fit, y_fit)

    candidate_models = []
    results = search.cv_results_
    for index, parameters in enumerate(results["params"]):
        fitted, validation_rmse = fit_validation_candidate(
            base_pipeline.set_params(**parameters),
            x_fit,
            y_fit,
            x_val,
            y_val,
        )
        cv_mean = -float(results["mean_test_score"][index])
        cv_std = float(results["std_test_score"][index])
        record_run(
            name,
            data_version,
            parameters,
            cv_mean=cv_mean,
            cv_std=cv_std,
            val_score=validation_rmse,
            notes="Exhaustive grid candidate; test data not used.",
        )
        candidate_models.append({
            "name": name,
            "pipeline": fitted,
            "cv_rmse": cv_mean,
            "cv_std": cv_std,
            "val_rmse": validation_rmse,
            "params": parameters,
        })

    best_index = int(np.argmin(-results["mean_test_score"]))
    return candidate_models[best_index], candidate_models


def search_random_forest(
    base_pipeline,
    parameter_distributions,
    x_fit,
    y_fit,
    x_val,
    y_val,
    data_version,
):
    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=parameter_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    search.fit(x_fit, y_fit)

    candidate_models = []
    results = search.cv_results_
    for index, parameters in enumerate(results["params"]):
        fitted, validation_rmse = fit_validation_candidate(
            base_pipeline.set_params(**parameters),
            x_fit,
            y_fit,
            x_val,
            y_val,
        )
        cv_mean = -float(results["mean_test_score"][index])
        cv_std = float(results["std_test_score"][index])
        record_run(
            "RandomForestRegressor",
            data_version,
            parameters,
            cv_mean=cv_mean,
            cv_std=cv_std,
            val_score=validation_rmse,
            notes="Randomized-search candidate; three-fold CV.",
        )
        candidate_models.append({
            "name": "RandomForestRegressor",
            "pipeline": fitted,
            "cv_rmse": cv_mean,
            "cv_std": cv_std,
            "val_rmse": validation_rmse,
            "params": parameters,
        })

    best_index = int(np.argmin(-results["mean_test_score"]))
    return candidate_models[best_index], candidate_models


def save_experiment_log(rows):
    os.makedirs("experiments", exist_ok=True)
    pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(
        "experiments/experiment_log.csv", index=False
    )


def replace_report(report_text):
    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as file:
        file.write(report_text)


def main():
    global run_number

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    train_hash = hashlib.sha256(
        open("data/train.csv", "rb").read()
    ).hexdigest()

    y_all = train[TARGET]
    x_all = train.drop(columns=[TARGET])
    y_test = test[TARGET]
    x_test = test.drop(columns=[TARGET])
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_all,
        y_all,
        test_size=0.20,
        random_state=SEED,
    )
    freq_counts = training_frequency_counts(train)
    print("ETA training rows:", len(x_fit))
    print("ETA validation rows:", len(x_val))
    print("Restaurant frequency counts use training rows only.")

    # Reporting baseline: the training-set target mean, never a choice signal.
    baseline_prediction = np.full(len(y_test), float(y_all.mean()))
    baseline_test_rmse = rmse(y_test, baseline_prediction)
    print("Training-mean baseline test RMSE:", baseline_test_rmse)
    record_run(
        "TrainingMeanBaseline",
        train_hash,
        {"prediction": float(y_all.mean())},
        notes="Baseline; test RMSE is reported in the report only.",
    )

    candidates = []

    # Linear regression and its rank diagnostic.
    linear_pipeline = make_model_pipeline(
        LinearRegression(), freq_counts, drop_first=True
    )
    linear_cv = -cross_val_score(
        linear_pipeline,
        x_fit,
        y_fit,
        scoring="neg_root_mean_squared_error",
        cv=CV,
        n_jobs=1,
        error_score="raise",
    )
    linear_fitted, linear_val_rmse = fit_validation_candidate(
        linear_pipeline, x_fit, y_fit, x_val, y_val
    )
    linear_params = {"model": "LinearRegression"}
    record_run(
        "LinearRegression",
        train_hash,
        linear_params,
        cv_mean=float(linear_cv.mean()),
        cv_std=float(linear_cv.std(ddof=1)),
        val_score=linear_val_rmse,
    )
    candidates.append({
        "name": "LinearRegression",
        "pipeline": linear_fitted,
        "cv_rmse": float(linear_cv.mean()),
        "cv_std": float(linear_cv.std(ddof=1)),
        "val_rmse": linear_val_rmse,
        "params": linear_params,
    })

    linear_features = build_features(x_fit, freq_counts)
    encoded = linear_fitted.named_steps["preprocess"].transform(
        linear_features
    )
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    design_with_intercept = np.column_stack(
        [np.ones(len(encoded)), encoded]
    )
    design_rank = int(np.linalg.matrix_rank(design_with_intercept))
    expected_rank = design_with_intercept.shape[1]
    print(
        "Linear design rank (with intercept):",
        design_rank,
        "of",
        expected_rank,
    )
    assert design_rank == expected_rank

    linear_names = linear_fitted.named_steps[
        "preprocess"
    ].get_feature_names_out()
    linear_coefficients = linear_fitted.named_steps["model"].coef_
    largest_linear = sorted(
        zip(linear_names, linear_coefficients),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )[:3]

    # KNN: choose k only by five-fold CV on the development training split.
    knn_rows = []
    best_knn = None
    for neighbours in range(3, 32, 2):
        knn_pipeline = make_model_pipeline(
            KNeighborsRegressor(n_neighbors=neighbours, n_jobs=1),
            freq_counts,
            drop_first=False,
        )
        scores = -cross_val_score(
            knn_pipeline,
            x_fit,
            y_fit,
            scoring="neg_root_mean_squared_error",
            cv=CV,
            n_jobs=1,
            error_score="raise",
        )
        fitted, validation_rmse = fit_validation_candidate(
            knn_pipeline, x_fit, y_fit, x_val, y_val
        )
        cv_mean = float(scores.mean())
        cv_std = float(scores.std(ddof=1))
        params = {"n_neighbors": neighbours}
        record_run(
            "KNeighborsRegressor",
            train_hash,
            params,
            cv_mean=cv_mean,
            cv_std=cv_std,
            val_score=validation_rmse,
        )
        knn_rows.append((neighbours, cv_mean, cv_std, validation_rmse))
        candidate = {
            "name": "KNeighborsRegressor",
            "pipeline": fitted,
            "cv_rmse": cv_mean,
            "cv_std": cv_std,
            "val_rmse": validation_rmse,
            "params": params,
        }
        if best_knn is None or (
            candidate["cv_rmse"], candidate["val_rmse"]
        ) < (best_knn["cv_rmse"], best_knn["val_rmse"]):
            best_knn = candidate
    candidates.append(best_knn)

    # Exhaustive logarithmic Ridge grid.
    ridge_alphas = np.logspace(-3, 3, 10)
    ridge_base = make_model_pipeline(
        Ridge(), freq_counts, drop_first=True
    )
    best_ridge, ridge_candidates = search_grid_family(
        "Ridge",
        ridge_base,
        {"model__alpha": ridge_alphas},
        x_fit,
        y_fit,
        x_val,
        y_val,
        train_hash,
    )
    candidates.append(best_ridge)

    # Lasso and ElasticNet each use logarithmic penalty-strength grids.
    lasso_alphas = np.logspace(-3, 1, 8)
    lasso_base = make_model_pipeline(
        Lasso(max_iter=10000), freq_counts, drop_first=True
    )
    best_lasso, lasso_candidates = search_grid_family(
        "Lasso",
        lasso_base,
        {"model__alpha": lasso_alphas},
        x_fit,
        y_fit,
        x_val,
        y_val,
        train_hash,
    )
    candidates.append(best_lasso)

    elastic_base = make_model_pipeline(
        ElasticNet(max_iter=10000), freq_counts, drop_first=True
    )
    best_elastic, elastic_candidates = search_grid_family(
        "ElasticNet",
        elastic_base,
        {
            "model__alpha": lasso_alphas,
            "model__l1_ratio": [0.2, 0.5, 0.8],
        },
        x_fit,
        y_fit,
        x_val,
        y_val,
        train_hash,
    )
    candidates.append(best_elastic)

    lasso_names = best_lasso["pipeline"].named_steps[
        "preprocess"
    ].get_feature_names_out()
    lasso_coefficients = best_lasso["pipeline"].named_steps["model"].coef_
    lasso_zero_features = [
        str(name)
        for name, coefficient in zip(lasso_names, lasso_coefficients)
        if coefficient == 0
    ]

    # Randomized search has 20 distinct configurations and a held-out ETA
    # validation score for every configuration.
    rf_base = make_model_pipeline(
        RandomForestRegressor(
            random_state=SEED,
            bootstrap=True,
            oob_score=True,
            n_jobs=1,
        ),
        freq_counts,
        drop_first=False,
    )
    rf_distributions = {
        "model__n_estimators": [40, 60, 80],
        "model__max_depth": [6, 10, 14, None],
        "model__min_samples_leaf": [5, 10, 20],
        "model__max_features": ["sqrt", 0.7, 1.0],
    }
    best_rf, rf_candidates = search_random_forest(
        rf_base,
        rf_distributions,
        x_fit,
        y_fit,
        x_val,
        y_val,
        train_hash,
    )
    candidates.append(best_rf)

    rf_pipeline = best_rf["pipeline"]
    rf_model = rf_pipeline.named_steps["model"]
    rf_validation_prediction = rf_pipeline.predict(x_val)
    rf_test_r2 = float(r2_score(y_test, rf_pipeline.predict(x_test)))
    rf_validation_r2 = float(r2_score(y_val, rf_validation_prediction))
    rf_feature_names = rf_pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()
    impurity_ranking = sorted(
        zip(rf_feature_names, rf_model.feature_importances_),
        key=lambda pair: pair[1],
        reverse=True,
    )[:5]
    permutation = permutation_importance(
        rf_pipeline,
        x_val,
        y_val,
        scoring="r2",
        n_repeats=3,
        random_state=SEED,
        n_jobs=1,
    )
    permutation_ranking = sorted(
        zip(x_val.columns, permutation.importances_mean),
        key=lambda pair: pair[1],
        reverse=True,
    )[:5]

    # XGBoost early stopping is confined to the single ETA validation split.
    xgb_parameters = {
        "n_estimators": 800,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "early_stopping_rounds": 40,
        "random_state": SEED,
        "n_jobs": 1,
    }
    xgb_pipeline = make_model_pipeline(
        XGBRegressor(**xgb_parameters),
        freq_counts,
        drop_first=False,
    )
    x_fit_features = build_features(x_fit, freq_counts)
    x_val_features = build_features(x_val, freq_counts)
    xgb_preprocessor = xgb_pipeline.named_steps["preprocess"]
    x_fit_encoded = xgb_preprocessor.fit_transform(x_fit_features)
    x_val_encoded = xgb_preprocessor.transform(x_val_features)
    xgb_model = xgb_pipeline.named_steps["model"]
    xgb_model.fit(
        x_fit_encoded,
        y_fit,
        eval_set=[(x_val_encoded, y_val)],
        verbose=False,
    )
    xgb_val_rmse = rmse(y_val, xgb_model.predict(x_val_encoded))
    xgb_best_iteration = int(xgb_model.best_iteration)
    xgb_cv_parameters = dict(xgb_parameters)
    xgb_cv_parameters.pop("early_stopping_rounds")
    xgb_cv_parameters["n_estimators"] = xgb_best_iteration + 1
    xgb_cv_pipeline = make_model_pipeline(
        XGBRegressor(**xgb_cv_parameters),
        freq_counts,
        drop_first=False,
    )
    xgb_cv_scores = -cross_val_score(
        xgb_cv_pipeline,
        x_fit,
        y_fit,
        scoring="neg_root_mean_squared_error",
        cv=CV,
        n_jobs=1,
        error_score="raise",
    )
    xgb_cv_mean = float(xgb_cv_scores.mean())
    xgb_cv_std = float(xgb_cv_scores.std(ddof=1))
    record_run(
        "XGBRegressor",
        train_hash,
        xgb_parameters,
        cv_mean=xgb_cv_mean,
        cv_std=xgb_cv_std,
        val_score=xgb_val_rmse,
        notes=(
            "Early stopping on the validation split; separate CV uses the "
            "fixed best iteration and no early-stopping callback."
        ),
    )
    xgb_candidate = {
        "name": "XGBRegressor",
        "pipeline": xgb_pipeline,
        "cv_rmse": xgb_cv_mean,
        "cv_std": xgb_cv_std,
        "val_rmse": xgb_val_rmse,
        "params": xgb_parameters,
    }
    candidates.append(xgb_candidate)

    # Choose only from training-CV and ETA validation results.
    selected = min(candidates, key=lambda item: item["val_rmse"])
    print(
        "Selected model by ETA validation RMSE:",
        selected["name"],
        selected["val_rmse"],
    )

    if selected["name"] == "XGBRegressor":
        final_parameters = dict(selected["params"])
        final_parameters.pop("early_stopping_rounds")
        final_parameters["n_estimators"] = xgb_best_iteration + 1
        final_pipeline = make_model_pipeline(
            XGBRegressor(**final_parameters),
            freq_counts,
            drop_first=False,
        )
    else:
        final_pipeline = clone(selected["pipeline"])

    final_pipeline.fit(x_all, y_all)
    test_prediction = final_pipeline.predict(x_test)
    test_metrics = {
        "rmse": rmse(y_test, test_prediction),
        "mae": float(mean_absolute_error(y_test, test_prediction)),
        "r2": float(r2_score(y_test, test_prediction)),
    }
    print("Final model test metrics:", test_metrics)

    residuals = y_test.to_numpy() - test_prediction
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))
    test_segments = x_test[["city", "distance_km"]].copy()
    test_segments["actual"] = y_test.to_numpy()
    test_segments["prediction"] = test_prediction
    test_segments["residual"] = residuals
    test_segments["distance_band"] = pd.cut(
        test_segments["distance_km"],
        bins=[-np.inf, 2, 5, np.inf],
        labels=["short", "medium", "long"],
        right=False,
    )
    city_rmse = (
        test_segments.groupby("city", observed=True)
        .apply(lambda group: rmse(group["actual"], group["prediction"]))
        .rename("RMSE (minutes)")
        .reset_index()
    )
    distance_rmse_rows = []
    for band in ["short", "medium", "long"]:
        group = test_segments[test_segments["distance_band"] == band]
        distance_rmse_rows.append(
            (band, len(group), rmse(group["actual"], group["prediction"]),
             float(group["residual"].std(ddof=1)))
        )
    missing_distance = test_segments[
        test_segments["distance_km"].isna()
    ]
    distance_rmse_rows.append((
        "distance missing",
        len(missing_distance),
        rmse(missing_distance["actual"], missing_distance["prediction"]),
        float(missing_distance["residual"].std(ddof=1)),
    ))

    final_path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipeline, final_path, compress=3)
    with open("models/eta_metadata.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "model_name": selected["name"],
                "validation_rmse": float(selected["val_rmse"]),
                "training_mean_minutes": float(y_all.mean()),
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"],
            },
            file,
            indent=2,
        )
    model_size_mb = os.path.getsize(final_path) / (1024 * 1024)
    assert model_size_mb < 25
    model_hash = hashlib.sha256(open(final_path, "rb").read()).hexdigest()

    five_predictions = final_pipeline.predict(x_test.head(5))
    assert len(five_predictions) == 5
    assert np.isfinite(five_predictions).all()

    record_run(
        "FINAL",
        train_hash,
        {
            "model": selected["name"],
            "params": selected["params"],
        },
        cv_mean=selected["cv_rmse"],
        cv_std=selected["cv_std"],
        val_score=selected["val_rmse"],
        notes="Final selected configuration; only row with test metrics.",
        final=True,
        test_metrics=test_metrics,
    )
    save_experiment_log(experiment_rows)

    improvement = (baseline_test_rmse - test_metrics["rmse"]) / baseline_test_rmse
    knn_table = markdown_table(
        ["k", "5-fold mean RMSE", "fold SD", "validation RMSE"],
        [[k, f"{mean:.4f}", f"{std:.4f}", f"{val:.4f}"]
         for k, mean, std, val in knn_rows],
    )
    ridge_table = markdown_table(
        ["alpha", "5-fold mean RMSE", "fold SD", "validation RMSE"],
        [[
            f"{item['params']['model__alpha']:.6g}",
            f"{item['cv_rmse']:.4f}",
            f"{item['cv_std']:.4f}",
            f"{item['val_rmse']:.4f}",
        ] for item in ridge_candidates],
    )
    regularisation_table = markdown_table(
        ["Model", "Selected parameters", "CV RMSE", "Validation RMSE"],
        [[
            item["name"],
            json.dumps(item["params"], sort_keys=True),
            f"{item['cv_rmse']:.4f}",
            f"{item['val_rmse']:.4f}",
        ] for item in [best_ridge, best_lasso, best_elastic]],
    )
    impurity_table = markdown_table(
        ["Encoded feature", "Impurity importance"],
        [[name, f"{value:.6f}"] for name, value in impurity_ranking],
    )
    permutation_table = markdown_table(
        ["Input feature", "Permutation importance (R2 decrease)"],
        [[name, f"{value:.6f}"] for name, value in permutation_ranking],
    )
    leakage_table = markdown_table(
        ["Excluded column", "Reason"],
        LEAKAGE_REGISTER,
    )
    city_table = markdown_table(
        ["City", "Test RMSE (minutes)"],
        [[row["city"], f"{row['RMSE (minutes)']:.4f}"]
         for _, row in city_rmse.iterrows()],
    )
    distance_table = markdown_table(
        ["Distance segment", "Orders", "RMSE (minutes)", "Residual SD"],
        [[name, count, f"{score:.4f}", f"{spread:.4f}"]
         for name, count, score, spread in distance_rmse_rows],
    )
    model_compare = markdown_table(
        ["Candidate", "CV RMSE", "Validation RMSE"],
        [[
            item["name"],
            "not run" if item["cv_rmse"] is None
            else f"{item['cv_rmse']:.4f}",
            f"{item['val_rmse']:.4f}",
        ] for item in candidates],
    )

    report = f"""# Part B — Stage 1: ETA regression

## Problem and baseline

The product goal is to show a delivery-time estimate customers can rely on.
This is a supervised regression problem with `delivery_time_min` as the target.
The primary metric is RMSE in minutes. The baseline predicts the training-set
mean ({y_all.mean():.4f} minutes) for every order. Its test RMSE is
{baseline_test_rmse:.4f} minutes. The final model target is at least a 30%
reduction in test RMSE; this run reduced it by {improvement:.2%}, so the
criterion is {"met" if improvement >= 0.30 else "not met"}.

## Leakage register and features

The serving-time availability decision is to exclude observed `prep_time_min`
because the completed preparation duration is not known when the estimate is
shown. `rider_load` is retained because the assigned rider's current workload
is available at dispatch time. Restaurant average preparation time is joined
as `avg_prep_min`. Frequency counts are based on the training orders only and
are target-independent.

{leakage_table}

`build_features` joins restaurant attributes, creates hour, peak-hour,
cyclical-hour, restaurant-frequency, distance-by-rain interaction and
distance-band features. Imputation, scaling and one-hot encoding are fitted
inside each training fold. Linear-family one-hot encoding drops the first
category, and the fitted linear design rank with intercept is
{design_rank} of {expected_rank}; the full-column-rank assertion passed.

The ETA validation split is a single 80/20 split of the training portion with
`random_state=42`. CV tuning uses only its 80% development subset; validation
RMSE, random-forest comparisons and XGBoost early stopping use the same held-out
20%. The test set was not used for model selection.

## Linear and KNN results

The three largest absolute LinearRegression coefficients are below. Numeric
coefficients are minutes per one standard-deviation feature increase; dummy
coefficients are differences from the dropped baseline category.

{markdown_table(["Feature", "Coefficient (minutes)"],
                 [[name, f"{value:.4f}"] for name, value in largest_linear])}

KNN selection used 5-fold shuffled CV (`random_state=42`):

{knn_table}

## Regularisation and tuning

Ridge used an exhaustive 10-value logarithmic alpha grid. Lasso and ElasticNet
used logarithmic alpha grids of at least eight values, with ElasticNet also
searching three L1 ratios.

{ridge_table}

{regularisation_table}

Lasso set {len(lasso_zero_features)} coefficients exactly to zero:
{", ".join(lasso_zero_features) if lasso_zero_features else "none"}.
Lasso can set coefficients to zero through its L1 penalty; Ridge's L2 penalty
shrinks coefficients but generally does not eliminate them.

The random-forest randomized search evaluated 20 configurations with 3-fold
CV. The selected candidate's OOB R-squared was
{rf_model.oob_score_:.4f}; its ETA-validation R-squared was
{rf_validation_r2:.4f}; its test R-squared (reporting only) was
{rf_test_r2:.4f}. The impurity-based ranking is:

{impurity_table}

Permutation importance on the validation set is:

{permutation_table}

The two rankings can differ because impurity importance favours split
opportunities, while permutation importance measures validation-score
sensitivity and can divide importance among correlated inputs.

XGBoost early stopping used only the shared ETA validation split and stopped at
iteration {xgb_best_iteration}. Candidate validation comparison:

{model_compare}

The selected pipeline is **{selected['name']}**, chosen using validation RMSE.
Its validation RMSE before refitting was {selected['val_rmse']:.4f} minutes.

## Final test results and error segments

The final selected model was refit on all training rows and evaluated on the
test set once. Test RMSE is {test_metrics['rmse']:.4f} minutes, MAE is
{test_metrics['mae']:.4f} minutes, and R-squared is {test_metrics['r2']:.4f}.
The typical absolute error is about {test_metrics['mae']:.1f} minutes.
Test residual mean (actual minus prediction) is {residual_mean:.4f} minutes
and residual standard deviation is {residual_std:.4f} minutes.

By city:

{city_table}

Distance bands use short <2 km, medium 2–<5 km, and long >=5 km. Test orders
with missing distance are shown separately rather than assigned to a band:

{distance_table}

The segment with the largest RMSE is
{max(distance_rmse_rows, key=lambda row: row[2])[0]}. Error spread
{"widens" if distance_rmse_rows[0][3] < distance_rmse_rows[2][3]
 else "does not show a widening pattern"} across the short-to-long distance
bands in these results. Estimates should be presented as predictions with
uncertainty, especially for segments with larger errors. The model is limited
by synthetic data and missing operational context; the least reliable
segment is the one with the highest measured RMSE above.

## Reproducibility and artefact

`experiments/experiment_log.csv` contains {len(experiment_rows)} runs and uses
the SHA-256 of `data/train.csv` ({train_hash}) in every row. Exactly one row
(`FINAL`) contains test metrics. The final pipeline is
`models/eta_pipeline.joblib`, {model_size_mb:.2f} MB, SHA-256
`{model_hash}`. Five test-row predictions were produced and finite:
{", ".join(f"{value:.2f}" for value in five_predictions)} minutes.
Never load a model file from an untrusted source.
"""
    replace_report(report)
    print("Experiment log rows:", len(experiment_rows))
    print("Final pipeline size (MB):", model_size_mb)
    print("Final pipeline SHA-256:", model_hash)
    print("Five test predictions:", five_predictions)
    print("ETA report saved to reports/partB_eta_model.md")


if __name__ == "__main__":
    main()
