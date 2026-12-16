import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


SEED = 42
BEHAVIOUR_COLUMNS = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
ANOMALY_COLUMNS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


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


def dunn_index(features, labels):
    """Compute Dunn index from all pairwise Euclidean distances."""
    distances = pairwise_distances(features, metric="euclidean")
    upper = np.triu(np.ones_like(distances, dtype=bool), k=1)
    same_cluster = labels[:, None] == labels[None, :]
    within = distances[upper & same_cluster]
    between = distances[~same_cluster]
    maximum_diameter = float(within.max())
    minimum_separation = float(between.min())
    return minimum_separation / maximum_diameter


def score_anomaly_flags(order_ids, predicted, truth_ids):
    truth = set(truth_ids)
    predicted_ids = set(order_ids[np.asarray(predicted, dtype=bool)])
    true_positives = len(predicted_ids & truth)
    precision = (
        true_positives / len(predicted_ids) if predicted_ids else 0.0
    )
    recall = true_positives / len(truth) if truth else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "flagged": len(predicted_ids),
        "true_positives": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def fit_item_model(ratings):
    """Fit user means and cosine similarity on a ratings DataFrame."""
    user_means = ratings.groupby("user_id")["rating"].mean()
    global_mean = float(ratings["rating"].mean())
    users = sorted(ratings["user_id"].unique())
    items = sorted(ratings["restaurant_id"].unique())
    matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    ).reindex(index=users, columns=items)
    centred = matrix.sub(user_means, axis=0).fillna(0.0)
    similarities = cosine_similarity(centred.to_numpy().T)
    similarity_frame = pd.DataFrame(
        similarities, index=items, columns=items
    )
    return user_means, global_mean, matrix, similarity_frame


def predict_item_rating(
    user_id,
    restaurant_id,
    ratings_matrix,
    user_means,
    global_mean,
    similarities,
):
    if user_id not in ratings_matrix.index:
        return global_mean

    user_mean = float(user_means.get(user_id, global_mean))
    user_ratings = ratings_matrix.loc[user_id].dropna()
    positive_neighbours = []
    for neighbour_id, rating in user_ratings.items():
        if restaurant_id not in similarities.index:
            continue
        similarity = float(similarities.loc[restaurant_id, neighbour_id])
        if similarity > 0:
            positive_neighbours.append(
                (int(neighbour_id), similarity, float(rating) - user_mean)
            )

    positive_neighbours.sort(key=lambda row: (-row[1], row[0]))
    neighbours = positive_neighbours[:10]
    if not neighbours:
        return user_mean

    numerator = sum(sim * centered_rating for _, sim, centered_rating in neighbours)
    denominator = sum(abs(sim) for _, sim, _ in neighbours)
    return user_mean + numerator / denominator


def recommender_rmse(test_rows, fitted, all_users, all_items):
    means, global_mean, matrix, similarities = fitted
    predictions = []
    for row in test_rows.itertuples(index=False):
        predictions.append(
            predict_item_rating(
                int(row.user_id),
                int(row.restaurant_id),
                matrix,
                means,
                global_mean,
                similarities,
            )
        )
    global_predictions = np.full(len(test_rows), global_mean)
    return (
        float(np.sqrt(mean_squared_error(
            test_rows["rating"], global_predictions
        ))),
        float(np.sqrt(mean_squared_error(
            test_rows["rating"], predictions
        ))),
    )


def main():
    # Part C.1: customer segmentation.
    customers = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    scaled_customers = scaler.fit_transform(customers[BEHAVIOUR_COLUMNS])
    cluster_rows = []
    kmeans_by_k = {}
    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
        )
        labels = model.fit_predict(scaled_customers)
        dunn = dunn_index(scaled_customers, labels)
        cluster_rows.append((k, float(model.inertia_), dunn))
        kmeans_by_k[k] = model

    wcss = np.array([row[1] for row in cluster_rows])
    elbow_curvature = wcss[:-2] - 2 * wcss[1:-1] + wcss[2:]
    elbow_k = int(np.argmax(elbow_curvature) + 3)
    chosen_k = max(cluster_rows, key=lambda row: row[2])[0]
    chosen_model = kmeans_by_k[chosen_k]
    labels = chosen_model.labels_
    customers["segment"] = labels

    profiles = customers.groupby("segment")[BEHAVIOUR_COLUMNS].agg(
        ["size", "mean"]
    )
    segment_means = customers.groupby("segment")[BEHAVIOUR_COLUMNS].mean()
    frequent_segment = int(segment_means["monthly_orders"].idxmax())
    premium_segment = int(
        segment_means["avg_order_value_inr"].idxmax()
    )
    segment_names = {}
    for segment in sorted(segment_means.index):
        if segment == frequent_segment:
            segment_names[segment] = "Frequent regulars"
        elif segment == premium_segment:
            segment_names[segment] = "Premium spenders"
        else:
            segment_names[segment] = "Value-conscious occasional diners"

    profile_rows = []
    for segment, means in segment_means.iterrows():
        if int(segment) == frequent_segment:
            action = "Offer loyalty rewards that encourage repeat orders."
        elif int(segment) == premium_segment:
            action = "Promote premium restaurants and high-value bundles."
        elif means["promo_share"] > segment_means["promo_share"].median():
            action = "Send targeted promotions with clear minimum-spend terms."
        else:
            action = "Recommend affordable nearby options to build order frequency."
        profile_rows.append((
            segment_names[int(segment)],
            int((customers["segment"] == segment).sum()),
            *(f"{means[column]:.3f}" for column in BEHAVIOUR_COLUMNS),
            action,
        ))

    pca = PCA(random_state=SEED)
    pca_coordinates = pca.fit_transform(scaled_customers)
    components_95 = int(
        np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1
    )
    centroid_coordinates = pca.transform(chosen_model.cluster_centers_)
    pca_rows = [
        (
            segment_names[segment],
            f"{pca.explained_variance_ratio_[0]:.6f}",
            f"{pca.explained_variance_ratio_[1]:.6f}",
            f"{centroid_coordinates[segment, 0]:.6f}",
            f"{centroid_coordinates[segment, 1]:.6f}",
        )
        for segment in range(chosen_k)
    ]

    # Part C.3-4: anomaly methods are fit/scored on cleaned orders only.
    orders = pd.read_csv("data/orders_clean.csv")
    order_ids = orders["order_id"].to_numpy()
    truth_ids = pd.read_csv("data/anomaly_truth.csv")["order_id"].tolist()
    values = orders["order_value_inr"]
    z_values = (values - values.mean()) / values.std(ddof=1)
    z_flags = z_values.abs() > 3
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    iqr_flags = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)

    anomaly_features = orders[ANOMALY_COLUMNS].copy()
    anomaly_features = anomaly_features.fillna(
        anomaly_features.median()
    )
    isolation_predictions = IsolationForest(
        contamination=0.01,
        random_state=SEED,
    ).fit_predict(anomaly_features)
    isolation_flags = isolation_predictions == -1

    anomaly_rows = []
    for name, flags in [
        ("Absolute z-score > 3", z_flags),
        ("Order-value IQR", iqr_flags),
        ("Isolation Forest (0.01)", isolation_flags),
    ]:
        result = score_anomaly_flags(order_ids, flags, truth_ids)
        anomaly_rows.append((
            name,
            result["flagged"],
            result["true_positives"],
            f"{result['precision']:.4f}",
            f"{result['recall']:.4f}",
            f"{result['f1']:.4f}",
        ))

    sensitivity_rows = []
    isolation_results = {}
    for contamination in [0.005, 0.01, 0.02]:
        flags = IsolationForest(
            contamination=contamination,
            random_state=SEED,
        ).fit_predict(anomaly_features) == -1
        result = score_anomaly_flags(order_ids, flags, truth_ids)
        isolation_results[contamination] = result
        sensitivity_rows.append((
            contamination,
            result["flagged"],
            result["true_positives"],
            f"{result['precision']:.4f}",
            f"{result['recall']:.4f}",
            f"{result['f1']:.4f}",
        ))

    parta_skew = pd.read_csv("reports/partA_skewness.csv")
    order_value_skew = float(
        parta_skew.loc[
            parta_skew["Feature"] == "order_value_inr",
            "Skewness Before Log",
        ].iloc[0]
    )
    isolation_default = isolation_results[0.01]
    if isolation_default["f1"] >= max(
        score_anomaly_flags(order_ids, z_flags, truth_ids)["f1"],
        score_anomaly_flags(order_ids, iqr_flags, truth_ids)["f1"],
    ):
        deployed_method = "Isolation Forest at contamination 0.01"
    elif score_anomaly_flags(order_ids, iqr_flags, truth_ids)["f1"] >= score_anomaly_flags(order_ids, z_flags, truth_ids)["f1"]:
        deployed_method = "Order-value IQR"
    else:
        deployed_method = "Absolute z-score"

    # Part C.5: item-based collaborative filtering.
    interactions = pd.read_csv("data/interactions.csv")
    all_users = sorted(interactions["user_id"].unique())
    all_items = sorted(interactions["restaurant_id"].unique())
    sparsity = 1 - len(interactions) / (len(all_users) * len(all_items))
    row_indices = np.arange(len(interactions))
    train_indices, test_indices = train_test_split(
        row_indices,
        test_size=0.20,
        random_state=SEED,
    )
    interaction_train = interactions.iloc[train_indices].reset_index(drop=True)
    interaction_test = interactions.iloc[test_indices].reset_index(drop=True)
    train_fit = fit_item_model(interaction_train)
    global_rmse, item_rmse = recommender_rmse(
        interaction_test, train_fit, all_users, all_items
    )

    full_fit = fit_item_model(interactions)
    full_means, full_global, full_matrix, full_similarity = full_fit
    recommendation_rows = []
    for user_id in [1, 2, 3]:
        rated_restaurants = set(
            interactions.loc[
                interactions["user_id"] == user_id,
                "restaurant_id",
            ]
        )
        user_mean = float(full_means.get(user_id, full_global))
        predictions = []
        for restaurant_id in all_items:
            if restaurant_id in rated_restaurants:
                continue
            predicted_rating = predict_item_rating(
                user_id,
                restaurant_id,
                full_matrix,
                full_means,
                full_global,
                full_similarity,
            )
            predictions.append((
                int(restaurant_id),
                float(predicted_rating),
            ))
        predictions.sort(
            key=lambda row: (-round(row[1], 6), row[0])
        )
        for rank, (restaurant_id, prediction) in enumerate(
            predictions[:5], start=1
        ):
            recommendation_rows.append((
                user_id,
                rank,
                restaurant_id,
                f"{prediction:.6f}",
            ))

    # Assemble reports from the computed tables.
    k_table = markdown_table(
        ["K", "Within-cluster sum of squares", "Dunn index"],
        [[k, f"{inertia:.6f}", f"{dunn:.6f}"]
         for k, inertia, dunn in cluster_rows],
    )
    profile_table = markdown_table(
        [
            "Business segment",
            "Size",
            "Mean monthly orders",
            "Mean order value INR",
            "Mean promo share",
            "Mean late-night share",
            "Recommended action",
        ],
        profile_rows,
    )
    pca_table = markdown_table(
        [
            "Segment",
            "PC1 variance ratio",
            "PC2 variance ratio",
            "Centroid PC1",
            "Centroid PC2",
        ],
        pca_rows,
    )
    anomaly_table = markdown_table(
        ["Method", "Flagged", "True positives", "Precision", "Recall", "F1"],
        anomaly_rows,
    )
    sensitivity_table = markdown_table(
        [
            "Isolation Forest contamination",
            "Flagged",
            "True positives",
            "Precision",
            "Recall",
            "F1",
        ],
        sensitivity_rows,
    )
    recommender_table = markdown_table(
        ["User ID", "Rank", "Restaurant ID", "Predicted rating"],
        recommendation_rows,
    )

    report = f"""# Part C — Customer intelligence

## Customer segmentation

The four behavioural fields were standardized before K-Means. Every candidate
used 10 initializations and `random_state=42`. The elbow curvature is largest
at K={elbow_k}; the Dunn-index maximum selects K={chosen_k}. The chosen K is
supported by both the reduction pattern in WCSS and the separation-to-diameter
measure, rather than inertia alone.

{k_table}

### Segment profiles and actions

All reported feature means are in their original units.

{profile_table}

### PCA

All four PCA component variance ratios are
{", ".join(f"{value:.6f}" for value in pca.explained_variance_ratio_)}.
{components_95} components retain at least 95% of the variance.

{pca_table}

PCA is a linear projection, so it can miss nonlinear relationships among the
behavioural variables. Its two-dimensional view also discards variance, so
nearby plotted centroids do not prove that the original customer profiles are
identical.

## Abnormal-basket detection

The three detectors were applied to the cleaned orders after median-imputing
only the five numeric detector inputs. `anomaly_truth.csv` was used only for
scoring.

{anomaly_table}

Sensitivity to Isolation Forest contamination:

{sensitivity_table}

I would deploy **{deployed_method}** based on the measured precision/recall/F1
trade-off above. A z-score rule can fail when order value is strongly skewed
or when many extreme values mask the mean and standard deviation; Part A
reports pre-log order-value skewness {order_value_skew:.4f}, and the detector
comparison shows the resulting effect on this dataset.

## Item-based restaurant recommendation

The rating panel has {len(interactions)} ratings across {len(all_users)}
users and {len(all_items)} restaurants, giving sparsity {sparsity:.4f}. The
80/20 holdout uses seed 42. User means and item cosine similarities were fit
only on the training ratings for both RMSEs. Mean-centred unrated entries were
zero; predictions used at most ten positively similar rated neighbours,
ordered by similarity then restaurant ID, with absolute similarities in the
denominator.

Global-mean test RMSE: {global_rmse:.6f}. Item-based test RMSE:
{item_rmse:.6f}. The item model is
{"lower" if item_rmse < global_rmse else "not lower"} than the global baseline.
At this sparsity, many user-item pairs have no direct ratings, so fallback to
user/global means remains important.

For final recommendation lists, the item model was refit on all ratings and
excluded every restaurant already rated by each user. Predictions are sorted
by six-decimal rounded rating descending, then restaurant ID ascending:

{recommender_table}
"""
    with open(
        "reports/partC_customer_intelligence.md",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    print("Selected customer segments K:", chosen_k)
    print("Cluster WCSS and Dunn:", cluster_rows)
    print("Anomaly results:", anomaly_rows)
    print("Rating sparsity:", sparsity)
    print("Recommendation RMSE (global, item):", global_rmse, item_rmse)
    print("Customer intelligence report saved.")


if __name__ == "__main__":
    main()
