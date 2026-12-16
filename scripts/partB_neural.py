import copy
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


class CancellationMLP(nn.Module):
    """Two-hidden-layer MLP with batch normalization before each ReLU."""

    def __init__(self, input_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, 64)
        self.batch_norm1 = nn.BatchNorm1d(64)
        self.linear2 = nn.Linear(64, 32)
        self.batch_norm2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)

        for layer in [self.linear1, self.linear2, self.output]:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        values = torch.relu(self.batch_norm1(self.linear1(inputs)))
        values = torch.relu(self.batch_norm2(self.linear2(values)))
        return self.output(values).squeeze(1)


def expected_parameter_count(input_size):
    linear_parameters = (
        input_size * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )
    batch_norm_parameters = 2 * 64 + 2 * 32
    return linear_parameters + batch_norm_parameters


def logits_to_probabilities(model, features):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(features)).cpu().numpy()


def business_metrics(actual, probabilities, threshold):
    labels = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(actual, labels, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    cost = (
        (FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp)
        / len(actual) * 1000
    )
    return {
        "pr_auc": float(average_precision_score(actual, probabilities)),
        "precision": float(precision_score(actual, labels, zero_division=0)),
        "recall": float(recall_score(actual, labels, zero_division=0)),
        "cost": float(cost),
        "confusion_matrix": matrix,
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


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = train["cancelled"].to_numpy(dtype=np.float32)
    y_test = test["cancelled"].to_numpy(dtype=np.int64)
    x_train_raw = train.drop(columns=["cancelled"])
    x_test_raw = test.drop(columns=["cancelled"])

    stage2_pipeline = joblib.load("models/cancel_pipeline.joblib")
    transformer = stage2_pipeline.named_steps["build_features"]
    preprocessor = stage2_pipeline.named_steps["preprocess"]
    x_train_features = transformer.transform(x_train_raw)
    x_test_features = transformer.transform(x_test_raw)
    x_train = preprocessor.transform(x_train_features)
    x_test = preprocessor.transform(x_test_features)
    if hasattr(x_train, "toarray"):
        x_train = x_train.toarray()
    if hasattr(x_test, "toarray"):
        x_test = x_test.toarray()
    x_train = np.asarray(x_train, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    indices = np.arange(len(y))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    x_fit = torch.tensor(x_train[train_indices], dtype=torch.float32)
    y_fit = torch.tensor(y[train_indices], dtype=torch.float32)
    x_validation = torch.tensor(
        x_train[validation_indices], dtype=torch.float32
    )
    y_validation = y[validation_indices].astype(np.int64)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)

    model = CancellationMLP(input_size=x_train.shape[1])
    formula_count = expected_parameter_count(x_train.shape[1])
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print("Preprocessed input features:", x_train.shape[1])
    print("Parameter count by formula:", formula_count)
    print("Parameter count from PyTorch:", parameter_count)
    assert formula_count == parameter_count

    positive = float(y_fit.sum())
    negative = float(len(y_fit) - positive)
    pos_weight = torch.tensor([negative / positive], dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    loader = DataLoader(
        TensorDataset(x_fit, y_fit),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    epoch_rows = []
    best_validation_pr = -np.inf
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopped = False

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen_rows = 0
        for batch_features, batch_labels in loader:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_labels)
            seen_rows += len(batch_labels)

        model.eval()
        with torch.no_grad():
            validation_logits = model(x_validation)
            validation_probabilities = torch.sigmoid(
                validation_logits
            ).cpu().numpy()
        validation_pr = float(
            average_precision_score(
                y_validation, validation_probabilities
            )
        )
        scheduler.step(validation_pr)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_loss = running_loss / seen_rows
        epoch_rows.append((
            epoch,
            f"{epoch_loss:.6f}",
            f"{validation_pr:.6f}",
            f"{learning_rate:.8f}",
        ))
        print(
            f"Epoch {epoch:02d}: loss={epoch_loss:.6f}, "
            f"val_pr_auc={validation_pr:.6f}, lr={learning_rate:.8f}"
        )

        if validation_pr > best_validation_pr:
            best_validation_pr = validation_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            early_stopped = True
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")

    checkpoint_path = "models/cancel_mlp.pt"
    torch.save(best_state, checkpoint_path)
    reloaded = CancellationMLP(input_size=x_train.shape[1])
    reloaded.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    reloaded.eval()
    with torch.no_grad():
        reloaded_validation_logits = reloaded(x_validation)
        best_validation_model = CancellationMLP(
            input_size=x_train.shape[1]
        )
        best_validation_model.load_state_dict(best_state)
        best_validation_model.eval()
        expected_validation_logits = best_validation_model(x_validation)
    logits_difference = float(
        torch.max(
            torch.abs(
                reloaded_validation_logits - expected_validation_logits
            )
        ).item()
    )
    assert logits_difference <= 1e-6

    mlp_test_probabilities = logits_to_probabilities(
        reloaded, x_test_tensor
    )
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as file:
        threshold_data = json.load(file)
    threshold = float(threshold_data["threshold"])
    mlp_metrics = business_metrics(
        y_test, mlp_test_probabilities, threshold
    )

    stage2_probabilities = stage2_pipeline.predict_proba(x_test_raw)[:, 1]
    stage2_metrics = business_metrics(
        y_test, stage2_probabilities, threshold
    )
    comparison = markdown_table(
        [
            "Model",
            "Test PR-AUC",
            "Precision",
            "Recall",
            "Cost (INR per 1,000)",
            "Confusion matrix",
        ],
        [
            [
                "Best Stage 2 model",
                f"{stage2_metrics['pr_auc']:.4f}",
                f"{stage2_metrics['precision']:.4f}",
                f"{stage2_metrics['recall']:.4f}",
                f"{stage2_metrics['cost']:.2f}",
                str(stage2_metrics["confusion_matrix"].tolist()),
            ],
            [
                "PyTorch MLP",
                f"{mlp_metrics['pr_auc']:.4f}",
                f"{mlp_metrics['precision']:.4f}",
                f"{mlp_metrics['recall']:.4f}",
                f"{mlp_metrics['cost']:.2f}",
                str(mlp_metrics["confusion_matrix"].tolist()),
            ],
        ],
    )
    epoch_table = markdown_table(
        ["Epoch", "Training loss", "Validation PR-AUC", "Learning rate"],
        epoch_rows,
    )
    recommendation = (
        f"Serve the {'Stage 2 model' if stage2_metrics['pr_auc'] >= mlp_metrics['pr_auc'] else 'MLP'} "
        f"based on the measured test PR-AUC and cost at the fixed "
        f"{threshold:.2f} threshold. Stage 2 PR-AUC/cost are "
        f"{stage2_metrics['pr_auc']:.4f}/{stage2_metrics['cost']:.2f} INR "
        f"per 1,000; MLP PR-AUC/cost are {mlp_metrics['pr_auc']:.4f}/"
        f"{mlp_metrics['cost']:.2f} INR per 1,000. The tree model is easier "
        "to explain through the Stage 2 SHAP analysis, while the MLP's "
        "additional complexity is justified only if its measured operating "
        "performance improves enough to offset that interpretability cost."
    )

    report = f"""# Part B — Stage 3: Neural-network challenger

## Architecture and parameter verification

The network uses input width {x_train.shape[1]}, hidden widths 64 and 32,
batch normalization before ReLU on both hidden layers, and one unnormalized
logit output. All linear layers use He/Kaiming initialization.

Parameter count by formula: {formula_count}. PyTorch parameter count:
{parameter_count}. The assertion that they are equal passed.

## Training

The validation set is 20% of the Part A training set, stratified with seed 42.
The BCE-with-logits loss uses positive-class weight
{negative / positive:.4f}; optimization is Adam. The DataLoader uses batches
of 256 and shuffles training rows. Validation evaluation runs under
`torch.no_grad()`. Reduce-on-plateau scheduling monitors validation PR-AUC;
early stopping patience is {EARLY_STOPPING_PATIENCE} and the epoch cap is
{MAX_EPOCHS}.

{epoch_table}

Best epoch: {best_epoch}; best validation PR-AUC: {best_validation_pr:.6f}.
Early stopping {"triggered" if early_stopped else "did not trigger"}.
Reloaded checkpoint maximum validation-logit difference:
{logits_difference:.10f}; assertion tolerance was 1e-6.

## Test comparison

Both models use the Stage 2 training-derived threshold {threshold:.2f} and the
same held-out test rows. Threshold selection did not use test data.

{comparison}

## Recommendation (under 150 words)

{recommendation}
"""
    with open(
        "reports/partB_neural_challenger.md",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    print("Best epoch:", best_epoch)
    print("Checkpoint reload max logit difference:", logits_difference)
    print("Stage 2 vs MLP test metrics:", stage2_metrics, mlp_metrics)
    print("Neural challenger report saved.")


if __name__ == "__main__":
    main()
