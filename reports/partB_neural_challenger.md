# Part B — Stage 3: Neural-network challenger

## Architecture and parameter verification

The network uses input width 30, hidden widths 64 and 32,
batch normalization before ReLU on both hidden layers, and one unnormalized
logit output. All linear layers use He/Kaiming initialization.

Parameter count by formula: 4289. PyTorch parameter count:
4289. The assertion that they are equal passed.

## Training

The validation set is 20% of the Part A training set, stratified with seed 42.
The BCE-with-logits loss uses positive-class weight
14.2774; optimization is Adam. The DataLoader uses batches
of 256 and shuffles training rows. Validation evaluation runs under
`torch.no_grad()`. Reduce-on-plateau scheduling monitors validation PR-AUC;
early stopping patience is 8 and the epoch cap is
60.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.411973 | 0.155575 | 0.00100000 |
| 2 | 1.174762 | 0.224747 | 0.00100000 |
| 3 | 1.108784 | 0.234182 | 0.00100000 |
| 4 | 1.067202 | 0.243861 | 0.00100000 |
| 5 | 1.039317 | 0.251088 | 0.00100000 |
| 6 | 1.015848 | 0.253290 | 0.00100000 |
| 7 | 0.997003 | 0.258374 | 0.00100000 |
| 8 | 0.971757 | 0.261582 | 0.00100000 |
| 9 | 0.956855 | 0.263445 | 0.00100000 |
| 10 | 0.943795 | 0.266305 | 0.00100000 |
| 11 | 0.927184 | 0.267164 | 0.00100000 |
| 12 | 0.915731 | 0.266141 | 0.00100000 |
| 13 | 0.903764 | 0.266752 | 0.00100000 |
| 14 | 0.885692 | 0.265269 | 0.00100000 |
| 15 | 0.876142 | 0.267367 | 0.00100000 |
| 16 | 0.862911 | 0.261959 | 0.00100000 |
| 17 | 0.850468 | 0.257354 | 0.00100000 |
| 18 | 0.844679 | 0.255927 | 0.00100000 |
| 19 | 0.822634 | 0.246716 | 0.00050000 |
| 20 | 0.810464 | 0.251129 | 0.00050000 |
| 21 | 0.801353 | 0.244268 | 0.00050000 |
| 22 | 0.802034 | 0.249914 | 0.00050000 |
| 23 | 0.794150 | 0.248843 | 0.00025000 |

Best epoch: 15; best validation PR-AUC: 0.267367.
Early stopping triggered.
Reloaded checkpoint maximum validation-logit difference:
0.0000000000; assertion tolerance was 1e-6.

## Test comparison

Both models use the Stage 2 training-derived threshold 0.10 and the
same held-out test rows. Threshold selection did not use test data.

| Model | Test PR-AUC | Precision | Recall | Cost (INR per 1,000) | Confusion matrix |
| --- | --- | --- | --- | --- | --- |
| Best Stage 2 model | 0.3292 | 0.2106 | 0.5796 | 5449.41 | [[1894, 341], [66, 91]] |
| PyTorch MLP | 0.2900 | 0.0782 | 0.9809 | 11538.46 | [[419, 1816], [3, 154]] |

## Recommendation (under 150 words)

Serve the Stage 2 model based on the measured test PR-AUC and cost at the fixed 0.10 threshold. Stage 2 PR-AUC/cost are 0.3292/5449.41 INR per 1,000; MLP PR-AUC/cost are 0.2900/11538.46 INR per 1,000. The tree model is easier to explain through the Stage 2 SHAP analysis, while the MLP's additional complexity is justified only if its measured operating performance improves enough to offset that interpretability cost.
