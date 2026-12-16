# Model and product decisions

## Decision records

1. **Context:** delivery estimates must be available before arrival.
   **Decision:** exclude observed `prep_time_min`, keep dispatch-time
   `rider_load`, and transform the timestamp to hour features.
   **Consequence:** serving inputs remain order-time/dispatch-time fields;
   preparation duration cannot leak into predictions.
2. **Context:** cancellation is a rare outcome with asymmetric costs.
   **Decision:** select by stratified 5-fold PR-AUC and choose the operating
   threshold using training out-of-fold business cost (INR 120 false negative,
   INR 15 false positive).
   **Consequence:** test data remains untouched until final reporting; the
   alert threshold is cost-sensitive rather than fixed at 0.5.
3. **Context:** policy answers must not invent terms and no paid API is
   available.
   **Decision:** use local MiniLM embeddings, local Qwen 0.5B generation,
   Chroma cosine retrieval, a similarity refusal threshold and output guards.
   **Consequence:** assistant output is traceable to local policy text and
   can refuse unsupported questions.

## Risk register

| Risk | Likelihood/impact | Mitigation |
| --- | --- | --- |
| ETA or cancellation drift | Medium/high | Compare input distributions and monitor performance after labels arrive. |
| Unequal cancellation flags across cities | Medium/high | Publish city metrics, inspect small denominators and retain human review. |
| Unsupported or manipulated policy answers | Medium/high | Similarity refusal, input/output guards, sources and escalation to support. |
| Personal data in logs | Low/high | Log only aggregate prediction metadata; exclude request bodies and identifiers. |

## Human oversight policy

The bands use the cost-selected threshold 0.10; 0.50 is the
secondary escalation boundary. Volumes and observed assignment-cost estimates
are measured on the held-out test set:

| Risk band | Action | Orders per 1,000 | False negatives in test band | False positives in test band | Observed cost per 1,000 (INR) |
| --- | --- | --- | --- | --- | --- |
| below threshold (< 0.10) | No action | 819.4 | 66 | 0 | 3311.04 |
| threshold to 0.50 (0.10–0.50) | Proactive confirmation message | 172.2 | 0 | 334 | 2094.48 |
| 0.50 and above | Human support call | 8.4 | 0 | 7 | 43.90 |
