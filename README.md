# Istidrak — Triage for Delayed and Failed Delivery Reports

## 1. Scenario, Problem, and Triage Impact
A delivery operations team handles exception reports for delayed shipments or failed delivery attempts. Reviewing cases strictly in arrival order can cause a high-delay report with multiple failed attempts and no alternative option to wait behind a lower-urgency case that already has an alternative delivery option, while escalation criteria can shift across operational shifts.

The **Istidrak** service exposes a FastAPI endpoint (`POST /v1/predict`) that evaluates triage-time inputs (`delay_hours`, `failed_delivery_attempts`, `alternative_available`), computes a high-priority score using a `LogisticRegression` pipeline, and compares it against `PRIORITY_THRESHOLD` to recommend either `high` (early review) or `normal` (routine review).

- **How recommendations help order work:** Cases are prioritized consistently by urgency score and active shift threshold rather than arrival queue order alone.
- **If an urgent report is classified as `normal`:** A critical shipment with severe delay or repeated failed deliveries may wait longer for intervention, increasing customer dissatisfaction, SLA breaches, or item spoilage/loss.
- **If too many reports are sent to `high`:** The early-review queue becomes saturated, diluting operational focus and slowing response to the genuinely most critical exceptions.

## 2. Users and Benefits
- **Operations agent:** Views the recommended priority and score to decide on escalation or follow-up while retaining final operational judgment.
- **Shift supervisor:** Configures `PRIORITY_THRESHOLD` (e.g., `0.70` for regular shifts vs. `0.50` for early-intervention shifts) and audits the active setting used in responses (`threshold_used`).
- **Integration team / technical reviewer:** Calls the endpoints, inspects clear HTTP error codes (`422` / `503`), and reproduces runs from the pinned dependencies, Docker image, and CI workflow.

## 3. Data and Model
- **Source & generation:** Synthetic triage dataset generated deterministically (`seed=42`) using only triage-time attributes (`delay_hours` in `[0.0, 168.0]`, `failed_delivery_attempts` integer in `[0, 10]`, and `alternative_available` boolean). No real personal or shipment identifiers are used.
- Total rows: **600** (`high`: **300**, `normal`: **300**)
- **Labeling rule:** Reference training labels (`high` vs. `normal`) are assigned from triage-time urgency rules (`delay_hours >= 48.0`, or `failed_delivery_attempts >= 2` without an alternative, or `delay_hours >= 24.0` with `failed_delivery_attempts >= 1` and no alternative).
- **Training vs. evaluation & model behavior:** Trained with a stratified train/test split using `StandardScaler` + `LogisticRegression`. Because the dataset is synthetic and linearly modeled in feature space, evaluation metrics on synthetic samples do not guarantee real-world performance; errors are most likely near the decision boundary where delay, attempts, and alternative availability trade off.
- **Reproducibility:** The model artifact is stored at `model/istidrak_logreg_v1.joblib` and packaged into the container image so runtime startup does not require retraining.

## 4. Architecture & Settings Flow

```text
[Environment Variables: MODEL_PATH, MODEL_VERSION, PRIORITY_THRESHOLD]
        |
        +---> app/settings.py (Settings & strict validation)
        |
[Client Request: POST /v1/predict]
        |
        v
app/main.py (FastAPI + Pydantic TriageRequest validation -> 422 on invalid input)
        |
        +---> if model not loaded -> HTTP 503 (no fallback classification)
        |
        v
app/model_adapter.py (ModelAdapter -> score in [0.0, 1.0])
        |
        v
app/domain.py (decide_priority(score, threshold) -> "high" if score >= threshold else "normal")
        |
        v
TriageResponse {priority, score, model_version, threshold_used} (HTTP 200)
```
