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
- **Total rows:** `600` (`high`: `300`, `normal`: `300`)
- **Labeling rule:** Reference training labels (`high` vs. `normal`) are assigned from triage-time urgency rules (`delay_hours >= 48.0`, or `failed_delivery_attempts >= 2` without an alternative, or `delay_hours >= 24.0` with `failed_delivery_attempts >= 1` and no alternative).
- **Training vs. evaluation & model behavior:** Trained with a stratified train/test split (`test_size=0.2`, `random_state=42`, `stratify=y` -> `120` evaluation rows) using `StandardScaler` + `LogisticRegression`. Because the dataset is synthetic and linearly modeled in feature space, evaluation metrics on synthetic samples reflect synthetic behavior only and do not prove real-world performance; errors occur near non-linear rule boundaries where delay, attempts, and alternative availability trade off.
- **Confusion Matrix (on the 120-row held-out evaluation split):**

| True \ Predicted | `high` (1) | `normal` (0) |
| --- | --- | --- |
| **`high` (1)** | `51` | `9` |
| **`normal` (0)** | `2` | `58` |

- **Explained Misclassified Case:** Sample `123` had `delay_hours = 60.28`, `failed_delivery_attempts = 1`, and `alternative_available = 1` (`True`). Its true reference label was `high` (`1`) because `delay_hours >= 48.0`, but the linear `LogisticRegression` model predicted `normal` (`0`) because `alternative_available = True` pulls the linear log-odds downward while `failed_delivery_attempts` is only `1`. (Similarly, sample `63` with `delay_hours = 9.64`, `failed_delivery_attempts = 3`, `alternative_available = 0` was true `high` due to `>= 2` failed attempts without an alternative, but predicted `normal` due to low delay hours in a linear boundary.)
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
## 5. Run, Test, and API Examples

### Local & Compose Execution
- Install dependencies from `requirements.txt` and run tests/checks:
  - `pytest -v`
  - `ruff check app tests && ruff format --check app tests`
  - `mypy --ignore-missing-imports --explicit-package-bases app tests`
- Start the service via Docker Compose (`compose.yaml` + `Dockerfile`), verifying readiness (`GET /ready`) and prediction (`POST /v1/predict`).

### Endpoints & Sample Payloads
- `GET /health`: returns `200` when the API process is up (even if the model is not loaded).
- `GET /ready`: returns `200` when the model is loaded and ready, or `503` when unavailable.
- `POST /v1/predict`:
  - Valid request example:
    `{"delay_hours": 30.0, "failed_delivery_attempts": 2, "alternative_available": false}`
    Returns `200` with `{"priority": ..., "score": ..., "model_version": ..., "threshold_used": ...}`.
  - Invalid input (e.g., fractional `failed_delivery_attempts`): returns `422`.
  - Model not loaded on a valid request: returns `503` (no silent default classification).

## 6. Retraining & Reproducibility
- Generate the synthetic dataset and train the model artifact (`model/istidrak_logreg_v1.joblib`) using the project's training script/notebook with `seed=42`, separating training and evaluation data before packaging into the Docker image.

## 7. Final Challenge Evidence & Reviewable Links
- **Repository:** https://github.com/ohoodanwar/istidrak-ohoodanwar
- **Pull Request:** https://github.com/ohoodanwar/istidrak-ohoodanwar/pull/1
- **Latest Verified Actions Run:** `Istidrak CI & Container Verification #7` (`Update README.md`) on `main` for commit `908298c` (status: green / passed; duration: `2m 6s`).
- **Previous Verified `main` Runs:** `#6` on commit `88ffa4e` (`2m 9s`, passed), `#5` on commit `c862916` (`2m 0s`, passed), and merged PR commit `816994b`.
- **Final Challenge Evidence Path:** Automated acceptance tests are in `tests/` (run via `pytest -v`), workflow verification is in `.github/workflows/ci.yml` (`verify-saved-image`), and runtime threshold settings are in `app/settings.py`.
- **Compose Verification Payload:** `{"delay_hours": 30.0, "failed_delivery_attempts": 2, "alternative_available": false}` against `POST /v1/predict` using the loaded `istidrak-triage:ci` image without rebuilding.

| Threshold setting | score | threshold_used | priority | Image ID |
| --- | --- | --- | --- | --- |
| `0.70` | `0.718406` | `0.70` | `high` | `sha256:bff56a5378d4a94ffb52c4763aab9f5e2c153325d798441e1fa688955281ca26` |
| `0.50` | `0.718406` | `0.50` | `high` | `sha256:bff56a5378d4a94ffb52c4763aab9f5e2c153325d798441e1fa688955281ca26` |

**Diagnostic note:** A configuration change that did not reach the application leaves `threshold_used` unchanged (or fails to apply the new environment setting to the running container), whereas a change that did reach the application updates `threshold_used` to the configured threshold while a case's `score` may still stay on the same side of both `0.70` and `0.50` (for instance, when the model's score for a report is already `>= 0.70` or `< 0.50`).

## 8. Originality & AI Assistance
- This project was implemented for the Istidrak optional challenge using a deterministic synthetic dataset (`seed=42`) with no real personal, contact, address, or shipment data.
- AI assistance was used during development, debugging, CI/CD verification, and documentation drafting, with all code, tests, and workflow runs reviewed and verified.
