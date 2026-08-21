# Claim Outcome Prediction

Predicts whether an insurance claim will be Paid, Partially_Paid or Denied from its details
(payer, provider, CPT code, diagnosis code, billed amount, patient age), and serves the trained
model over a small FastAPI app.

The dataset is simulated, 500 rows, imbalanced at roughly 70 / 20 / 10 as the task asks.

## Layout

```
src/config.py            paths and column names used by both training and the API
src/generate_data.py     synthetic dataset generator
src/features.py          engineered features as sklearn transformers, plus the pipeline
src/train.py             split, model selection, evaluation, saves the artifacts
src/appeal_guidance.py   bonus: keyword lookup of appeal guidance snippets
api/schemas.py           request/response models and input validation
api/main.py              /health, /predict, /appeal-guidance
data/claims.csv          generated dataset
artifacts/               model.joblib, metrics.json, evaluation_report.md
```

`data/claims.csv` and the trained model are included, so the API can be started without running
the training step first.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

```bash
python -m src.generate_data      # writes data/claims.csv
python -m src.train              # writes artifacts/
uvicorn api.main:app --reload    # docs at http://127.0.0.1:8000/docs
```

Both scripts use `random_state=42`, so the numbers below reproduce exactly.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"payer":"Aetna","provider":"Dr. Rao","cpt_code":"99213","diagnosis_code":"M54.5","billed_amount":220.00,"patient_age":45}'
```

```json
{
  "predicted_status": "Paid",
  "probabilities": { "Paid": 0.8399, "Partially_Paid": 0.1529, "Denied": 0.0072 }
}
```

Bad input returns 400 with the field named:

```json
{
  "error": "Invalid request payload.",
  "details": [{ "field": "billed_amount", "message": "Value error, must be a number, not text" }]
}
```

Same for a missing field, an out-of-range value, a negative amount or an unexpected extra field.
FastAPI answers validation failures with 422 by default; one exception handler in `api/main.py`
converts that to 400 because the task asks for a 400-style error.

## Step 1: data preparation

`train_test_split(..., stratify=y)` gives 400 train / 100 test rows and keeps the 70/20/10 mix on
both sides. With only 48 Denied rows in total, a plain random split could leave 4 or 5 of them in
the test set and make that class's metrics meaningless.

Four columns are engineered on top of the six raw ones:

| column | how it is computed | why |
| --- | --- | --- |
| `payer_denial_rate` | share of that payer's training claims that were Denied, smoothed towards the global rate | payers differ in how often they deny, and this turns a category into one ordered number |
| `provider_denial_rate` | same, grouped by provider | picks up billing quality and case mix per provider |
| `billed_vs_cpt_median` | `billed_amount / median amount for that cpt_code in training` | $600 is normal for CPT 20610 and extreme for 93000, so the raw amount needs procedure context |
| `log_billed_amount` | `log1p(billed_amount)` | amounts are right-skewed, and the log makes the relationship closer to linear |

Smoothing is `(denied + k * global_rate) / (total + k)` with `k = 10`, so a payer seen twice in
training does not get a 0.0 or 1.0. Unseen categories fall back to the global rate, which is what
the API needs when a request names a new payer.

## Step 2: model

One `sklearn.Pipeline` holds the three feature transformers, then a `ColumnTransformer` with
`OneHotEncoder(handle_unknown="ignore")` on the four categoricals and `StandardScaler` on the six
numerics, then the classifier.

Two algorithms were compared, both with inverse-frequency class weights:

- `LogisticRegression(max_iter=2000, class_weight="balanced")`
- `RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample")`

Selection is by `StratifiedKFold(n_splits=5)` cross-validation on the training set only, scored
by macro-F1.

| candidate | CV macro-F1 (train) |
| --- | --- |
| logistic_regression | 0.703 |
| random_forest | 0.636 |

Logistic regression won, which fits the data: the outcome is driven by an additive risk score, and
with 400 rows the forest adds more variance than the signal justifies. It is refit on the full
training set and the whole pipeline is saved with `joblib`, so serving needs no retraining.

## Step 3: evaluation

Accuracy alone is misleading here: always answering "Paid" scores 0.70 accuracy and 0.0 recall on
Denied. Full output is in `artifacts/evaluation_report.md`, with a JSON copy in
`artifacts/metrics.json`.

Held-out test set, 100 rows: accuracy 0.740, macro-F1 0.599, baseline 0.700.

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| Paid | 0.89 | 0.80 | 0.84 | 70 |
| Partially_Paid | 0.68 | 0.75 | 0.71 | 20 |
| Denied | 0.20 | 0.30 | 0.24 | 10 |

Out-of-fold over all 500 rows (5-fold, every row scored by a model that never saw it): accuracy
0.762, macro-F1 0.692.

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| Paid | 0.92 | 0.75 | 0.83 | 351 |
| Partially_Paid | 0.67 | 0.81 | 0.73 | 101 |
| Denied | 0.40 | 0.75 | 0.52 | 48 |

| actual \ predicted | Paid | Partially_Paid | Denied |
| --- | --- | --- | --- |
| Paid | 263 | 37 | 51 |
| Partially_Paid | 15 | 82 | 4 |
| Denied | 8 | 4 | 36 |

Both are reported because the test set holds only 10 Denied claims, so a single claim moving
changes that recall by 0.10. The out-of-fold pass scores all 48 Denied rows instead of 10, which
is why the two views of the same model disagree on that class.

### Weakest class

Denied. Out-of-fold recall is reasonable at 0.75, but precision is 0.40: of every 5 claims flagged
as denials, 3 were actually paid. That is the cost of `class_weight="balanced"`, which buys recall
on the rare class by lowering the bar for predicting it. Partially_Paid is fine at F1 0.73 because
it has its own driver in the data, an unusually large bill for the procedure.

The next thing I would add is claim-history features: the payer's rolling denial rate over its last
N claims, the provider's recent denial streak, prior denials for that CPT/payer pair, each with a
time cutoff so a row only sees earlier claims. The current rate features are static per category,
so the model cannot tell an improving provider from a deteriorating one.

## Data leakage

- The rate features use the labels, so computing them over the full CSV would let test outcomes
  shape a training feature. As transformers inside the pipeline, `fit` sees training rows only and
  `transform` reuses those statistics for the test rows and for live requests. Cross-validation
  gets the same guarantee, which is what makes the out-of-fold numbers honest.
- `denial_reason` is in the CSV but not in the feature set: it only exists once a claim has been
  denied, so it would look near-perfect in training and be unavailable at prediction time.
- The test set is scored once, at the end. Model selection uses CV on the training set.

## Bonus: appeal guidance

`src/appeal_guidance.py` holds 8 hand-written snippets, one per common denial reason.
`retrieve_guidance(denial_reason)` scores each: +3 if the reason contains its id, +1 per keyword
matched on a whole-word basis, so a keyword like "late" does not match inside a word such as
"unrelated". With no match it returns the fallback and `matched: false` rather than the closest
guess. Also exposed as `POST /appeal-guidance`.

```bash
curl -X POST http://127.0.0.1:8000/appeal-guidance \
  -H "Content-Type: application/json" -d '{"denial_reason":"no prior authorization on file"}'
```

### Reducing hallucination risk if an LLM drafted the appeal letter

- Retrieve first, then generate: the prompt carries only the retrieved snippet and the claim's own
  fields, and the model is told to write from those alone.
- If nothing matched, skip the LLM and send it to a human. No snippet means no grounded content,
  which is exactly when a model starts inventing policy.
- Use a fixed letter template with slots, so the model fills fields instead of composing free-form
  claims about coverage.
- Forbid new specifics: no invented dates, authorization numbers, amounts or plan citations.
  Anything unknown has to come out as a visible placeholder.
- Check the draft before showing it. Every number, date and code in the output must appear in the
  claim record or the snippet, otherwise reject and retry once.
- Keep the letter short, temperature low, and attach the snippet to the draft so a reviewer can see
  what it was based on. Require human sign-off before anything reaches a payer.
- Track the share of drafts edited before sending, so a regression after a prompt change is visible.

## Assumptions and shortcuts

- Synthetic data. Outcomes come from two latent risk scores plus noise, so no model can be
  perfect. The absolute metrics say more about the generator than about real claims; the pipeline
  is the deliverable.
- No hyperparameter search beyond the two-candidate comparison. With 400 training rows a grid
  search mostly fits noise.
- One split for the headline numbers, plus out-of-fold metrics because the Denied class is too
  small for a single split to measure well. No nested CV.
- Probabilities are used as returned. If they drove routing thresholds I would check a reliability
  curve first.
- The API has no auth, rate limiting or request logging, and loads the model in a single process.
- `patient_age` is capped at 101 and `billed_amount` at 10,000 in the request schema. Sanity
  bounds, not domain rules.
