from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import CLAIMS_CSV, DATA_DIR, RANDOM_STATE

# Risk offsets: positive means claims with that value go wrong more often.
PAYERS = {"Aetna": -0.20, "Cigna": 0.80, "UnitedHC": 0.25, "Medicare": -0.70, "BCBS": 0.45}
PROVIDERS = {"Dr. Rao": -0.35, "Dr. Shah": 0.65, "Dr. Lee": 0.00, "Dr. Patel": 0.30, "Dr. Iyer": -0.50}
DIAGNOSIS_CODES = {"M54.5": 0.00, "J06.9": 0.35, "E11.9": -0.30, "I10": -0.15, "R51": 0.40}

# Procedures differ in price, not in administrative risk.
CPT_BASE_AMOUNT = {"99213": 210, "99214": 300, "99215": 420, "97110": 140, "20610": 520, "93000": 95}
CPT_WEIGHTS = [0.30, 0.22, 0.15, 0.13, 0.10, 0.10]

DENIAL_REASONS = [
    "missing_auth",
    "eligibility_lapse",
    "duplicate_claim",
    "coding_error",
    "non_covered_service",
    "late_filing",
    "medical_necessity",
]
DENIAL_REASON_WEIGHTS = [0.22, 0.18, 0.14, 0.16, 0.12, 0.10, 0.08]

TARGET_MIX = {"Paid": 0.70, "Partially_Paid": 0.20, "Denied": 0.10}

# Rows are [Paid, Partially_Paid, Denied], columns [admin_risk, amount_risk].
# Paid is the reference class, so its row is zero.
RISK_LOADINGS = np.array(
    [
        [0.0, 0.0],
        [0.8, 3.8],
        [4.8, 1.0],
    ]
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _standardise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std()


def _fit_biases(base_logits: np.ndarray, target_mix: dict[str, float], iterations: int = 200) -> np.ndarray:
    """Nudge each class bias by log(target share / current share) until the mix matches."""
    target = np.array([target_mix["Paid"], target_mix["Partially_Paid"], target_mix["Denied"]])
    biases = np.array([0.0, -1.5, -2.5])

    for _ in range(iterations):
        current = _softmax(base_logits + biases).mean(axis=0)
        biases = biases + np.log(target / current)
        biases = biases - biases[0]  # Paid stays the reference
    return biases


def generate_claims(n_rows: int = 500, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    payer = rng.choice(list(PAYERS), size=n_rows, p=[0.26, 0.20, 0.22, 0.18, 0.14])
    provider = rng.choice(list(PROVIDERS), size=n_rows)
    diagnosis_code = rng.choice(list(DIAGNOSIS_CODES), size=n_rows)
    cpt_code = rng.choice(list(CPT_BASE_AMOUNT), size=n_rows, p=CPT_WEIGHTS)
    patient_age = rng.integers(18, 90, size=n_rows)

    # The bill is the procedure's usual price times a lognormal multiplier, so
    # billed_amount and cpt_code are correlated the way real data is.
    base_amount = np.array([CPT_BASE_AMOUNT[c] for c in cpt_code], dtype=float)
    price_multiplier = rng.lognormal(mean=0.0, sigma=0.30, size=n_rows)
    billed_amount = np.round(base_amount * price_multiplier, 2)

    admin_risk = (
        np.array([PAYERS[p] for p in payer])
        + np.array([PROVIDERS[p] for p in provider])
        + np.array([DIAGNOSIS_CODES[d] for d in diagnosis_code])
        + rng.normal(0.0, 0.30, size=n_rows)  # noise, so no model can be perfect
    )
    amount_risk = (
        _standardise(np.log(price_multiplier))
        + 0.30 * _standardise(patient_age)
        + rng.normal(0.0, 0.30, size=n_rows)
    )

    base_logits = np.column_stack([admin_risk, amount_risk]) @ RISK_LOADINGS.T
    probs = _softmax(base_logits + _fit_biases(base_logits, TARGET_MIX))

    labels = np.array(["Paid", "Partially_Paid", "Denied"])
    status = np.array([rng.choice(labels, p=row) for row in probs])

    denial_reason = np.where(
        status == "Denied",
        rng.choice(DENIAL_REASONS, size=n_rows, p=DENIAL_REASON_WEIGHTS),
        "",
    )

    return pd.DataFrame(
        {
            "id": np.arange(1, n_rows + 1),
            "payer": payer,
            "provider": provider,
            "cpt_code": cpt_code,
            "diagnosis_code": diagnosis_code,
            "billed_amount": billed_amount,
            "patient_age": patient_age,
            "status": status,
            "denial_reason": denial_reason,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic claims CSV.")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--out", type=str, default=str(CLAIMS_CSV))
    args = parser.parse_args()

    df = generate_claims(args.rows, args.seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} rows to {args.out}")
    print("Class mix (%):")
    print(df["status"].value_counts(normalize=True).mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
