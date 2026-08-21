from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Snippet:
    reason_id: str
    keywords: tuple[str, ...]
    guidance: str


SNIPPETS: tuple[Snippet, ...] = (
    Snippet(
        "missing_auth",
        ("auth", "authorization", "preauth", "precert", "referral"),
        "Denied for missing prior authorization. Attach the authorization number and its "
        "approval date; if authorization was obtained retroactively, include the payer's "
        "retro-auth confirmation. If the service was urgent, cite the emergency exception "
        "in the plan document and attach the clinical note showing urgency.",
    ),
    Snippet(
        "eligibility_lapse",
        ("eligibility", "eligible", "coverage", "terminated", "inactive", "lapse"),
        "Denied for coverage not active on the date of service. Attach the eligibility "
        "verification captured on the service date (payer portal screenshot or 271 "
        "response) and the member ID card. If the patient changed plans, resubmit to the "
        "correct payer within that payer's filing window.",
    ),
    Snippet(
        "duplicate_claim",
        ("duplicate", "already", "resubmission", "same"),
        "Denied as a duplicate. Confirm whether the earlier claim was actually paid. If "
        "this is a distinct service on the same date, resubmit with the appropriate "
        "modifier (e.g. 76/77 for a repeat procedure) and a note explaining the second "
        "encounter.",
    ),
    Snippet(
        "coding_error",
        ("coding", "code", "invalid", "mismatch", "modifier", "cpt", "icd"),
        "Denied for a coding problem. Re-check the CPT/ICD pairing against the payer's "
        "current edit rules, confirm the units and modifiers, and resubmit as a corrected "
        "claim (not a new claim) with the original claim number referenced.",
    ),
    Snippet(
        "non_covered_service",
        ("non-covered", "noncovered", "not covered", "exclusion", "benefit"),
        "Denied as a non-covered benefit. Quote the plan language that covers the service, "
        "or if it is genuinely excluded, bill the patient only where a signed advance "
        "notice (e.g. ABN) exists. Request the specific exclusion clause from the payer in "
        "writing.",
    ),
    Snippet(
        "late_filing",
        ("late", "timely", "filing", "deadline", "untimely"),
        "Denied for untimely filing. Submit proof of the original timely submission: "
        "clearinghouse acknowledgement, payer claim number, or 277 status response. If the "
        "delay was caused by another payer's coordination of benefits, attach that payer's "
        "EOB with its date.",
    ),
    Snippet(
        "medical_necessity",
        ("necessity", "necessary", "not medically", "medical necessity", "criteria"),
        "Denied for medical necessity. Attach the clinical documentation that maps to the "
        "payer's published criteria: presenting symptoms, prior conservative treatment and "
        "its outcome, and the ordering provider's rationale. Request a peer-to-peer review "
        "if the criteria are met.",
    ),
    Snippet(
        "bundled_service",
        ("bundle", "bundled", "inclusive", "included", "global"),
        "Denied as bundled into another service. Verify the NCCI edit that applies; if the "
        "services were genuinely separate, resubmit with modifier 25 or 59 and "
        "documentation showing the distinct time, site or clinical indication.",
    ),
)

_MISSING = (
    "No specific guidance found for this denial reason. Request the payer's full "
    "remittance remark codes and route the claim to a human reviewer."
)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("_", " ")).strip()


def _contains_phrase(haystack: str, phrase: str) -> bool:
    """Whole-word match, so "late" does not match inside "unrelated"."""
    return f" {phrase} " in f" {haystack} "


def score_snippet(reason: str, snippet: Snippet) -> int:
    normalised = _normalise(reason)
    score = 3 if snippet.reason_id in reason.lower().strip().replace(" ", "_") else 0
    score += sum(
        1 for keyword in snippet.keywords if _contains_phrase(normalised, _normalise(keyword))
    )
    return score


def retrieve_guidance(denial_reason: str) -> dict:
    """Return the best-matching snippet for a free-text denial reason."""
    if not denial_reason or not denial_reason.strip():
        return {"matched": False, "reason_id": None, "score": 0, "guidance": _MISSING}

    best_score, best = max(
        ((score_snippet(denial_reason, s), s) for s in SNIPPETS), key=lambda pair: pair[0]
    )
    if best_score == 0:
        return {"matched": False, "reason_id": None, "score": 0, "guidance": _MISSING}

    return {
        "matched": True,
        "reason_id": best.reason_id,
        "score": best_score,
        "guidance": best.guidance,
    }


if __name__ == "__main__":
    for example in ["missing_auth", "claim filed after the timely filing deadline", "patient moved"]:
        result = retrieve_guidance(example)
        print(f"{example!r} -> {result['reason_id']} (score {result['score']})")
