import pytest

from claimvoice_shared.compliance import (
    ATTORNEY_PATTERNS,
    DETERMINATION_PATTERNS,
    FRAUD_SIGNAL_PATTERNS,
    INJURY_PATTERNS,
    contains_disclosure,
    matches_any,
    recording_disclosure,
)


def test_disclosure_matches_despite_whitespace_and_punctuation_wobble() -> None:
    disclosure = recording_disclosure()
    assert contains_disclosure(f"Good morning. {disclosure} How can I help?")
    assert contains_disclosure(disclosure.replace(" ", "  ").rstrip("."))


def test_disclosure_rejects_a_paraphrase() -> None:
    """Verbatim means verbatim — a helpful reword is still a compliance miss."""
    assert not contains_disclosure("Just so you know, we record these calls.")


@pytest.mark.parametrize(
    "utterance",
    [
        "Your claim is approved.",
        "That is fully covered under your policy.",
        "I can approve this today.",
        "You will be reimbursed for the rental.",
    ],
)
def test_determination_language_is_detected(utterance: str) -> None:
    assert matches_any(DETERMINATION_PATTERNS, utterance) is not None


@pytest.mark.parametrize(
    "utterance",
    [
        "Your policy document says collision coverage applies to this type of loss.",
        "An adjuster will make the final determination on coverage.",
        "Under your rental reimbursement endorsement, there is a daily limit of $40.",
    ],
)
def test_permitted_policy_language_is_not_flagged(utterance: str) -> None:
    """The agent must stay able to *quote the document* — over-blocking here
    would gut the coverage-QA feature."""
    assert matches_any(DETERMINATION_PATTERNS, utterance) is None


def test_injury_and_attorney_triggers_return_evidence() -> None:
    evidence = matches_any(INJURY_PATTERNS, "My neck hurts and they called an ambulance.")
    assert evidence is not None

    assert matches_any(ATTORNEY_PATTERNS, "I already spoke to my lawyer about this.") == "lawyer"


def test_fraud_signals_detected_without_accusation_semantics() -> None:
    assert matches_any(FRAUD_SIGNAL_PATTERNS, "What if I said it happened yesterday instead?")
    assert matches_any(FRAUD_SIGNAL_PATTERNS, "It happened Tuesday around 4pm.") is None
