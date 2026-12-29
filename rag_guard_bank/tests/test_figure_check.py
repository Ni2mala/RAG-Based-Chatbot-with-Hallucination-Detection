
import sys
from pathlib import Path

# Add the project's src directory to Python's import path.
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from rag_guard.guardrails.figure_check import (
    unsupported_figures,
    conflicting_figures,
)


def test_supported_figure_is_not_flagged():
    answer = "The daily transfer limit is £10,000."

    contexts = [
        "The daily transfer limit is £10,000."
    ]

    assert unsupported_figures(answer, contexts) == []
    assert conflicting_figures(answer, contexts) == []


def test_invented_figure_is_flagged():
    answer = "The daily transfer limit is £10,000."

    contexts = [
        "The daily transfer limit is £5,000."
    ]

    assert unsupported_figures(answer, contexts) == ["10000"]


def test_conflicting_retrieved_figures_are_detected():
    answer = "The daily transfer limit is £10,000."

    contexts = [
        "The daily transfer limit is £10,000.",
        "The daily transfer limit is £5,000.",
    ]

    assert unsupported_figures(answer, contexts) == []

    conflicts = conflicting_figures(answer, contexts)

    assert len(conflicts) == 1
    assert "10000" in conflicts[0]
    assert "5000" in conflicts[0]


def test_unrelated_figures_are_not_conflicts():
    answer = "The daily transfer limit is £10,000."

    contexts = [
        "The daily transfer limit is £10,000.",
        "The monthly account fee is £5.",
    ]

    assert conflicting_figures(answer, contexts) == []



from rag_guard.guardrails.hallucination_detector import (
    HallucinationDetector,
)


def test_detector_rejects_conflicting_numerical_values():
    detector = HallucinationDetector(mode="nli")

    comps = {
        "claims": 1,
        "nli": 1.0,
        "nli_unsupported": [],
        "invented": [],
        "llm": None,
        "llm_unsupported": [],
        "figures": [],
        "conflicts": [
            "10000 (daily transfer limit; retrieved value: 5000)"
        ],
        "nli_s": 0.1,
        "llm_s": 0.0,
    }

    result = detector._assemble("nli", comps)

    assert result.status == "unsupported"
    assert len(result.conflicting_figures) == 1
    assert any(
        "Conflicting numerical values" in claim
        for claim in result.unsupported_claims
    )