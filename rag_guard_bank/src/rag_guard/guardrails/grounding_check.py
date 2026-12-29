
import re
from typing import Sequence

from transformers import pipeline

from rag_guard.core.config import settings
from rag_guard.core.logging import get_logger

logger = get_logger(__name__)

LABEL_BY_INDEX = {
    0: "contradiction",
    1: "entailment",
    2: "neutral",
}

_STOP = set(
    "a an the to of and or in on at for you your our is are be "
    "can will with this that it as by from if any have has please".split()
)

_QA_HEADER = re.compile(r"^Question:.*?\nAnswer:\s*", re.DOTALL)

WINDOWS_PER_CLAIM = 3


def _tokens(text: str) -> set[str]:
    """Extract meaningful words from text."""
    return {
        word
        for word in re.findall(r"[a-z']+", text.lower())
        if word not in _STOP and len(word) > 2
    }


def _windows(context: str) -> list[str]:
    """Create individual sentence windows and neighbouring sentence pairs."""
    body = _QA_HEADER.sub("", context)

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", body)
        if len(part.strip()) > 8
    ]

    individual = sentences

    pairs = [
        " ".join(sentences[i:i + 2])
        for i in range(len(sentences) - 1)
    ]

    return individual + pairs


def invented_claims(
    checks: Sequence[dict],
    contexts: Sequence[str],
    min_novelty: float,
) -> list[str]:
    """
    Identify claims that are unsupported by NLI and contain mostly
    words absent from all retrieved contexts.
    """

    known = (
        set().union(*[_tokens(context) for context in contexts])
        if contexts
        else set()
    )

    invented = []

    for result in checks:
        words = _tokens(result["claim"])

        if (
            not result["supported"]
            and words
            and len(words - known) / len(words) >= min_novelty
        ):
            invented.append(result["claim"])

    return invented


class GroundingChecker:

    def __init__(self, model_name: str | None = None) -> None:
        model = model_name or settings.NLI_MODEL

        logger.info("Loading NLI model %s ...", model)

        self._pipe = pipeline(
            "text-classification",
            model=model,
            device=-1,
        )

        try:
            id2label = self._pipe.model.config.id2label or {}

            self._index_to_name = {
                int(key): str(value).strip().lower()
                for key, value in id2label.items()
            }

        except Exception:
            self._index_to_name = dict(LABEL_BY_INDEX)

        self._name_to_index = {
            value: key
            for key, value in self._index_to_name.items()
        }

    def _resolve(self, label: str) -> str:
        """Convert model labels into contradiction, entailment or neutral."""

        name = label.strip().lower()

        if name in self._name_to_index:
            return self._index_to_name[
                self._name_to_index[name]
            ]

        match = re.fullmatch(r"label_(\d+)", name)

        if match:
            return self._index_to_name.get(
                int(match.group(1)),
                name,
            )

        return name

    def check(
        self,
        claims: Sequence[str],
        contexts: Sequence[str],
        entail_threshold: float = 0.4,
    ) -> list[dict]:

        # Convert retrieved documents into smaller sentence windows.
        windows = [
            window
            for context in contexts
            for window in _windows(context)
        ]

        results = []

        for claim in claims:

            claim_tokens = _tokens(claim)

            # Select the three windows with the greatest word overlap.
            best = sorted(
                windows,
                key=lambda window: len(
                    claim_tokens & _tokens(window)
                ),
                reverse=True,
            )[:WINDOWS_PER_CLAIM]

            window_scores = []

            for context_window in best:

                predictions = self._pipe(
                    {
                        "text": context_window,
                        "text_pair": claim,
                    },
                    truncation=True,
                    top_k=len(self._index_to_name),
                )

                # Normalise the model output.
                if isinstance(predictions, dict):
                    flat_predictions = [predictions]

                else:
                    flat_predictions = []

                    for item in predictions:
                        if isinstance(item, list):
                            flat_predictions.extend(item)
                        else:
                            flat_predictions.append(item)

                # Get the three class probabilities for this window.
                scores = {}

                for prediction in flat_predictions:

                    label = self._resolve(
                        prediction["label"]
                    )

                    if label in {
                        "entailment",
                        "contradiction",
                        "neutral",
                    }:
                        scores[label] = float(
                            prediction["score"]
                        )

                required_labels = {
                    "entailment",
                    "contradiction",
                    "neutral",
                }

                if not required_labels.issubset(scores):
                    logger.warning(
                        "Incomplete NLI predictions for claim: %s",
                        claim,
                    )
                    continue

                # Compare entailment and contradiction from the same window.
                margin = (
                    scores["entailment"]
                    - scores["contradiction"]
                )

                window_scores.append({
                    "entailment": scores["entailment"],
                    "contradiction": scores["contradiction"],
                    "neutral": scores["neutral"],
                    "margin": margin,
                })

            # No usable predictions: mark the claim unsupported.
            if not window_scores:

                results.append({
                    "claim": claim,
                    "supported": False,
                    "entailment": 0.0,
                    "contradiction": 0.0,
                    "neutral": 0.0,
                })

                continue

            # Select the window with the strongest evidence for entailment.
            best_window = max(
                window_scores,
                key=lambda item: item["margin"],
            )

            entailment_score = best_window["entailment"]
            contradiction_score = best_window["contradiction"]

            supported = (
                entailment_score >= entail_threshold
                and best_window["margin"] > 0
            )

            # Save the assessment for this claim.
            results.append({
                "claim": claim,
                "supported": supported,
                "entailment": entailment_score,
                "contradiction": contradiction_score,
                "neutral": best_window["neutral"],
            })

            logger.debug(
                "Claim: %s | Supported: %s | "
                "Entailment: %.4f | Contradiction: %.4f",
                claim,
                supported,
                entailment_score,
                contradiction_score,
            )

        return results
