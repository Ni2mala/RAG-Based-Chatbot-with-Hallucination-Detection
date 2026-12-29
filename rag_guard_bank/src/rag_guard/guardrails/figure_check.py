
import re

_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)

_FIGURE = re.compile(
    r"(?P<currency>[$£€])?\s*"
    r"(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?P<percent>%)?"
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_STOP_WORDS = set(
    "a an the is are was were be been being to of and or in on at "
    "for with from by this that it as per".split()
)


def _figures(text: str) -> set[str]:
    """Extract bare numeric values, ignoring currency and percentage symbols."""
    return {
        match.group("number").replace(",", "")
        for match in _FIGURE.finditer(text)
    }


def _normalise_value(match: re.Match) -> tuple[str, str, str]:
    """Preserve currency and percentage when comparing numerical facts."""
    number = str(float(match.group("number").replace(",", "")))
    currency = match.group("currency") or ""
    percent = match.group("percent") or ""

    return number, currency, percent


def _extract_facts(text: str) -> list[dict]:
    """
    Extract numbers and the descriptive words in their sentence.

    Example:
        'The daily transfer limit is £5,000.'

    Produces a fact with:
        key: daily transfer limit
        value: 5000, £, no percentage
    """
    facts = []

    sentences = _SENTENCE_SPLIT.split(text)

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        for match in _FIGURE.finditer(sentence):
            description = (
                sentence[:match.start()] + " " + sentence[match.end():]
            )

            # Remove punctuation and normalise descriptive words.
            words = re.findall(r"[a-z]+", description.lower())

            key_words = [
                word for word in words
                if word not in _STOP_WORDS and len(word) > 2
            ]

            if len(key_words) < 2:
                continue

            facts.append({
                "key": set(key_words),
                "value": _normalise_value(match),
                "number": match.group("number").replace(",", ""),
            })

    return facts


def unsupported_figures(answer: str, contexts: list[str]) -> list[str]:
    """
    Find numbers in the answer that do not appear in any retrieved context.

    Numbered list markers are ignored.
    """
    stripped = _LIST_MARKER.sub("", answer)

    known = _figures(
        _LIST_MARKER.sub("", "\n".join(contexts))
    )

    return sorted(
        figure
        for figure in _figures(stripped)
        if figure not in known
    )


def conflicting_figures(
    answer: str,
    contexts: list[str],
    similarity_threshold: float = 0.7,
) -> list[str]:
    """
    Find answer figures where retrieved contexts contain a different
    numerical value for a sufficiently similar sentence description.

    This is a conservative lexical check, not a general semantic
    contradiction detector.
    """
    answer = _LIST_MARKER.sub("", answer)

    answer_facts = _extract_facts(answer)

    context_text = _LIST_MARKER.sub(
        "",
        "\n".join(contexts),
    )

    context_facts = _extract_facts(context_text)

    conflicts = []

    for answer_fact in answer_facts:
        for context_fact in context_facts:

            answer_key = answer_fact["key"]
            context_key = context_fact["key"]

            union = answer_key | context_key

            if not union:
                continue

            similarity = len(answer_key & context_key) / len(union)

            if similarity < similarity_threshold:
                continue

            if answer_fact["value"] == context_fact["value"]:
                continue

            description = " ".join(sorted(answer_key))

            conflict = (
                f"{answer_fact['number']} "
                f"({description}; retrieved value: "
                f"{context_fact['number']})"
            )

            if conflict not in conflicts:
                conflicts.append(conflict)

    return sorted(conflicts)
