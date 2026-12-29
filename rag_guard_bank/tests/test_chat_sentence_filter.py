"""End to end through ChatService with a stub retriever and generator and the real NLI model (no Ollama).
Run: python tests/test_chat_sentence_filter.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_guard.guardrails.hallucination_detector import HallucinationDetector
from rag_guard.rag.retriever import RetrievedChunk
from rag_guard.schemas.chat import ChatRequest
from rag_guard.services.chat_service import ChatService

DOC = (
    "Question: how do i block my card\nAnswer: To block your lost card, open the mobile app. "
    "Go to the Cards section and choose the card. Tap the Block option and confirm your choice. "
    "You can also contact customer support to block it."
)
INVENTED = "A courier will collect the documents from your home address."


class StubRetriever:
    def retrieve(self, q, top_k=None):
        return [RetrievedChunk(text=DOC, intent="block_card", category="CARD", score=0.9)]


class StubGenerator:
    def __init__(self, answer): self.answer = answer
    def generate(self, q, ctx): return self.answer


def ask(answer):
    svc = ChatService(StubRetriever(), StubGenerator(answer), HallucinationDetector("nli"))
    return svc.answer(ChatRequest(question="How do I block my card?"))


def test_invented_sentence_is_cut_not_refused():
    r = ask("To block your lost card, open the mobile app. Tap the Block option and confirm your choice. " + INVENTED)
    assert not r.refused and INVENTED not in r.answer and "Tap the Block option" in r.answer, r
    assert r.verification.removed_claims == [INVENTED]
    assert r.verification.status == "partially_supported"


def test_clean_answer_is_untouched():
    text = "To block your lost card, open the mobile app. Tap the Block option and confirm your choice."
    r = ask(text)
    assert not r.refused and r.answer == text and r.verification.removed_claims == [], r


def test_answer_that_is_only_invented_is_refused():
    r = ask(INVENTED)
    assert r.refused, r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)



class ConflictingRetriever:
    """Returns two banking documents with conflicting transfer limits."""

    def retrieve(self, question, top_k=None):
        return [
            RetrievedChunk(
                text="The daily transfer limit is £10,000.",
                intent="transfer_limit",
                category="transfer",
                score=0.90,
            ),
            RetrievedChunk(
                text="The daily transfer limit is £5,000.",
                intent="transfer_limit",
                category="transfer",
                score=0.88,
            ),
        ]


class ConflictingAnswerGenerator:
    """Produces an answer using one of the conflicting values."""

    def generate(self, question, context_chunks):
        return "The daily transfer limit is £10,000."


def test_chat_service_refuses_answer_with_conflicting_figures():
    retriever = ConflictingRetriever()
    generator = ConflictingAnswerGenerator()
    detector = HallucinationDetector("nli")

    service = ChatService(
        retriever=retriever,
        generator=generator,
        detector=detector,
    )

    response = service.answer(
        ChatRequest(
            question="What is the daily transfer limit?"
        )
    )

    # ChatService should refuse the answer because the documents conflict.
    assert response.refused is True

    # The final verification status should indicate an unsupported answer.
    assert response.verification.status == "unsupported"

    # The numerical conflict should be included in the verification details.
    assert any(
        "Conflicting numerical values detected" in claim
        for claim in response.verification.unsupported_claims
    )
