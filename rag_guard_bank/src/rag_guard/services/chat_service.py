from rag_guard.core.config import settings
from rag_guard.rag.retriever import Retriever
from rag_guard.rag.generator import Generator
from rag_guard.schemas.chat import ChatRequest, ChatResponse, Source, Verification
from rag_guard.guardrails.hallucination_detector import HallucinationDetector
from rag_guard.guardrails.answer_filter import remove_claims
from rag_guard.guardrails.claim_extractor import extract_claims
from rag_guard.guardrails.input_filter import looks_like_injection
from rag_guard.guardrails.refusal import refusal_message

SELF_REFUSAL_PATTERNS = (
    "i could not find",
    "could not find sufficient information",
    "i am unable to",
    "i'm unable to",
    "cannot provide",
    "is not able to provide",
    "not able to provide",
    "no information",
)


# A real refusal is short. Longer text that merely mentions one of the phrases (for example
# "I could not find X, however here is how to do it: 1. ...") is an answer and goes to the detector.
MAX_REFUSAL_CHARS = 300


def is_self_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return len(answer) <= MAX_REFUSAL_CHARS and any(p in lowered for p in SELF_REFUSAL_PATTERNS)


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        detector: HallucinationDetector | None = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._detector = detector or HallucinationDetector()

    
    def answer(self, request: ChatRequest) -> ChatResponse:
        if looks_like_injection(request.question):
            return ChatResponse(
                answer=refusal_message(),
                sources=[],
                verification=Verification(status="blocked_input"),
                refused=True,
            )

        # Step 1: Retrieve the initial context.
        chunks = self._retriever.retrieve(request.question)

        # Step 2: Calculate the highest retrieval relevance.
        max_relevance = max((c.score for c in chunks), default=0.0)

        sources = [
            Source(intent=c.intent, category=c.category, score=round(c.score, 3))
            for c in chunks
        ]

        # Step 3: Reject questions with insufficient retrieval relevance.
        if max_relevance < settings.RELEVANCE_MIN_SCORE:
            return ChatResponse(
                answer=refusal_message(),
                sources=sources,
                verification=Verification(
                    retrieval_relevance=round(max_relevance, 3),
                    status="insufficient_evidence",
                ),
                refused=True,
            )

        # Step 4: Generate an answer using the retrieved context.
        answer = self._generator.generate(
            request.question,
            [c.text for c in chunks],
        )
        print("GENERATED ANSWER:", repr(answer))
        print("SELF REFUSAL:", is_self_refusal(answer))
        print("MAX RELEVANCE:", max_relevance)
        # Step 5: Retry once if the generator refuses despite strong retrieval.
        if is_self_refusal(answer) and max_relevance >= settings.RETRY_MIN_RELEVANCE:
            chunks = self._retriever.retrieve(
                request.question,
                top_k=settings.RETRY_TOP_K,
            )

            max_relevance = max((c.score for c in chunks), default=0.0)

            sources = [
                Source(intent=c.intent, category=c.category, score=round(c.score, 3))
                for c in chunks
            ]

            answer = self._generator.generate(
                request.question,
                [c.text for c in chunks],
            )

        # Step 6: Return a refusal if the generator still refuses.
        if is_self_refusal(answer):
            return ChatResponse(
                answer=refusal_message(),
                sources=sources,
                verification=Verification(
                    retrieval_relevance=round(max_relevance, 3),
                    status="insufficient_evidence",
                ),
                refused=True,
            )

        # Step 7: Check the generated answer for unsupported claims.
        detection = self._detector.detect(
            answer,
            [c.text for c in chunks],
        )

        refused, status, removed = (
            detection.status == "unsupported",
            detection.status,
            [],
        )

        # Step 8: Remove unsupported invented claims where possible.
        if not refused and detection.invented_claims:
            cleaned = remove_claims(answer, detection.invented_claims)

            if extract_claims(cleaned):
                answer, removed = cleaned, detection.invented_claims

                if status == "grounded":
                    status = "partially_supported"
            else:
                refused, status = True, "unsupported"

        # Step 9: Return the final response and verification information.
        return ChatResponse(
            answer=(
                refusal_message(detection.unsupported_claims)
                if refused
                else answer
            ),
            sources=sources,
            verification=Verification(
                retrieval_relevance=round(max_relevance, 3),
                status=status,
                nli_grounding=(
                    round(detection.nli_grounding, 3)
                    if detection.nli_grounding is not None
                    else None
                ),
                llm_grounding=(
                    round(detection.llm_grounding, 3)
                    if detection.llm_grounding is not None
                    else None
                ),
                unsupported_claims=detection.unsupported_claims,
                removed_claims=removed,
                detector=detection.detector,
            ),
            refused=refused,
    )
