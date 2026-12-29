# Chapter 6: Conclusions and Future Work

## 6.1 Conclusions

This project built a locally run retail banking chatbot using Retrieval-Augmented Generation and examined how unsupported answers can be detected and withheld. The system retrieves from a vector database, generates with a small language model and then applies several safeguards: a relevance gate, NLI and a language model judge, a check on figures, a sentence filter and an injection filter.

On 129 questions, the combined detectors prevented any answer to the 51 unanswerable questions, compared with six answers without them, while false refusals rose from 12 to 14 of 78. Combining NLI with the judge performed better than either alone. A fault test showed that averaged scores miss a single invented sentence and that neither model detected invented figures, and that targeted rules closed much of this gap.

The main conclusion is that verification after generation is a worthwhile addition to retrieval, but that it should be built in layers and tested against known faults. It does not make the system reliably free of hallucination. Inventions that reuse the wording of the sources, partially supported answers and refusals of informally written questions remain unresolved. The results come from synthetic data, small question sets and no human labelling, and should be read as evidence about this prototype.

## 6.2 Future work

- Human annotation of natural answers, to measure a hallucination rate and calibrate thresholds.
- Evaluation on real, larger and less repetitive documents.
- Checking at the level of atomic facts, following Min et al. (2023).
- A separate and stronger judge, or a detector fine-tuned on annotated data (Niu et al., 2023).
- Removing claims the judge reports as unsupported, after measuring the harm to good answers.
- Spelling normalisation before retrieval, with a leak test.
- A trained injection classifier in place of the pattern list.
- Comparison with returning the stored reply verbatim.
- Multi-turn conversation.
