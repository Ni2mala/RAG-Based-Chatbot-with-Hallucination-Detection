# Dissertation plan (structure and sources only)

Write the text yourself. Discuss AI use with your supervisor and declare it as the policy requires.
Target about 17,500 words, leaving a margin under the 20,000 limit. Deadline: 12 Jan 2027, 19:30.
Use your student ID only, not your name.

## Chapters

| Section | Words | Questions to answer | Your material |
|---|---|---|---|
| Abstract | 300 | Problem, method, main result, limit | Write last |
| 1 Introduction | 1,500 | Why do wrong answers matter in banking? Aims, objectives, research questions, scope, changes from the proposal | Proposal |
| 2 Literature review | 5,000 | See below | Reference list |
| 3 Methodology | 4,500 | Alternatives considered, why each choice, design, risks, data recovery, testing | `PROGRESS.md`, `docs/analysis/`, code |
| 4 Results | 2,500 | What did you measure and find? Report only, no argument | `docs/EVALUATION_V2.md`, `rag_guard_bank/reports/` |
| 5 Discussion and recommendations | 2,500 | Why those results? Answer each research question, limits, legal, social and ethical issues, deployment advice | `docs/QA_REPORT.md` |
| 6 Conclusions | 900 | What was achieved against each objective? Future work | |

Appendices (outside the word count): install and run instructions, prompts, configuration, test results, AI-use statement.

## Chapter 2 outline

| Part | Words | Compare and judge | Sources |
|---|---|---|---|
| RAG: how it works and its variants | 1,200 | Retrieval and generation; where it can fail | Lewis; Gao; Chowdhury |
| Hallucination: types and causes | 1,100 | Intrinsic and extrinsic; retrieval failure and generation failure | Ji; Huang; Liu |
| Detection | 1,500 | NLI, LLM-as-judge, sampling consistency, atomic facts | Laban; He; Zheng; Manakul; Min; Es |
| Mitigation | 800 | Prevent, filter, refuse; cost of false refusals | Zhang and Zhang |
| Evaluation, security and the gap | 400 | Benchmarks, prompt injection, what your project adds | Niu; Greshake |

## Chapter 3 decisions to justify

- Ollama with direct calls, not LangChain (the proposal named LangChain).
- Chroma, `nomic-embed-text`, llama3.2, DeBERTa NLI.
- Chunk size 900 characters, top 5, relevance cutoff 0.55, grounding threshold 0.7. State that thresholds were not tuned on labelled data.
- Two detectors, the figure check and the sentence filter.
- Alternative to discuss: returning the stored answer verbatim.

## Results to report carefully

- With no detector, 6 of 51 unanswerable questions were answered; with both detectors, 0.
- Wrong refusals: 12 of 78 with no detector, 14 of 78 with both.
- These are not a hallucination rate: there are no human labels.
- The synthetic faults are easier than natural ones.

## References (Harvard)

Titles, authors and years were checked on arXiv or Crossref on 10 Dec 2026. Read each paper before citing it.
Several arXiv papers were later published at conferences: cite the published version, and match your department's Harvard style.

- Chowdhury, T. (2026) 'Retrieval-Augmented Generation (RAG) for large language models: a comprehensive survey', *International Journal on Engineering Artificial Intelligence Management, Decision Support, and Policies*, 3(1), pp. 9-21. doi:10.63503/j.ijaimd.2026.233.
- Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. (2023) 'Ragas: automated evaluation of retrieval augmented generation', *arXiv*, 2309.15217.
- Gao, Y. et al. (2023) 'Retrieval-augmented generation for large language models: a survey', *arXiv*, 2312.10997.
- Greshake, K. et al. (2023) 'Not what you've signed up for: compromising real-world LLM-integrated applications with indirect prompt injection', *arXiv*, 2302.12173.
- He, P., Gao, J. and Chen, W. (2021) 'DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', *arXiv*, 2111.09543.
- Huang, L. et al. (2023) 'A survey on hallucination in large language models: principles, taxonomy, challenges, and open questions', *arXiv*, 2311.05232.
- Ji, Z. et al. (2023) 'Survey of hallucination in natural language generation', *ACM Computing Surveys*, 55(12), pp. 1-38. doi:10.1145/3571730.
- Laban, P., Schnabel, T., Bennett, P.N. and Hearst, M.A. (2021) 'SummaC: re-visiting NLI-based models for inconsistency detection in summarization', *arXiv*, 2111.09525.
- Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *arXiv*, 2005.11401.
- Liu, N.F. et al. (2023) 'Lost in the middle: how language models use long contexts', *arXiv*, 2307.03172.
- Manakul, P., Liusie, A. and Gales, M.J.F. (2023) 'SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models', *arXiv*, 2303.08896.
- Min, S. et al. (2023) 'FActScore: fine-grained atomic evaluation of factual precision in long form text generation', *arXiv*, 2305.14251.
- Niu, C. et al. (2023) 'RAGTruth: a hallucination corpus for developing trustworthy retrieval-augmented language models', *arXiv*, 2401.00396.
- Zhang, W. and Zhang, J. (2025) 'Hallucination mitigation for retrieval-augmented large language models: a review', *Mathematics*, 13(5), 856. doi:10.3390/math13050856.
- Zheng, L. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *arXiv*, 2306.05685.

Still to add yourself: the Bitext dataset, the models (llama3.2, nomic-embed-text), Ollama, Chroma, FastAPI and Streamlit, plus relevant law and guidance (for example UK GDPR and FCA material).
