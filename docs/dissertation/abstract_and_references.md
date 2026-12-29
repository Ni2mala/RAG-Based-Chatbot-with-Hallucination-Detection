# Abstract

Language models can state unsupported information fluently, which is a serious risk for a banking chatbot. This project developed a locally run Retrieval-Augmented Generation (RAG) chatbot for retail banking questions, using a public synthetic dataset, and investigated how unsupported answers can be detected and withheld. Answers are checked by a natural language inference (NLI) model and a language model judge, supported by a relevance gate, a rule for figures absent from the sources, a filter that removes invented sentences and a prompt-injection filter. Four detector configurations were compared on 129 questions, with a further test using deliberately faulty answers. Without a detector, 6 of 51 unanswerable questions were answered; with both detectors none was, while refusals of answerable questions rose from 12 to 14 of 78. The combination outperformed either detector alone. However, averaged scores missed single invented sentences, neither model detected invented figures, and only 54% of inventions reusing the sources' wording were removed. No human labels were collected, so no hallucination rate for natural answers is reported. The study concludes that layered verification reduces, but does not eliminate, unsupported answers.

**Keywords:** Retrieval-Augmented Generation; hallucination detection; natural language inference; LLM-as-a-judge; banking chatbot.

---

# References

**[CHECK every entry against the source, and replace arXiv entries with the published versions where they exist.]**

Bitext (no date) *Bitext retail banking LLM chatbot training dataset*. Available at: https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset (Accessed: [DATE]).

Chowdhury, T. (2026) 'Retrieval-Augmented Generation (RAG) for large language models: a comprehensive survey', *International Journal on Engineering Artificial Intelligence Management, Decision Support, and Policies*, 3(1), pp. 9-21. doi:10.63503/j.ijaimd.2026.233.

Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. (2023) 'Ragas: automated evaluation of retrieval augmented generation', *arXiv*, 2309.15217.

European Union (2024) *Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act)*.

Financial Conduct Authority (2022) *PS22/9: A new Consumer Duty*. London: Financial Conduct Authority.

Gao, Y. et al. (2023) 'Retrieval-augmented generation for large language models: a survey', *arXiv*, 2312.10997.

Greshake, K. et al. (2023) 'Not what you've signed up for: compromising real-world LLM-integrated applications with indirect prompt injection', *arXiv*, 2302.12173.

He, P., Gao, J. and Chen, W. (2021) 'DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', *arXiv*, 2111.09543.

Huang, L. et al. (2023) 'A survey on hallucination in large language models: principles, taxonomy, challenges, and open questions', *arXiv*, 2311.05232.

Ji, Z. et al. (2023) 'Survey of hallucination in natural language generation', *ACM Computing Surveys*, 55(12), pp. 1-38. doi:10.1145/3571730.

Laban, P., Schnabel, T., Bennett, P.N. and Hearst, M.A. (2021) 'SummaC: re-visiting NLI-based models for inconsistency detection in summarization', *arXiv*, 2111.09525.

Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *arXiv*, 2005.11401.

Liu, N.F. et al. (2023) 'Lost in the middle: how language models use long contexts', *arXiv*, 2307.03172.

Manakul, P., Liusie, A. and Gales, M.J.F. (2023) 'SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models', *arXiv*, 2303.08896.

Min, S. et al. (2023) 'FActScore: fine-grained atomic evaluation of factual precision in long form text generation', *arXiv*, 2305.14251.

*Moffatt v. Air Canada* (2024) BCCRT 149.

Niu, C. et al. (2023) 'RAGTruth: a hallucination corpus for developing trustworthy retrieval-augmented language models', *arXiv*, 2401.00396.

Zhang, W. and Zhang, J. (2025) 'Hallucination mitigation for retrieval-augmented large language models: a review', *Mathematics*, 13(5), 856. doi:10.3390/math13050856.

Zheng, L. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *arXiv*, 2306.05685.

**[ADD references for llama3.2, nomic-embed-text, Ollama, Chroma, FastAPI, Streamlit and the UK data protection legislation.]**
