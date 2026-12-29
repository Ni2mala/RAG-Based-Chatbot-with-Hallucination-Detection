# Chapter 1: Introduction

## 1.1 Background

Banks increasingly answer routine customer questions through digital channels. Many of these questions are repetitive and procedural: how to block a card, how to make a transfer, or how to recover a password. A conversational system that can answer them accurately would be available at any hour and would leave staff free for cases that need judgement. Large language models make such systems far easier to build than earlier rule-based chatbots, because they accept questions phrased in many different ways and reply in fluent language.

That fluency is also a risk. A language model can produce statements that read as authoritative but are unsupported or false, a behaviour usually called hallucination (Ji et al., 2023). In many settings an occasional error is an inconvenience. In banking it can matter much more. A customer who is told of a fee that does not exist, a processing time that is wrong, or a procedure the bank does not offer may act on that information, lose money or miss a deadline, and reasonably hold the bank responsible. A chatbot in this setting therefore needs to do more than answer well on average. It needs a way to recognise when it should not answer.

Retrieval-Augmented Generation (RAG) is a widely used approach to this problem. Instead of relying only on what the model absorbed during training, a RAG system first retrieves passages from a chosen collection of documents and then asks the model to answer using those passages (Lewis et al., 2020). This ties answers to material that an organisation controls and can update without retraining the model. Retrieval does not, however, remove hallucination. The retrieved passages may be only partly relevant, they may not contain the answer at all, or the model may add details that go beyond them (Zhang and Zhang, 2025). The question is then how to detect such unsupported content and what to do when it is found.

## 1.2 Problem statement

This project addresses the following problem: how can a banking chatbot based on RAG detect answers, or parts of answers, that are not supported by its documents, and prevent them from reaching the customer, without refusing so many legitimate questions that it stops being useful?

The two halves of that sentence pull against each other. A system that refuses everything never states anything false, but it has no value. A system that answers everything is helpful until it invents something. Any mitigation method has to be judged on both sides: how much unsupported content it stops, and how many answerable questions it wrongly turns away. Both are measured in this study.

A further constraint is that the whole system runs locally on consumer hardware. No customer question is sent to an external model provider, which is attractive for a domain concerned with data protection, but it limits the size of the models that can be used and affects response time.

## 1.3 Aim and objectives

The aims set out in the approved proposal are:

1. To develop a domain chatbot using Retrieval-Augmented Generation.
2. To investigate how hallucination appears in RAG-generated responses.
3. To design a method for detecting or reducing hallucinated answers.

These are pursued through the following objectives:

1. Review the literature on RAG, hallucination and hallucination mitigation.
2. Select a suitable dataset of banking customer queries.
3. Build a RAG chatbot over that dataset as a working prototype.
4. Design and implement a mitigation layer that checks generated answers against the retrieved evidence.
5. Compare the behaviour of the system with and without the mitigation layer, and between its detection methods.

Objectives 3 and 4 make explicit two steps that the proposal described in its methodology and timeline rather than in its list of objectives.

## 1.4 Research questions

- **RQ1.** What causes hallucination in a RAG-based chatbot?
- **RQ2.** How can hallucination be detected in chatbot responses?
- **RQ3.** How effective is a mitigation layer in reducing unsupported answers?

RQ1 is addressed mainly through the literature review and through analysis of the failures observed in the prototype. RQ2 is addressed by the design of the detection methods, and RQ3 by the evaluation.

## 1.5 Approach

The study follows a build-and-evaluate approach. The knowledge base and test questions are drawn from the Bitext retail banking dataset, a publicly available synthetic dataset of 25,545 rows, so no real customer records are used. Documents are embedded and stored in a Chroma vector database. A locally hosted language model, llama3.2, generates answers from the retrieved passages.

Several safeguards surround the generator. A keyword filter blocks recognised prompt-injection attempts, and a relevance threshold refuses questions for which retrieval finds nothing suitable. Each generated answer is then examined by two detectors: a natural language inference (NLI) model, which tests whether the retrieved text supports each claim, and a language model acting as a judge. A separate rule blocks answers containing figures that do not appear in the documents, and sentences that appear to be invented are removed before the answer is shown.

The evaluation uses 129 questions, of which 78 can be answered from the knowledge base and 51 cannot. It compares the system without a detector, with each detector alone and with both combined. A second test introduces artificial faults into answers to measure what the safeguards catch.

## 1.6 Scope

The project delivers a research prototype, not a production banking service. It does not access accounts, carry out transactions or authenticate customers, and it handles single questions in English rather than extended conversations. Its documents are synthetic, so the results do not show how it would perform on a real bank's material.

No human annotators labelled the generated answers. The study therefore does not report a hallucination rate for naturally produced answers. It reports how often unanswerable questions are answered, how often answerable questions are refused, how detectors respond to deliberately inserted faults, and how close delivered answers are to the dataset's reference replies. This is a narrower measure than the hallucination rate and factuality comparison anticipated in the proposal, and the consequences are discussed in Chapter 5.

One change of tooling should also be noted. The proposal named LangChain as an example of a framework to be used. The implemented system calls the models through Ollama directly. The reasons are given in Chapter 3.

## 1.7 Contribution

The project does not propose a new detection model. Its contribution lies in combining existing techniques in a working, locally run banking assistant and in measuring what each safeguard adds. The evaluation also shows where the combination falls short, in particular with invented claims that reuse the wording of the source documents and with informally written or misspelled questions. Reporting these limits is intended to help anyone considering a similar system judge what further protection it would need.

## 1.8 Structure of the dissertation

Chapter 2 reviews the literature on RAG, the causes of hallucination, and methods for detecting and mitigating it. Chapter 3 describes the methodology, the design decisions and the alternatives considered. Chapter 4 presents the results of the evaluation. Chapter 5 discusses those results against the research questions, considers legal, social and ethical issues, and makes recommendations for deployment. Chapter 6 concludes and identifies future work.

## References for this chapter

Ji, Z. et al. (2023) 'Survey of hallucination in natural language generation', *ACM Computing Surveys*, 55(12), pp. 1-38. doi:10.1145/3571730.

Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *arXiv*, 2005.11401.

Zhang, W. and Zhang, J. (2025) 'Hallucination mitigation for retrieval-augmented large language models: a review', *Mathematics*, 13(5), 856. doi:10.3390/math13050856.
