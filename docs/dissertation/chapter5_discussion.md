# Chapter 5: Discussion and Recommendations

## 5.1 RQ1: What causes hallucination in a RAG-based chatbot?

The literature locates causes in both retrieval and generation (Zhang and Zhang, 2025). In this prototype retrieval was rarely the source of failure: the correct intent appeared in the top five results for 99.5% of held-out questions. This reflects the templated dataset and should not be expected of real documentation.

The observed problems arose mainly from generation and from the gap between topical relevance and answerability. A question about an exact fee retrieves documents on the right subject that contain no fee. The retrieval score looks healthy, and whether the system stays truthful then depends on the model admitting that it does not know. The generator usually did, but not always. A second cause was user input that steered the model, as when an appended instruction produced an invented fee. A third was the addition of generic procedural detail, such as menu paths, that the documents did not state; this is a plausible source of many partially supported answers, although without human labels it cannot be quantified.

## 5.2 RQ2: How can hallucination be detected?

No single method was sufficient. NLI alone refused 30% of answerable questions, because it penalises paraphrase and generic sentences. The judge alone was better at 22% but, in the fault test, rejected 9% of good answers and caught only a third of invented claims. Their average gave the fewest false refusals among detector modes. The low correlation between their scores (0.378) is consistent with their measuring different things.

Two findings qualify the value of the model-based detectors. First, a proportion-based score cannot expose one bad sentence among many good ones: before the filter was added, the combined detector refused none of the answers containing an invented claim. This is the weakness of proportional scoring noted in Chapter 2. Second, neither model caught invented figures; a short deterministic rule caught all of them. Simple rules suited to a domain can cover failures that general models miss.

The design of the NLI input mattered as much as the choice of model. Passing whole chunks as premises produced false alarms on text copied verbatim. A detector should be tested on inputs whose answers are known before its scores are trusted.

## 5.3 RQ3: How effective is the mitigation layer?

On the evaluation set the layer reduced unanswerable questions answered from 6 of 51 to none, at the cost of two additional false refusals and about 1.2 seconds. In the fault test it kept every invented sentence and figure of the tested kinds from the user without altering good answers.

These results must be read with care.

- The baseline already had a relevance gate and the model's own caution, which together handled most unanswerable questions. The detector's contribution is the remainder.
- Zero leaks in 51 questions does not establish a zero rate. By the "rule of three", the data remain consistent with a true rate of up to about 6%.
- Only half of inventions that reuse the documents' wording were removed, and these are probably closer to real errors than the easier kind.
- About a fifth of wrong-topic answers were not refused.
- Nearly a third of delivered answers were partially supported, and their accuracy is unknown.

The layer therefore reduces unsupported answers but does not guarantee their absence.

## 5.4 Appraisal against the objectives

| Objective | Assessment |
|---|---|
| Review the literature | Met in Chapter 2 |
| Select a dataset | Met; its synthetic nature limits generalisation |
| Build a prototype | Met |
| Design a mitigation layer | Met, with known gaps |
| Compare with and without mitigation | Largely met; no hallucination rate or human assessment of factuality |

## 5.5 Limitations

1. No human faithfulness labels were collected. Refusal correctness is not the same as factual accuracy.
2. The answerable questions are variants of the templates behind the knowledge base, so results are probably optimistic.
3. The author wrote the unanswerable questions and fault templates, which may favour the design.
4. The samples are small and each configuration was run once with a fixed seed. The seed gives repeatability, not robustness.
5. Thresholds were not fitted to labelled data.
6. Generator and judge are the same model.
7. The most frequent false refusals were the generator's own, notably for slang and misspelled questions. A misspelled request about making a transfer scored 0.60, below the retry threshold, and was refused.
8. Response time on an 8 GB laptop was far too slow for customer use.

## 5.6 Legal, social and ethical issues

**Accuracy and liability.** An organisation may be held responsible for what its chatbot tells customers. In *Moffatt v. Air Canada* (2024 BCCRT 149), a Canadian tribunal found the airline liable for inaccurate information given by its chatbot. The decision does not bind UK courts but illustrates the risk.

**Consumer protection.** In the United Kingdom, the Financial Conduct Authority's Consumer Duty requires firms to act to deliver good outcomes for retail customers, including support that meets their needs and communications they can understand (Financial Conduct Authority, 2022). Both a wrong answer and an unjustified refusal could work against this.

**Data protection.** The prototype uses no real personal data. In service, customers would type account details into the chat, so the processing would fall under the UK General Data Protection Regulation and the Data Protection Act 2018, requiring a lawful basis, data minimisation, security and limits on retention. Local hosting reduces transfers to third parties but does not remove these duties.

**Transparency.** Customers should know they are talking to software. The European Union's AI Act includes transparency duties for systems that interact with people (European Union, 2024).

**Fairness and accessibility.** The tendency to refuse informal or misspelled questions is not neutral. It is likely to affect people with dyslexia, those writing in a second language and those unfamiliar with banking terms. This should be tested directly and corrected before any deployment.

**Security.** The pattern filter can be bypassed, and the public chat endpoint has no authentication or rate limit.

**Social effects.** Automation can improve access to help while reducing human contact. A clear route to a person should always remain.

**Use of the sources.** The dataset, models and libraries are third-party work, used under their licences and attributed. **[CHECK each licence and list it in an appendix.]**

## 5.7 Recommendations for deployment

The prototype should not be put in front of customers as it stands. Before deployment:

1. Build the knowledge base from approved, version-controlled bank documents with a named owner.
2. Label a sample of real answers by hand and set thresholds from it.
3. Consider returning approved text verbatim for high-risk subjects such as fees, rates and limits.
4. Withhold, or send to a human, answers that are only partially supported on high-risk subjects.
5. Handle misspelling and informal language, testing that leaks do not rise.
6. Add authentication, rate limiting, HTTPS, logging with personal data removed, and monitoring of refusals.
7. Use hardware sized for the models and load-test it.
8. Test adversarially, including instructions planted in documents.
9. Provide a visible handover to a human agent.

## 5.8 Reflection

**[WRITE THIS SECTION YOURSELF.** What went well, what you would do differently, what you learned, and how you used AI assistance.]
