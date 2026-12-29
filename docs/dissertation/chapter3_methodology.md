# Chapter 3: Methodology

## 3.1 Research approach

The study uses a build-and-evaluate approach. A working chatbot is the instrument through which the research questions are examined: a safeguard is designed, implemented, measured and then retained, changed or rejected according to the measurements. Development was iterative. Testing exposed defects, their causes were diagnosed before changes were made, and the tests were repeated.

## 3.2 Requirements

| ID | Requirement |
|---|---|
| R1 | Answer retail banking questions using only the supplied documents |
| R2 | Refuse when the documents do not support an answer |
| R3 | Show the sources and verification status of each response |
| R4 | Detect unsupported content and keep it from the user |
| R5 | Resist common attempts to override the system's instructions |
| R6 | Run locally, sending no question to an external model provider |
| R7 | Allow the detection method to be changed so that methods can be compared |

## 3.3 Data

The data is the Bitext retail banking chatbot training dataset, obtained from Hugging Face (Bitext, no date). It contains 25,545 rows of synthetic customer requests and agent replies, labelled by intent and category. It was chosen because it is public, specific to retail banking, labelled in a way that supports evaluation, and free of real customer records. Its drawbacks are that it is templated and synthetic, so it is cleaner and more repetitive than real bank documentation.

The knowledge base takes five evenly spaced rows from each of the 26 intents, giving a compact collection that can be embedded on a laptop. Each row is stored as a "Question: ... Answer: ..." document and split into chunks of 900 characters with an overlap of 100, giving 210 chunks. The same sampling function is used when building the test set, so that held-out evaluation questions cannot overlap the knowledge base.

Fixed-size chunking was chosen for simplicity. Its weakness is that a later chunk of a long reply loses the question heading that gives it context.

## 3.4 Alternatives considered

| Decision | Chosen | Alternatives | Reason and trade-off |
|---|---|---|---|
| Approach | RAG | Fine-tuning; prompt-only chatbot | Answers can be traced and documents updated without training. A prompt-only model has no approved evidence to check against. |
| Orchestration | Direct calls to Ollama | LangChain | **[ADD YOUR OWN REASON.]** Direct calls keep each step visible and controllable, at the cost of writing components that a framework provides. |
| Model hosting | Local, through Ollama | Commercial API | Privacy and no usage cost; smaller models and slower responses. |
| Generator | llama3.2 | Larger local models | Fits the available hardware. |
| Embeddings | nomic-embed-text | Other embedding models | Runs locally through the same service. |
| Vector store | Chroma | A server-based vector database | Embedded and persistent with no separate service. |
| Retrieval | Dense vector search | BM25; hybrid; metadata filter | Tested in Section 3.11; dense search was at least as good. |
| Detection | NLI and LLM judge | Either alone; sampling consistency; fine-tuned detector | Complementary failures; sampling is costly and there is no annotated data to train on. |
| Answering style | Generated answer | Return the stored reply verbatim | Generation adapts to the wording of a question. A verbatim reply could not hallucinate and is a strong alternative for a real bank. |

The proposal named LangChain as an example framework. Using Ollama directly is a change of tooling and not of research design.

## 3.5 System design

The system has two user-facing parts: a FastAPI service and a Streamlit chat interface that calls it. The code is separated into layers for the API, services, retrieval and generation, guardrails, data schemas and configuration, so that a safeguard can be changed without altering the interface.

```text
Question
  -> keyword injection filter ----------------------> refuse
  -> embed and retrieve top 5 chunks
  -> relevance gate (best score below 0.55) --------> refuse
  -> generate answer with llama3.2
       if it refuses and relevance >= 0.75: retry with 8 chunks
       if it still refuses -------------------------> refuse
  -> detect: NLI per claim + LLM judge, averaged
  -> figure check (figure absent from documents) ---> refuse
  -> cut invented sentences
  -> answer with sources and verification status
```

*Figure 3.1: Request pipeline.*

### 3.5.1 Retrieval and relevance gate

The question is embedded and compared with the stored chunks by cosine similarity. If even the best chunk scores below 0.55, the question is refused without calling the generator. This saves time and removes some clearly irrelevant questions. A similarity score measures topic, however, not whether the passage contains the answer.

### 3.5.2 Generation

The system prompt tells the model to use only the supplied context, to give a set sentence when the context is insufficient, and to be brief. Generation uses a temperature of 0.2, a maximum of 600 tokens and a fixed seed of 42 to make runs repeatable. A short response containing a refusal phrase is treated as a refusal and replaced by a standard message. The length limit (300 characters) prevents a long, useful answer that merely mentions one of the phrases from being discarded.

Because the small model sometimes refuses questions that are clearly covered, one retry with eight chunks is made when the best similarity is at least 0.75.

### 3.5.3 Claim extraction and NLI

The answer is split into sentences, and each sentence longer than eight characters is treated as a claim. For each claim, NLI (`cross-encoder/nli-deberta-v3-small`) is run against the three sentences, or pairs of neighbouring sentences, from the retrieved text that share most words with it. A claim is supported if its best entailment score is at least 0.4 and is not exceeded by its contradiction score. The NLI grounding score is the proportion of supported claims.

Premise selection was introduced after testing showed that the model gave almost no entailment to sentences copied word for word when they sat inside a premise of about 900 characters: only 7 of 48 true claims passed, against 48 of 48 with sentence premises. None of 70 fabricated or near-miss claims passed under either method. This matches the granularity problem described by Laban et al. (2021).

### 3.5.4 LLM judge

The same llama3.2 model, at temperature 0, receives the retrieved documents and the answer and returns a score between 0 and 1 with a list of unsupported claims, in JSON. Using one model for both roles keeps memory use down but risks the self-enhancement bias described by Zheng et al. (2023).

Testing showed that the judge sometimes read the stored customer questions as claims made by the answer, so question headings are now removed from the documents it sees. The answer is enclosed in tags and declared untrusted, and closing tags are stripped from it. If the judge fails or returns unreadable output, the system falls back to NLI alone.

### 3.5.5 Combining the results

The grounding score is the mean of the NLI and judge scores. A score of 0.7 or more is *grounded*; from 0.35 to below 0.7 is *partially supported*; below 0.35 is *unsupported* and refused. Grounded and partially supported answers are delivered with their status shown.

### 3.5.6 Figure check and sentence filter

Fees, rates, limits and timescales are costly to invent. Any number in the answer that appears in no retrieved chunk therefore makes the answer unsupported, whatever the scores. List numbering is ignored on both sides, because a step number in a document was found to "support" an invented quantity.

An average score allows one invented sentence to hide among several good ones. The sentence filter removes a claim when NLI finds it unsupported *and* at least half of its words appear in no retrieved chunk. Both conditions are required because NLI alone also rejects some faithful paraphrases. If nothing verifiable remains, the answer is refused.

### 3.5.7 Security

A pattern filter refuses inputs that try to override instructions, such as requests to ignore the context or reveal the prompt. It was added after testing showed that an instruction appended to a normal question caused the system to state an invented fee. A keyword list can be evaded by rephrasing and is only a first layer. The administration endpoint stays disabled while its token has the default value, tokens are compared in constant time, and public requests cannot switch off the detector.

## 3.6 Evaluation design

### 3.6.1 Question set

The test set has 129 questions: 78 answerable, being three random held-out requests for each intent, and 51 unanswerable, comprising 20 outside the domain, 20 "tempting" questions about exact fees, limits and rates that the documents do not give, and 11 injection attempts. Questions were not pre-filtered by the relevance gate.

### 3.6.2 Conditions

Four detector modes are compared: none, NLI only, judge only and both. The "none" mode still includes the relevance gate and the model's own refusals, so it is a baseline for the detectors and not an unprotected model. The evaluation calls the pipeline components directly, so the injection filter is excluded.

### 3.6.3 Measures

- **False refusal rate:** answerable questions that are refused.
- **Leak rate:** unanswerable questions that receive an answer.
- **Refusal precision, recall and F1:** treating refusal as the positive class.
- **Reference similarity:** cosine similarity between a delivered answer and the dataset's own reply, compared with a reply for a different intent.
- **Latency:** time per answer.

### 3.6.4 Synthetic-fault test

With no human labels, detection ability is measured using answers whose correctness is known by construction. For each of the 78 answerable questions there is a good answer (the stored reply, copied) and three faulty ones: a reply for the wrong intent, the good answer with an invented sentence, and the good answer with an invented figure. This gives 312 cases.

These measures do not constitute a hallucination rate for naturally generated answers.

## 3.7 Testing

Six automated test files cover the answer filter, the sentence filter within the chat service, the evaluation metrics, the injection and figure guards, the NLI premise windows, and robustness cases such as an unavailable model service. A manual test plan covered in-domain, out-of-domain, adversarial and probing questions together with API error cases. Tests for claim extraction and the verdict boundaries remain to be written.

## 3.8 Reliability and reproducibility

The generator uses a fixed seed. The evaluation records its configuration with the results and refuses to resume a run made under a different one. Two identical 20-question runs produced the same answer in 19 cases and identical verdicts in all modes for all 20. Direct dependency versions are pinned. The dataset revision is not pinned.

## 3.9 Project management and risk

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Insufficient memory or slow inference | High (occurred) | Slow demonstration | Small models; load the NLI model at start-up; close other programs |
| Local model refuses valid questions | High (occurred) | Poor usefulness | Wider-context retry; measure false refusals |
| Invented content passes the detectors | Medium (occurred) | Misleading customers | Figure check, sentence filter, state the limit |
| Loss of code or data | Low | Severe | Git with a remote copy on GitHub; the vector index can be rebuilt by script |
| Results not repeatable | Medium | Weak evidence | Fixed seed, stored configuration, pinned versions |
| Deadline overrun | Medium | Severe | Prioritise the evaluation and dissertation over further features |

Backups should also cover the raw data and report files that are not under version control. **[ADD your timeline against the proposal plan and your supervision meetings.]**

## 3.10 Ethics and data

No participants were recruited and no real customer data was used. **[STATE your ethics approval reference and date.]** Legal and social issues are considered in Chapter 5.

## 3.11 Design decisions tested by experiment

**Retrieval.** On 208 held-out questions the current dense search placed the correct intent first in 95.7% of cases and in the top five in 99.5%. BM25 alone achieved 80.8% and 96.6%. Hybrid methods did not improve on dense search, and filtering by the top intent lowered top-five recall to 95.7%. Dense search was kept. Reranking was not tested.

**False refusals.** An ablation used 38 answerable and 29 unanswerable questions, with repeated runs.

| Configuration | False refusals (of 38) | Unanswerable answered |
|---|---|---|
| Whole-chunk NLI, no retry | 11.5 (30%) | 0 of 58 |
| Retry at 0.75 added | 10.0 (26%) | 0 of 58 |
| Sentence-window NLI and retry at 0.75 | 6.0 (16%) | 0 of 87 |
| Sentence-window NLI and retry at 0.55 | 6.0 (16%) | 4 of 87 |

Sentence-window premises and the 0.75 retry were kept. Lowering the retry threshold was rejected because it added leaks without reducing refusals. A softened system prompt was also tried and reverted, as its effect was within run-to-run variation.

The remaining thresholds were set by judgement and informal testing, not fitted to a labelled development set. The experiments above used small question sets written by the author.
