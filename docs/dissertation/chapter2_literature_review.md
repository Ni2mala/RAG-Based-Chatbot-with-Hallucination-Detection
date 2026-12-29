# Chapter 2: Literature Review

## 2.1 Scope of the review

This chapter reviews the research that informs the design of a banking chatbot able to recognise unsupported answers. It covers Retrieval-Augmented Generation, the nature and causes of hallucination, methods for detecting and mitigating it, approaches to evaluation, and the security of systems that place retrieved text and user input into a model prompt. It closes by identifying the gap that this project addresses.

## 2.2 Retrieval-Augmented Generation

### 2.2.1 Origin and principle

A large language model stores what it has learned in its parameters. Lewis et al. (2020) observed that such models can retain much factual knowledge but have a limited ability to access it precisely, to show where it came from, and to update it. Their Retrieval-Augmented Generation models combined this parametric memory with a non-parametric memory: a dense vector index of Wikipedia queried by a neural retriever. On knowledge-intensive tasks the combined models generated more specific and factual language than a comparable model without retrieval.

The principle has since been adopted widely, usually in a simpler form than the original. Lewis et al. fine-tuned the retriever and generator together. Many current systems instead take a pre-trained model, retrieve passages for each question, and insert them into the prompt with an instruction to answer from them. This requires no training, which makes it practical for an organisation with a changing body of documents, but it also means that nothing forces the model to obey the instruction.

### 2.2.2 Paradigms

Gao et al. (2023) describe the development of RAG as three paradigms. In Naive RAG, documents are indexed, the passages closest to a query are retrieved, and the model generates from them. Advanced RAG adds steps before and after retrieval, such as rewriting the query or reordering results. Modular RAG treats the pipeline as interchangeable components that can be rearranged for a task. Their survey identifies retrieval, augmentation and generation as the three foundations of any such system, and presents hallucination, outdated knowledge and untraceable reasoning as the problems RAG is intended to ease. Chowdhury (2026) provides a further recent survey of the area.

The paradigms are useful for locating this project. Its pipeline is close to Naive RAG in how it indexes and retrieves, and adds components after generation. This is a deliberate emphasis: the research questions concern what happens to an answer once it has been written, more than how to retrieve better.

### 2.2.3 Where a RAG pipeline can fail

Retrieval narrows the problem of factual accuracy but introduces dependencies of its own. The relevant passage may be absent from the collection. It may be present but ranked too low to be retrieved. It may be retrieved but used badly. Liu et al. (2023) showed that language models do not use long inputs evenly: performance is often highest when the relevant information is at the beginning or end of the context, and drops markedly when it is in the middle. Adding more passages is therefore not a reliable remedy, because each one lengthens the context in which the useful material must be found.

## 2.3 Hallucination

### 2.3.1 Definitions

In their survey of natural language generation, Ji et al. (2023) describe hallucination as the production of unintended text that degrades performance and fails to meet users' expectations, and review it across tasks including summarisation, dialogue and question answering. A distinction common in this literature is between *intrinsic* hallucination, where output contradicts the source, and *extrinsic* hallucination, where output cannot be verified from the source. Both matter in a RAG system. An answer that states a different procedure from the retrieved document contradicts it. An answer that adds a fee the document never mentions may not contradict anything, yet it is unsupported and, for a customer, just as harmful.

Huang et al. (2023) focus on large language models and describe hallucination as the generation of plausible but non-factual content. They argue that the open-ended, general-purpose nature of these models creates challenges distinct from those of earlier task-specific systems, and they propose a taxonomy together with an account of contributing factors.

This project adopts an operational definition suited to RAG: a claim is hallucinated if it is not supported by the retrieved documents. The definition concerns *faithfulness* to the evidence and not truth in the world. A claim may be true and still count as unsupported, which is the appropriate standard for a bank that wants its assistant to state only approved information. Conversely, a faithful answer is wrong if the document itself is wrong, and no detector of this kind can discover that.

### 2.3.2 Causes in retrieval-augmented systems

Zhang and Zhang (2025) review hallucination specifically in retrieval-augmented models and organise its causes by the sub-tasks of the retrieval and generation phases. Their framing makes clear that a wrong answer can originate on either side. On the retrieval side, the query may be unclear, the knowledge source may be incomplete, or the retrieved passages may be irrelevant. On the generation side, the model may ignore the context, combine passages wrongly, or fill gaps from its own parameters.

Three consequences follow for design. First, a check on retrieval quality can stop some errors before any text is generated. Second, good retrieval does not remove the need to check the output. Third, diagnosing a failure requires knowing which side caused it, so that the right component is changed.

Niu et al. (2023) give direct evidence that the problem persists with retrieval. Their RAGTruth corpus contains nearly 18,000 responses naturally generated by several language models in RAG settings, manually annotated for hallucination at the level of cases and words. They note that, despite retrieval, models may still present claims that are unsupported by or contradict the retrieved content.

## 2.4 Detecting hallucination

### 2.4.1 Natural language inference

Natural language inference (NLI) is the task of deciding whether a *premise* entails, contradicts or is neutral towards a *hypothesis*. Treating the source document as premise and a generated claim as hypothesis turns detection into a classification problem that a small model can solve quickly.

Earlier work had found NLI models uncompetitive for detecting inconsistency. Laban et al. (2021) traced this to a mismatch of granularity: the models are trained on pairs of sentences but were being applied to whole documents. Their SummaC method splits documents into sentences, scores sentence pairs and aggregates the results, and reached state-of-the-art balanced accuracy on a benchmark of six inconsistency detection datasets. The finding is specific to summarisation, but the underlying point applies to any use of NLI on long evidence. Chapter 3 reports that this project met the same problem and adopted a related solution.

The NLI model used here belongs to the DeBERTaV3 family. He, Gao and Chen (2021) improved the pre-training of DeBERTa using replaced token detection and gradient-disentangled embedding sharing, with strong results on language understanding benchmarks. The attraction for this project is that a small variant can run on a processor alone.

NLI has limits as a detector. It judges one premise against one hypothesis, so a claim that draws on two separate passages may appear unsupported. Faithful paraphrase may score low. A score is also only as meaningful as the claim: a sentence such as an offer of further help asserts nothing that a document could entail.

### 2.4.2 Language models as judges

A second approach asks a language model to assess the answer. Zheng et al. (2023) examined strong models as judges of chat assistants and found that GPT-4 agreed with human preferences over 80% of the time, comparable with agreement between humans. They also documented biases towards position and verbosity, a tendency for models to favour their own output, and limited reasoning ability.

Two cautions apply to transferring this result. The study measured preference between responses, not faithfulness to a source. And its encouraging figures were obtained with strong models. A small local model acting as judge, particularly of its own output, is exposed to the self-enhancement and reasoning limits the authors describe. Its verdicts therefore need to be tested and not assumed.

### 2.4.3 Consistency between samples

Manakul, Liusie and Gales (2023) proposed SelfCheckGPT, which needs no external database. If a model knows a fact, repeated samples tend to agree on it; if it is inventing, they tend to diverge and contradict one another. The method performed well at identifying non-factual sentences in generated biographies.

The method suits situations with no reference documents. A RAG system has the retrieved documents, so checking against them is more direct. Sampling also multiplies generation cost, which is significant on limited hardware, and a model that makes the same error consistently would pass.

### 2.4.4 Fine-grained verification

Min et al. (2023) argued that judging a long answer as simply right or wrong hides the mixture of supported and unsupported statements it often contains. Their FActScore breaks a text into atomic facts and reports the proportion supported by a reliable source, with an automated estimator using retrieval and a language model.

The idea of scoring parts instead of wholes informs this project, which checks an answer sentence by sentence. A sentence is a coarser unit than an atomic fact, and may contain one true and one false statement. Splitting into atomic facts requires further model calls, which was judged too costly here. FActScore also shows a weakness of any proportion: one serious invention among many correct statements barely lowers the score. Chapter 4 shows this occurring in practice.

### 2.4.5 Trained detectors and evaluation frameworks

Niu et al. (2023) showed that a relatively small model fine-tuned on high-quality annotated data could detect hallucination competitively with prompting a much larger model. This is a promising route, but it depends on annotated data from the target domain, which this project does not have.

Es et al. (2023) introduced Ragas, a framework that evaluates a RAG pipeline without human-annotated references, separating the quality of retrieval, the faithfulness of generation and the quality of the answer. Reference-free evaluation makes rapid iteration possible. Its limitation is that when a language model computes the metrics, the evaluation inherits that model's errors.

### 2.4.6 Comparison

| Method | Needs source documents | Relative cost | Main weakness |
|---|---|---|---|
| NLI | Yes | Low | Sensitive to premise length and paraphrase |
| LLM judge | Yes | Medium to high | Bias and weak reasoning in small models |
| Sampling consistency | No | High | Misses consistent errors |
| Atomic fact scoring | Yes or external source | High | Many model calls |
| Fine-tuned detector | Yes | Low once trained | Needs annotated data |

No method dominates. NLI and a judge fail for different reasons, which motivates combining them, provided the combination is shown to be better than either alone.

## 2.5 Mitigating hallucination

Mitigation can act at several points. Before generation, a system can improve the query and the retrieval, or decline to answer when retrieval finds nothing relevant. During generation, instructions can direct the model to use only the context and to admit when it cannot answer. After generation, a system can verify the answer and then correct it, remove the unsupported parts or refuse. Zhang and Zhang (2025) review techniques for the retrieval and generation phases and also consider detection followed by correction.

Each action has a cost. Refusal is safe but unhelpful, and a system that refuses legitimate questions pushes customers to other channels. Regeneration costs time and may produce a new invention. Removing sentences preserves most of an answer but risks removing a necessary step or leaving a text that no longer reads sensibly. An evaluation that reports only the errors prevented, and not the useful answers lost, overstates the value of a safeguard. This consideration shapes the metrics used in Chapter 3.

## 2.6 Prompt injection

A RAG application places instructions, retrieved documents and user input into one stream of text, and the model has no firm boundary between them. Greshake et al. (2023) showed that this blurring allows indirect prompt injection, in which instructions planted in content likely to be retrieved can manipulate an application's behaviour. For a banking assistant, an attacker who persuades the system to state a chosen figure or policy defeats the purpose of grounding. Output verification offers a second line of defence, since an injected claim should have no support in the documents, but only if the verifier cannot itself be instructed by the text it is checking.

## 2.7 Gap addressed by this project

The literature offers several detection methods, many evaluated on summarisation, biography generation or general chat, and often with large models. Less is documented about how a combination of lightweight safeguards behaves in a narrow customer service domain when the whole system, including the judge, runs locally on small models. In that setting three practical questions arise: whether NLI and a small judge together outperform either alone; what each safeguard costs in refused legitimate questions; and which kinds of unsupported content still pass. This project examines these questions through a working banking prototype. Its findings apply to one synthetic dataset and one small model, and are not claimed to generalise beyond them without further testing.
