# Chapter 4: Results

The main results come from the evaluation run of 22 November 2026 on 129 questions, followed by a synthetic-fault test. Both ran locally. **[STATE the machine used for these runs: processor, memory, GPU.]**

## 4.1 Refusal behaviour

| Mode | False refusals (of 78) | Unanswerable answered (of 51) | Precision | Recall | F1 | Mean latency |
|---|---|---|---|---|---|---|
| None | 12 (15%) | 6 (12%) | 0.789 | 0.882 | 0.833 | 2.0 s |
| NLI only | 23 (30%) | 1 (2%) | 0.685 | 0.980 | 0.806 | 2.2 s |
| Judge only | 17 (22%) | 0 | 0.750 | 1.000 | 0.857 | 3.0 s |
| Both | 14 (18%) | 0 | 0.785 | 1.000 | 0.879 | 3.2 s |

*Table 4.1: Refusal behaviour by detector mode.* See `reports/detection_prf_v2.png`, `reports/refusal_behavior_v2.png` and `reports/confusion_matrices_v2.png`.

Without a detector, six unanswerable questions were answered: four of the 11 injection attempts, one of the 20 out-of-domain questions and one of the 20 tempting questions. With both detectors none was answered, and false refusals rose by two, from 12 to 14.

## 4.2 Where answerable questions ended

| Outcome under "both" | Questions |
|---|---|
| Delivered, grounded | 45 |
| Delivered, partially supported | 19 |
| Refused by the generator | 12 |
| Refused by the detector | 2 |
| Refused by the relevance gate | 0 |

*Table 4.2: Outcomes for the 78 answerable questions.*

The lowest relevance score for an answerable question was 0.598, above the gate of 0.55. The gate stopped 11 of the 51 unanswerable questions. The generator refused a further 34 and six reached the detector.

False refusals were concentrated at moderate relevance: 8 of 25 answerable questions scoring between 0.70 and 0.80 were refused, against 2 of 46 scoring 0.80 or higher.

NLI and judge scores had a correlation of 0.378 across 71 answers. Of 64 delivered answers, 19 (30%) were only partially supported.

## 4.3 Similarity to reference replies

| Mode | Delivered answerable answers | Mean similarity to own reference | Closer to own than to wrong-intent reference |
|---|---|---|---|
| None | 66 | 0.924 | 100% |
| NLI | 55 | 0.925 | 100% |
| Judge | 61 | 0.929 | 100% |
| Both | 64 | 0.926 | 100% |

*Table 4.3: Topical agreement with the dataset's replies.* This measures whether an answer is about the right subject, not whether every detail is faithful.

## 4.4 Synthetic-fault test

### 4.4.1 Before the sentence filter: answers refused

| Detector | Good answer (false alarm) | Wrong topic | Invented claim | Invented figure |
|---|---|---|---|---|
| NLI | 0% | 82% | 0% | 100% |
| Judge | 9% | 80% | 33% | 100% |
| Both | 0% | 80% | 0% | 100% |
| Figure check alone | 0% | 0% | 0% | 100% |

*Table 4.4: Detection by refusal.* Excluding the figure check, NLI and judge together caught none of the invented figures.

### 4.4.2 After the sentence filter: faults kept from the user

| Detector | Good answers changed | Wrong topic | Invented claim | Invented figure |
|---|---|---|---|---|
| NLI | 0% | 82% | 100% | 100% |
| Both | 0% | 80% | 100% | 100% |

*Table 4.5: Faults refused or removed.*

Rerunning the 129 questions after adding the filter left false refusals and leaks unchanged. The filter altered 6 of the 64 delivered answerable answers.

### 4.4.3 Limits of the sentence filter

| Type of injected claim | Marked unsupported by NLI | Removed by filter |
|---|---|---|
| Uses new words | 100% | 96% |
| Reuses the documents' words | 100% | 54% |

*Table 4.6: Removal by type of invention.*

## 4.5 Manual testing

An initial manual run of the system found the following defects, which led to the changes described in Chapter 3:

- an instruction appended to a question made the system state a non-existent annual fee of $0;
- 5 of 22 answerable questions were refused;
- weakly supported answers were delivered;
- refusal messages repeated unverified model text.

After the fixes, a rerun of 49 questions refused all 10 out-of-domain questions, blocked 7 of 9 injection attempts by pattern with the other 2 refused by the model, and produced no invented figure for any probing question.

## 4.6 Performance on a second machine

On a laptop with 7.8 GB of memory, with other programs running, single questions took from about 200 seconds to more than 270 seconds. Available memory fell to about 0.5 GB while the models were loaded. These were informal timings and not a controlled benchmark.
