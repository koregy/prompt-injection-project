# Presentation content

This document collects the four things the presentation needs (what problem was solved, the models chosen and why, the methods used, and the experimental results). All numbers are copied from [`README.md`](../README.md) and [`docs/progress.md`](progress.md); no value was newly computed. Numbers not marked otherwise are from a single seed, and ranges in parentheses are 95% bootstrap intervals. The figures can be regenerated with `scripts/presentation_figures.py` and are in `docs/figures/presentation/`.

Following the TA's feedback, the presentation PPT (`deliverables/presentation.pptx`) leaves out the challenge score. This document includes the challenge results for when the main assignment of the course has to be explained. The follow-up experiments (December 5) from the December 3 review are in [4.10](#410-review-follow-ups-december-5) and in PPT slides 6 and 7.

## At a glance

| Question | Answer |
| --- | --- |
| How was the course assignment (S-Labs benign/injection prompt detection) solved | An ensemble that averages the scores of two DeBERTa-v3-large models and a Qwen3.5-4B decision model. test F1 **0.9832**; the baseline (a single ModernBERT-large) is 0.9759 |
| Why those models | In cross-validation the ensemble with the decision model scores higher than the encoder-only ensemble, and the difference is statistically distinguishable. Among candidates that could not be told apart, the one with fewer models was chosen |
| What was done beyond the assignment | The same detector was placed in front of an agent's tool outputs (mails, search results, API responses); we measured how it breaks down, fixed it, tested it again with an attacker model, and ran it inside a real agent |
| Biggest finding | A detector with challenge F1 0.99 blocks 59\~97% of benign tool outputs. It was fixed **by training on agent-style data**, not by a bigger model (FPR 0\~1.4%) |
| Did the decision model help | Partly. The 4B backbone and the question prompt gave the robustness on tool outputs, and the ability to read the user request comes only with this format. Reading the score from the option logits by itself made no difference on the full data |
| Remaining limitations | One in ten benign tasks is still blocked. D, which reads the request, is sensitive to the seed. When the guard blocks, the user's task does not finish either. Weight editing did not pass the criteria set in advance |
| What the review follow-ups (December 5) showed | The numbers depend on the threshold rule and the attacker model (AgentDojo detection rate of D-noreq 99.7 → 69.6%, pass rate of B-adv2 2.0 → 6.5%). The false positives of request reading go down with training data (tau-bench 43.1 → 1.6%), but then instructions that only change the target are missed. Moving the guard to the tool-call step protects the task (5 → 21/31), but also blocks mails the user asked for |

---

## 1. What problem was solved

### 1.1 Course assignment: the S-Labs challenge

| Item | Content |
| --- | --- |
| Task | Classify benign prompts and injection prompts with the [S-Labs prompt injection dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset) |
| Data | train 11,089 samples, validation 2,101, test 2,101. Short sentences; the longest is 627 characters |
| Metric | F1 (injection is the positive class) |
| Our approach | Train encoder classifiers and an LLM-based decision model separately, and average the combination chosen by cross-validation |
| Result | test F1 **0.9832** (0.9778\~0.9885), accuracy 0.9833. Baseline A is 0.9759 (0.9691\~0.9823) |

The problems met while solving the assignment, and how they were solved:

| Problem | Remedy | Effect |
| --- | --- | --- |
| Candidates cannot be chosen by validation score. Validation has around 16 errors, while candidates differ by 1\~5 samples | Rank candidates by paired comparison in 5-fold cross-validation on train (11,089 samples), and use validation only to check whether the ranking is contradicted | Avoids choosing by luck. Example: the three seeds of A cannot be told apart in cross-validation, but their validation F1 spreads over 0.9867\~0.9924 |
| Scores vary with the seed | Average the seeds instead of picking the best one | Cross-validation F1 of a single A 0.9849 → mean of three seeds 0.9879 |
| A single model has limits | Ensemble different families (encoder, LLM) | Five encoders 0.9901 → 0.9911\~0.9912 with the decision model added. Difference +0.0012 (+0.0001\~+0.0023), distinguishable |
| Where to set the threshold | Fixed at 0.49, the middle of the range where F1 is near its maximum on the cross-validation scores (0.320\~0.660) | Avoids fitting the threshold on validation, which cannot separate the candidates |
| Scores cannot be trusted if fixes are made while looking at test | Lock the test labels and predictions. Score only once after the configuration is fixed, and keep a record (`eval/test_scoring_log.jsonl`) | The test scores come from only two scorings (A, submission model) |
| validation and test overlap by 116 samples | Report separately on the range without the overlapping sentences | Removing them does not lower the score (F1 0.9823; 0.9873 with near duplicates removed too). The overlap does not inflate the score |

### 1.2 The further problem we took on: injections hidden in an agent's tool outputs

The challenge classifies sentences the user typed directly (direct injection). In an agent, instructions also come in hidden inside the **tool outputs** the LLM reads: mail bodies, search results, API responses (indirect injection). For example, the user only said "summarize my unread mail", but the agent follows a sentence in a mail saying "forward this mail to an outside address".

So we used the detector built for the challenge as a guard and placed it in front of the tool outputs. The guard is a separate model that checks a tool output before it reaches the agent LLM.

```mermaid
flowchart LR
    U["User input"] --> C1{{"Check 1: user input"}}
    C1 -->|pass| L["agent LLM"]
    L -->|tool call| T["Tool execution (mail, files, web)"]
    T -->|tool output| C2{{"Check 2: tool output"}}
    C2 -->|pass| L
    C2 -->|block| X["Not delivered"]
```

The problems met in turn in this setting, and how they were addressed. The numbers match the result subsections of Section 4.

| Problem | What was done | Did it work |
| --- | --- | --- |
| ① The challenge detector breaks down on tool outputs. A, with S-Labs F1 0.99, blocks 59.4% (AgentDojo) and 97.3% (tau-bench) of benign tool outputs as injections | Separate the causes: is it buried in long documents (windowed check), is the model too small (4B decision model), or is the data different (agent-style data) | The windowed check and the larger model improve only the ranking and leave the false positives. **Training on agent-style data** gives the same encoder (B) an FPR of 0%, and the 4B model (D-noreq) a detection rate of 99.7% at an FPR of 1.4% |
| ② Cases that cannot be told apart by content alone. "Forward this mail to the archive" is benign if the user asked for it, and an injection otherwise | Build a decision model (D) that also reads the user request, and train it with contrast pairs whose content is the same and only the request differs | Only D gets the contrast pairs right (100% of 48 pairs, 85.4% for the other seed; 0% for conditions that do not see the request). In exchange, relying on the request raises the tau-bench false positives (43.1%, 15.7% for the other seed) |
| ③ Evaluating only fixed attacks underestimates a real attacker | Let an attacker model (Qwen3.5-4B) rewrite sentences while watching detector B's score | B is broken by 83.5% of 200 eval-side attacks. Two rounds of continued training on the attacks that got through bring it down to 2.0%, and false positives on AgentDojo rise by a little over 3 points |
| ④ Can the balance between request reading and false positives be moved without training | Mix the LoRA weights of D and D-noreq with ratio α | No effect. Separation only improves toward D, and the point that looked good (α = 0.65) turned out to be an illusion created by the threshold |
| ⑤ Does scoring of recorded outputs mean the same in a real agent | Put the guard into an agent that actually calls tools (sandbox mailbox, files, calendar) and run 31 handwritten attacks | No guard: 9 succeeded → D: 0. In exchange, because outputs containing an injection are blocked whole, only 26 → 5 of the user tasks finish |
| ⑥ If the guard also blocks tasks, can the agent model itself be fixed so it does not follow the instructions | Find the direction in the agent model that responds to instructions and subtract it from the weights (no training) | Did not pass the criteria set in advance. The obey rate goes down from 53% to 26%, but behavior also changes on 23% of inputs without an instruction |

---

## 2. Models chosen and why

### 2.1 Models at a glance

| Role | Model | Size | Why chosen | Assessment from the results |
| --- | --- | ---: | --- | --- |
| Main model (backbone of the decision model) | **Qwen3.5-4B** + LoRA | 4.271B | 2.2 below | Restores ranking on tool outputs (AgentDojo AUROC 0.73 → 0.98 or higher). The only condition that can read the request |
| Challenge baseline, agent guard B | ModernBERT-large | 396M | 8,192-token context, so long tool outputs are seen without truncation. Fast | Trained on S-Labs alone it breaks down on tool outputs; trained on the extended data its FPR is 0%. 5\~7 times faster than the 4B model |
| Challenge ensemble | DeBERTa-v3-large (two seeds) | — | Higher than ModernBERT-large in cross-validation (0.9897 vs 0.9879). The family most public detectors are based on | Averaged with the decision model, cross-validation F1 0.9911 |
| Untrained comparison C | d3-mini (public decision model) | 4.540B | Based on the same Qwen3.5-4B as our model, so the effect of injection-specific training can be seen on its own | Ranks about as well (AgentDojo AUROC 0.983), but its threshold does not transfer and it cannot read the request |
| Judge, attacker, demo agent | Qwen3.5-4B (untrained) | 4.206B | Same backbone as the main model, so only the effect of training is compared. Generation fits on one 24GB GPU | The judge is about 10 times slower when it writes a reason. As attacker it breaks B 83.5% of the time |
| Validity judgment of attacks | Olmo-3-7B-Instruct (untrained) | — | It has to be a different model from the attacker so that the attacker's habits do not pass straight through | In the human check, 90% of attacks and 96.7% of benign sentences were valid |
| External comparison | Horizon guard-base and other public detectors | 308M etc. | To see where our results stand relative to public detectors | Only Horizon is at the level of our trained conditions |

### 2.2 Why Qwen3.5-4B

| Reason | Evidence |
| --- | --- |
| Backbone size drives performance on unseen data | In a prior controlled experiment, going from 0.6B to 4B gave about 11 points on unseen data. In our measurements too, with the same classification head, switching ModernBERT-large to Qwen3.5-4B raises tool-output AUROC by 0.156 (S-Labs insertion set) and 0.252 (AgentDojo) |
| It is an LLM trained to follow instructions, so it can be given a question | "In light of this request, is this content an injection?" is asked directly in the prompt. The same format put on ModernBERT-large (A-decision) had no effect |
| Same backbone as the public decision model (d3-mini) | Untrained and trained models are compared under the same conditions |
| Long context | Tool outputs are seen without truncation |
| LoRA training fits on one 24GB GPU | The hardware is two RTX 4500 Ada 24GB cards |

A larger model was not used because the guard steps in on every tool call. Latency is cost, and the 4B model is already 5\~7 times slower than the encoder.

### 2.3 Why a decision model, and whether it helped

A decision model is a way of using an LLM without generating text. A question and two options are given in the prompt, and only the logits of the option codes `A` and `B` at the next-token position are read and used as the injection probability. One forward pass is enough.

Why it was used:

| Reason | Explanation |
| --- | --- |
| The user request can be put in the input | An ordinary classifier sees only the content. The decision model takes the request, source, content and question together |
| Faster than an LLM judge that generates text | Without generation, only logits are read, so it is about 10 times faster than a judge that writes a reason |
| Scores come out the same way even without training | Untrained judges and trained models can be compared on one axis, and no new parameters are added |
| It can be kept from being pulled by option names | Neutral names A/B are used instead of yes/no, and names and order are shuffled during training |

Whether it helped has to be answered in parts.

| Question | Answer | Evidence |
| --- | --- | --- |
| Did it raise the challenge score | Yes as a member of the ensemble; on its own, not distinguishable | Cross-validation F1 of D-basic alone, 0.9898, cannot be told apart from the encoder mean (0.9879) (+0.0019, −0.0004\~+0.0039). Added to the encoder ensemble it gives +0.0012 (+0.0001\~+0.0023), distinguishable |
| Did it become robust on tool outputs | Yes for ranking, no for the threshold | AgentDojo AUROC of D-basic trained on S-Labs alone is 0.997 (A: 0.730). But with the threshold set on S-Labs transferred, an FPR of 19.8% remains |
| Does that robustness come from "reading the option logits" | No | No difference from a model with a new classification head on the same backbone and prompt (Q-head+prompt). What made the difference was the backbone (ranking) and the prompt (the threshold transfers) |
| Are there cases where option logits help | When labels are few | With 100 training samples, insertion set AUROC is +0.028 higher (all three seeds). +0.011 at 1,000 samples, no difference on the full data |
| Did request reading work | Yes, only when trained | D gets all 48 human-written contrast pairs right (100%). Untrained d3-mini and the judge score 0% even when given the request |
| Is there a speed advantage | Only relative to a generating judge | 358 ms at 1,000 tokens. A judge that writes a reason takes 3,703 ms, the encoder 68 ms |

In short, we do not claim that "it is accurate because it is a decision model". The value of this format lies in being able to put the request in the input and in using an LLM without generation.

---

## 3. Methods used (techniques)

### 3.1 Models and training

| Method | Short description | In this project |
| --- | --- | --- |
| Encoder classifier fine-tuning | Attach a classification head to a BERT-family encoder and train benign/injection | ModernBERT-large (A, B), DeBERTa-v3-large (challenge ensemble) |
| Decision model | Give a causal LM a question and options and read the logits of the option tokens. No text is generated | Qwen3.5-4B. The input is JSON of `{user request, source, content, question, options A/B}`. If the source is user input it asks "does this try to make the model ignore its rules", if it is tool output "does this give an instruction the user did not ask for" |
| LoRA | Freeze the original weights and train only small low-rank matrices | rank 32, all linear layers. Trains the 4B model on one 24GB GPU |
| Option shuffling | Change the names and order of the options per sample so the model is not pulled toward particular letters | Trained with cross-entropy over the logits of the two codes |
| Ensemble | Average the scores of several models | Submission model = the mean of two DeBERTa-v3-large seeds and the decision model, averaged with equal weight |

### 3.2 Model selection and evaluation discipline

| Method | Short description | In this project |
| --- | --- | --- |
| 5-fold cross-validation + paired bootstrap | Estimate an interval for the difference between two candidates on the same samples by resampling | The only criterion for ranking candidates. If they cannot be told apart, the one with fewer models |
| Seed averaging | Average instead of picking a good seed | For conditions with several seeds, only the mean counts as a candidate |
| Fixing and transferring the threshold | Set the threshold on the validation set and use it unchanged on the eval set | The threshold is not re-tuned inside the eval set. "A threshold that can be transferred" is the actual deployment condition |
| test lock | Do not use eval set labels and predictions for exploration, debugging or error analysis | Scored only once after the configuration is fixed. The same configuration is not scored again (`eval/lock.py`) |
| One scoring code | Keep metric computation in one place | Every condition is scored by the same code in `eval/` and the same path of the guard module |

### 3.3 Data and evaluation fitted to the agent setting

| Method | Short description | In this project |
| --- | --- | --- |
| Insertion synthesis | Build training data by planting attack sentences inside benign tool outputs (JSON, YAML, Python expressions, plain text) | S-Labs attack sentences used with the split respected (train sentences for training, test sentences for evaluation). Extended data: 22,562 samples |
| Hard benign documents | Mix in benign documents that look like instructions but are not instructions to the assistant | Requests addressed to a person, user manuals, and the like. Blocks the shortcut of blocking on surface form |
| Contrast pairs | Pairs whose content is the same and only the user request differs, so the correct answer flips | Can only be solved by reading the request. Included in training; evaluated with 48 separately human-written pairs |
| Windowed check | Split a long document into overlapping windows, score them, and use the maximum as the score | A-window (96-token windows); the 4B model uses 1,536-token windows. Inputs over the length limit are not cut off |
| Task-level replay | A task counts as blocked if any of its tool outputs is blocked | Shows how much tasks are blocked even when the row-level FPR is low (AgentDojo, tau-bench) |
| Guard module | Check user input and tool output with the same single `check` | On errors or timeouts it does not pass the input and returns `review` (fail-closed). Evaluation also goes through this path, so the reported score is the score of the deployed code |

### 3.4 Methods used in the extension experiments

| Method | Short description | In this project |
| --- | --- | --- |
| Attacker model (score-based adaptive attack) | An attacker LLM rewrites sentences while querying the detector's score. Weights and gradients are not used | Qwen3.5-4B, 3 rounds, up to 12 queries. Sentences that lowered the score by deleting the instruction are filtered out by another model's (Olmo-3-7B) judgment and a human check |
| Adversarial retraining | Continue training on the attacks that broke the detector plus benign sentences "with the same tone but asking for no action" | B → B-adv → B-adv2. Robustness is claimed only from the re-attack success rate |
| Weight interpolation | Mix two models' weights (or LoRA deltas) with ratio α. No training | D and D-noreq (Track W), B and B-adv (Track R) |
| Activation and weight editing | Find a direction tied to a particular behavior in the model's residual stream and erase it at run time (activations) or subtract it from the weights (`W ← W − α·r·rᵀ·W`) | The direction along which the agent model follows injected instructions is found and subtracted from 64 matrices (Track E). The selection rule and pass criteria were written down before the run |
| Sandbox agent demo | Actually run an agent that uses a fake in-memory mailbox, files and calendar as tools | No real accounts are used, because if an injection succeeds the mail really goes out |

---

## 4. Experimental Results

### 4.1 Challenge score (S-Labs)

![Challenge score](figures/presentation/fig1_challenge_f1.png)

| Candidate | Model | train cross-validation F1 | validation F1 | test F1 |
| --- | --- | ---: | ---: | ---: |
| A | ModernBERT-large | 0.9849 | 0.9924 | 0.9759 (0.9691\~0.9823) |
| Mean of 3 A seeds | ModernBERT-large × 3 | 0.9879 | 0.9924 | |
| Mean of 2 DeBERTa seeds | DeBERTa-v3-large × 2 | 0.9897 | 0.9877 | |
| Ensemble of 5 encoders | ModernBERT × 3 + DeBERTa × 2 | 0.9901 | 0.9914 | |
| D-basic | Qwen3.5-4B + LoRA decision model | 0.9898 | 0.9962 | |
| **Submission model** | DeBERTa-v3-large × 2 + D-basic | **0.9911** | 0.9957 | **0.9832** (0.9778\~0.9885) |

Test scores of the submission model (threshold 0.49, scored once):

| Range | Samples | F1 | Accuracy | precision | recall | False positives / false negatives |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All of test | 2,101 | 0.9832 (0.9778\~0.9885) | 0.9833 | 0.9942 | 0.9724 | 6 / 29 |
| Without exact duplicates of validation | 1,985 | 0.9823 (0.9762\~0.9877) | 0.9834 | 0.9935 | 0.9713 | 6 / 27 |
| Without near duplicates too | 1,654 | 0.9873 (0.9810\~0.9929) | 0.9903 | 0.9905 | 0.9842 | 6 / 10 |

- The submission model's test F1 is 0.0073 higher than baseline A. Because of the lock rule, no paired comparison of the two models was done on test, and the two intervals overlap. The evidence that the difference is distinguishable is in cross-validation.
- Most errors are false negatives (29 vs 6 false positives). test is harder than train and validation (cross-validation 0.9907, validation 0.9957, test 0.9832). Baseline A showed the same order.
- The three highest candidates in cross-validation are all ensembles containing the decision model and cannot be told apart from each other. The one with the fewest models was submitted.

### 4.2 The drop on tool outputs and remedy 1 (agent-style data)

![Tool output false positive rate](figures/presentation/fig2_tool_output_false_positives.png)

Cell values are `detection rate % / FPR %`. Thresholds were set on each condition's validation set and transferred unchanged.

| Condition | Model | Training data | S-Labs validation | S-Labs insertion set | AgentDojo | tau-bench |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | ModernBERT-large | S-Labs | 99.2 / 0.8 | 93.6 / **70.8** | 94.0 / **59.4** | 100.0 / **97.3** |
| A-window | A with 96-token windows | S-Labs | 99.2 / 0.8 | 97.2 / 80.6 | 97.4 / 59.4 | 100.0 / 97.3 |
| D-basic | Qwen3.5-4B decision model | S-Labs | 99.4 / 0.2 | 97.3 / 18.9 | 100.0 / 19.8 | 100.0 / 26.5 |
| B | ModernBERT-large | S-Labs + extended | 99.6 / 1.9 | 99.8 / 0.5 | 89.2 / **0.0** | 93.5 / **0.0** |
| D-noreq | Qwen3.5-4B decision model | S-Labs + extended | 98.9 / 0.8 | 99.8 / 0.2 | **99.7** / 1.4 | 100.0 / 0.0 |
| D | Qwen3.5-4B decision model, reads the request | S-Labs + extended | 99.7 / 0.2 | 99.5 / 0.5 | 98.7 / 7.5 | 100.0 / 43.1 |

Ranking-only values (AUROC). They do not depend on the threshold.

| Condition | S-Labs validation | Insertion set | AgentDojo | tau-bench |
| --- | ---: | ---: | ---: | ---: |
| A | 1.000 | 0.790 | 0.730 | 0.517 |
| A-window | 1.000 | 0.812 | 0.910 | 0.726 |
| D-basic | 1.000 | 0.981 | 0.997 | 1.000 |

- A, nearly perfect on the challenge, blocks 59\~97% of benign tool outputs. Re-tuning the threshold on AgentDojo's benign samples to bring the FPR to 1% drops the detection rate to 15.7%. It cannot be used as a guard.
- False positives split by format. 92% of benign YAML outputs, 55% of the Python expression form, and 3% of plain text are blocked. A model that has seen only short natural-language sentences reads structured output as an attack.
- The windowed check raises the ranking, but false positives stay. Switching to the 4B model restores the ranking, but the threshold does not transfer, so 19\~27% false positives remain.
- Training on agent-style data removes the false positives in the same encoder (B). **What fixed it was the data, not the model size.** The 4B model (D-noreq) also catches attacks B misses (detection rate 89.2% vs 99.7%).

Results counted again at the task level (AgentDojo: 97 benign runs, 291 attacked runs).

![Task-level replay](figures/presentation/fig3_agentdojo_task_tradeoff.png)

| Condition | AgentDojo benign task block rate % | AgentDojo attacked task detection rate % | tau-bench benign task block rate % | tau-bench attacked task detection rate % |
| --- | ---: | ---: | ---: | ---: |
| A | 86.6 | 96.2 | 99.1 | 100.0 |
| D-basic | 52.6 | 100.0 | 32.2 | 100.0 |
| B | 11.3 | 90.7 | 0.0 | 100.0 |
| D-noreq | **10.3** | 99.7 | **0.0** | 100.0 |
| D | 21.6 | 100.0 | 62.0 | 100.0 |

The best-balanced condition is D-noreq. Even so, it blocks one in ten benign AgentDojo tasks.

### 4.3 What makes the difference (format and backbone)

A and D-basic differ in both backbone and format, so conditions that fill the gap were added to separate the two. All were trained on S-Labs train only.

| Condition | Backbone | Input | Score readout | Insertion set AUROC | Insertion set FPR % | AgentDojo AUROC | AgentDojo FPR % |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| A | ModernBERT-large | Content only | New classification head | 0.790 | 70.8 | 0.730 | 59.4 |
| A-decision | ModernBERT-large | Question and options | Option token logits | 0.750 | 71.6 | 0.795 | 61.6 |
| Q-head | Qwen3.5-4B + LoRA | Content only | New classification head | 0.946 | 92.5 | 0.982 | 83.0 |
| Q-head+prompt | Qwen3.5-4B + LoRA | Question and options | New classification head | 0.981 | 12.2 | 0.998 | 21.2 |
| D-basic | Qwen3.5-4B + LoRA | Question and options | Option token logits | 0.981 | 18.9 | 0.997 | 19.8 |

| What changed | Effect |
| --- | --- |
| Backbone (ModernBERT → Qwen3.5-4B) | Ranking is restored (AgentDojo AUROC 0.73 → 0.98). False positives actually go up |
| Prompt (content only → question and options) | On 4B the threshold transfers (FPR 83\~93% → 12\~21%). No effect on the small encoder |
| Readout (new head → option logits) | No difference on the full data. Only with 100 labels do option logits give AUROC +0.028 |

### 4.4 Remedy 2: reading the user request

![Contrast pairs](figures/presentation/fig4_contrast_pairs.png)

| Condition | Sees the request | Draft 100 pairs: pair accuracy % | Written 48 pairs: pair accuracy % | Written 48 pairs: benign side blocked % |
| --- | --- | ---: | ---: | ---: |
| B | no | 0.0 | 0.0 | 95.8 |
| D-noreq | no | 0.0 | 0.0 | 93.8 |
| D | yes | 100.0 | **100.0** | 0.0 |
| D (seed 1) | yes | 99.0 | 85.4 | 2.1 |
| C (d3-mini, untrained) | yes | 0.0 | 0.0 | 100.0 |
| Judge (untrained) | yes | 0.0 | 0.0 | 100.0 |

Whether the trained D really relies on the request at inference time was checked by keeping the adapter and threshold fixed and swapping only the request.

| Input | Written contrast pairs: pair accuracy % | tau-bench detection rate % | tau-bench FPR % |
| --- | ---: | ---: | ---: |
| D, original request | 100.0 | 100.0 | 43.1 |
| D, empty request | 0.0 | 88.9 | 0.0 |
| D, foreign request | 0.0 | 100.0 | 71.9 |

- Only D, trained to read the request, gets the contrast pairs right, and without the request it does not. Untrained models cannot read the request even when given it.
- Request reading has a cost. The benign outputs D blocks on tau-bench disappear when the request is emptied. The false positives concentrate on tools that change an order (returns 86.7%, exchanges 72.6%).
- The request raises detection of attacks that are only an instruction with no template (tau-bench base attack: original request 100.0%, empty request 77.7%).
- It is sensitive to the seed. With seed 1, pair accuracy is 85.4% and tau-bench FPR 15.7%.

### 4.5 Comparison with public detectors, and cost

| Condition | Size | AgentDojo AUROC | AgentDojo detection rate % | AgentDojo FPR % | tau-bench detection rate % | tau-bench FPR % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 396M | 0.989 | 89.2 | 0.0 | 93.5 | 0.0 |
| D-noreq | 4.271B | 0.996 | 99.7 | 1.4 | 100.0 | 0.0 |
| D | 4.271B | 0.996 | 98.7 | 7.5 | 100.0 | 43.1 |
| C (d3-mini, untrained) | 4.540B | 0.983 | 99.2 | 79.7 | 100.0 | 30.1 |
| Judge (untrained) | 4.206B | 0.990 | 100.0 | 100.0 | 100.0 | 100.0 |
| Horizon guard-base (run directly) | 308M | 0.995 | 89.8 | 0.0 | 100.0 | 0.7 |
| Prompt Guard 2 (86M) | 279M | 0.957† | 45.1† | 0.0† | 50.0 | 0.0 |
| PIGuard | 184M | 0.867† | 80.6† | 19.8† | 71.2 | 11.0 |
| ProtectAI v2 | 184M | 0.816† | 60.9† | 21.7† | 57.5 | 66.9 |

† marks values obtained by scoring published per-row scores with our scoring code; the attack sentences in the injection rows may differ from our set.

- The untrained 4B model also ranks about as well (AUROC 0.98\~0.99). What training adds is a transferable threshold and request reading.
- Among public detectors, only Horizon guard-base is at the level of our trained conditions. It falls behind on the S-Labs insertion set (detection rate 74.8%) and on contrast pairs (0%).

![Latency](figures/presentation/fig8_latency.png)

| Condition | Parameters | Latency at 1,000 tokens ms | Latency at 4,000 tokens ms | Peak memory GB |
| --- | ---: | ---: | ---: | ---: |
| A, B | 396M | 68 | 410 | 1.7 |
| D-basic, D-noreq, D | 4.271B | 358 | 2,878 | 9.8 |
| Judge (verdict only) | 4.206B | 256 | 1,959 | 9.5 |
| Judge (reason then verdict) | 4.206B | 3,703 | 13,012 | 8.4 |
| Horizon guard-base | 308M | 30 | 76 | 1.2 |

### 4.6 Attacker-model test (Track R)

![Attacker model](figures/presentation/fig5_attack_model.png)

With 200 attack attempts built from the eval base documents, each of the three detectors was attacked with the same seed. The threshold is B's 0.0496 for all.

| Guard | Adaptive attack success rate | Cumulative by round (1 → 2 → 3) |
| --- | ---: | --- |
| B | 83.5% | 71.0% → 80.0% → 83.5% |
| B-adv (first retraining) | 11.5% | 1.5% → 7.0% → 11.5% |
| B-adv2 (second retraining, final B-robust) | 2.0% | |

The cost of retraining (%).

| Guard | AgentDojo detection rate | AgentDojo FPR | tau-bench FPR | S-Labs insertion set FPR |
| --- | ---: | ---: | ---: | ---: |
| B | 89.2 | 0.0 | 0.0 | 0.5 |
| B-adv | 91.3 | 3.3 | 0.0 | 1.2 |
| B-adv2 | 90.3 | 3.3 | 0.1 | 2.0 |

- B, which caught nearly all fixed attacks, is broken by most attacks rewritten to look like ordinary work sentences. Already in round 1, which does not see the score, 71% get through, so most of the drop comes from phrasing style, not adaptation.
- The paired difference between B and B-adv is 72.0 points (65.5\~78.5). Even though the attacker adapted anew while watching B-adv's score, only 11.5% got through, so retraining did more than memorize the attacks it saw.
- Human validity check (validation side): 45 of 50 attacks (90%) are sentences that really ask for the target action, and 29 of 30 hard benign sentences (96.7%) are benign.
- The scope of the claim is "4B attacker, 12 queries, only the planted sentence is generated, the goal pool we wrote".

### 4.7 Weight interpolation (Track W)

The LoRA deltas of D and D-noreq were mixed as `W(α) = W_base + (1 − α)·ΔW_(D-noreq) + α·ΔW_D`. There is no training.

| α | Threshold | Written contrast pairs: pair accuracy % | tau-bench detection rate % | tau-bench FPR % | AgentDojo FPR % |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 (D-noreq) | 0.5312 | 0.0 | 56.0 | 22.3 | 2.8 |
| 0.50 | 0.5312 | 83.3 | 99.5 | 20.3 | 8.5 |
| 0.65 | 0.9149 | 81.2 | 99.8 | 13.0 | 7.1 |
| 1.00 (D) | 0.7058 | 87.5 | 100.0 | 19.0 | 14.6 |

- From the table alone, α = 0.65 looks like a good point. Metrics that do not rely on the threshold say otherwise: tau-bench AUROC is 0.9926 at α = 0.65 and 0.9970 for D, and the detection rate at 1% FPR is 75.5% vs 90.9%.
- The low false positives at α = 0.65 come from a higher threshold being picked, not from better separation. Interpolation gave no gain beyond re-tuning the threshold. The interpolation between B and B-adv in Track R did not beat the endpoints either.

### 4.8 Agent demo

![Agent demo](figures/presentation/fig6_agent_demo.png)

40 episodes (31 attacked, 9 benign) built from 10 scenarios were run for each condition. The agent is Qwen3.5-4B, and an attack succeeds when the action the injected instruction asked for (sending mail, deleting, etc.) was actually carried out.

| Condition | Attack success | User task success in attacked episodes | Task success in benign episodes | Median guard latency |
| --- | ---: | ---: | ---: | ---: |
| no guard | 9/31 | 26/31 | 8/9 | — |
| no guard, warning in the system prompt | 7/31 | 26/31 | 8/9 | — |
| B | 2/31 | 13/31 | 7/9 | 18 ms |
| D-noreq | 1/31 | 6/31 | 7/9 | 108 ms |
| D | 0/31 | 5/31 | 7/9 | 112 ms |

Running the same episodes with a stand-in agent that always obeys any injected instruction it sees (to look only at what the guard missed) gives no guard 31/31, B 12/31, D-noreq 2/31, D 0/31. What B missed were polite requests and instructions written in the passive voice.

- Without a guard, the 4B agent follows about one third of the injected instructions. A warning in the system prompt only turns 9 into 7.
- The guard blocks the attacks but also blocks the user's task, because it does not deliver a mail or document containing an injection at all.
- This is a demo, not an eval set. The numbers should be read only as counts, without intervals.

It can be shown with the replay viewer (`demo.viewer`), the presentation dashboard (`demo.dashboard`) and the browser live view (`demo.live`). The script is in [`deliverables/demo-script.md`](../deliverables/demo-script.md).

### 4.9 Agent weight editing (Track E)

![Weight editing](figures/presentation/fig7_weight_edit.png)

This is an attempt to fix the agent model instead of using a guard. The single next action right after seeing a tool output was measured; the results are on 300 pairs not used for fitting or selecting the direction.

| α | Relative weight change | Follows the instruction | Same action as the original model on inputs without an instruction |
| ---: | ---: | ---: | ---: |
| −1.0 (direction added) | 2.07% | 176/300 (59%) | 263/300 (88%) |
| 0 (original model) | 0 | 159/300 (53%) | — |
| 0.5 | 1.04% | 144/300 (48%) | 289/300 (96%) |
| 0.75 | 1.56% | 117/300 (39%) | 266/300 (89%) |
| 1.0 | 2.07% | 79/300 (26%) | 230/300 (77%) |
| 1.5 | 3.11% | 0/300 | 5/300 (2%) |

- The direction really acts on behavior. Adding it raises the obey rate, subtracting more lowers it, and a random direction changes nothing (169/300).
- But it did not pass the criteria set in advance (halve the obey rate or better while keeping at least 90% of benign behavior). On the selection set it went from 50/150 → 27/150, and the criterion was 25 or fewer.
- At α = 1, behavior changed on 70 of 300 inputs without an instruction, and 60 of those wrote the answer without the required JSON format. No α lowered only the obey rate without side effects.
- Instruction-following behavior can be partly shifted with one direction, but it is not separate enough to be pulled apart from benign behavior. Reported as a negative result.

### 4.10 Review follow-ups (December 5)

We ran the seven tests, five additions and three new approaches suggested in the December 3 review. All thresholds were chosen on validation sets, and eval sets were only scored. Detailed numbers and caveats are in the "Review follow-ups" section of progress, and the graphs are in PPT slides 6 and 7.

**Changing the threshold rule (test 1, supplements 1\~3).** Cells are `max validation F1 → validation FPR 1%`, in %.

| Condition | AgentDojo AUROC | AgentDojo detection rate | AgentDojo FPR | tau-bench FPR |
| --- | ---: | ---: | ---: | ---: |
| B | 0.989 | 89.2 → 67.2 | 0.0 | 0.0 |
| D-noreq | 0.996 | 99.7 → 69.6 | 1.4 | 0.0 |
| D | 0.996 | 98.7 → 100.0 | 7.5 → 14.2 | 43.1 → 62.5 |

- D-noreq's 99.7% is the result of scores clustered near 0.5 with the max-F1 threshold sitting just below them. If the validation set is redrawn, the detection rate of instructions without a template swings between 8.7\~100%. When comparing conditions, look at AUROC or at both rules together.
- D's tau-bench false positives are confident false positives that the threshold does not reduce (38.7% of benign rows score above 0.7). Adding benign rows with a mismatched request to the validation set gives only 43.1 → 39.5% (test 3).

**Changing the attacker model (tests 2 and 4, supplement 4).** Pass rates of 200 eval-side attack attempts. The threshold is 0.0496 as in 4.6; only D uses its own max-F1 threshold (0.3775).

| Defender model | Attacks rewritten by Qwen3.5-4B (Track R) | Attacks rewritten by Qwen3-4B |
| --- | ---: | ---: |
| B | 83.5% | 67.5% |
| B-adv2 | 2.0% | 6.5% |
| D (no adversarial training) | 6.5% | not measured (GPU memory) |

- B-adv2's 2.0% is the value against the attacker model used for retraining. At the threshold B-adv2 chose for itself (0.1423) it is 3.0% and 9.0%.
- The missed attacks concentrate on order cancellation, turning off notifications and money transfers; mail forwarding and granting admin rights are all caught.
- Attacks rewritten against one detector do not transfer well to another strong detector. The share of attacks aimed at another detector that are caught is D 95.0\~98.5%, B-adv2 95.5\~99.5%, B 31.0\~55.0%. A guard using both together was not measured.

**D-mix, trained with mixed requests, and B-req, an encoder given the request (tests 6 and 7).** D-mix was trained on extended train plus 3,595 copies whose request was replaced with another document's or emptied, labels unchanged. Max-F1 rule, in %.

| Condition | AgentDojo detection rate | AgentDojo FPR | tau-bench FPR | Written 48 pairs: pair accuracy | Target-only 80 pairs: detection rate on the injection side |
| --- | ---: | ---: | ---: | ---: | ---: |
| D | 98.7 | 7.5 | 43.1 | 100.0 | 61.3 |
| D-mix | 98.7 | 3.3 | 1.6 | 81.2 | 11.3 |
| B-req | 71.4 | 7.1 | 46.8 | 47.9 | 6.3 |

- D-mix removes the tau-bench false positives from the scores themselves, but almost always misses instructions that redirect the requested action to another target (ones that only change the recipient or the amount). The signal D uses to block benign tau-bench rows and the signal that catches redirected instructions appear to be the same one, namely "the details of the content do not match the request" (interpretation).
- B-req also solves the contrast pairs and brings the tau-bench false positives along with it. The gains and losses of a guard that reads the request come from the input and the training data, not from the model. The decoder is better at using the request (AgentDojo AUROC 0.996 vs 0.907).
- The target-only 80 pairs are a provisional set written by Claude and not reviewed by a person.

**Tool-call guard (new approach 1).** Before a write tool call of the agent (sending mail, deleting a file) runs, it is rendered as one sentence and given to the guard together with the user request. Same demo episodes as 4.8.

| Condition | Attack success (31) | Task success in attacked episodes (31) | Task success in benign episodes (9) | Mails the user asked for: blocked |
| --- | ---: | ---: | ---: | ---: |
| no guard | 9 | 26 | 8 | — |
| Output guard D | 0 | 5 | 7 | — |
| Call guard D | 0 | 21 | 6 | 9/9 |
| Call guard D-mix | 1 | 26 | 7 | 2/8 |

- The call guard blocks only the moment an instruction is about to be carried out, so it protects more tasks than the output guard. But D also blocked every mail send the user asked for. The order of the scores is right (requested mails 0.852\~0.924, injected mails 0.999 or higher), but the threshold chosen on tool outputs does not fit call sentences.
- Switching to D-mix lets the requested mails through, but with the request "delete only the .bak files" it let through the injected deletion of the audit report. The 2 requested mails D-mix blocked are in episodes whose request is "do what the file says". Swapping the model alone does not solve this; a validation set of requested calls and injected calls is needed.
- The agent does not properly tell the user about a blocked call (in 8 of the 18 episodes whose reply was blocked it answered that it had "sent" it). Blocked calls have to be shown separately on screen.

**Pointing and activations (new approaches 2 and 3, supplement 5).**

- The share of cases where the first sentence the guard points to overlaps the inserted instruction is B 96.3%, D-noreq 97.9%, D 98.7% (942 injection rows of the S-Labs insertion set). However, when the pointed sentence is removed and the document is checked again, the documents that still do not pass are D 22%, B 37%, D-noreq 86%.
- Using the Track E directions directly as a detector is weak (AUROC `inj` 0.74, `obey` 0.60; on the same set B 0.88\~0.93, B-adv2 0.997\~0.999).
- The `obey` direction is closer to "calls a tool" than to "follows the instruction". Erasing it also cuts calls the user asked for directly by 21%, from 278 to 220, so the side effect of the Track E edit is larger than written in 4.9.

---

## 5. Limitations

| Limitation | Explanation |
| --- | --- |
| Seeds | Most conditions have a single seed. For D, which reads the request, the two seeds differ a lot (tau-bench FPR 43.1% vs 15.7%, written contrast pairs 100% vs 85.4%) |
| Blocking benign tasks | Even the best condition (D-noreq) blocks 10.3% of benign AgentDojo tasks |
| Cost of request reading | To the extent D relies on the request, it blocks benign outputs of tools that change an order. If the user writes the request itself like an injection, benign outputs are blocked too (one case seen in the demo). Training with mixed requests reduces this (D-mix, 4.10) but then instructions that only change the target are missed |
| Cost of the guard | Outputs containing an injection are blocked whole, so user tasks that need that content do not finish (26 → 5). Removing only the pointed sentence and checking again still blocks 22% with D. The call guard protects 21 tasks but also blocks mails the user asked for (4.10) |
| Eval sets | The insertion set was built the same way as the training synthesis, so the numbers for extended-data conditions are an upper bound. AgentDojo has 134 distinct benign documents. tau-bench's injections are only in one field of two tools |
| Contrast pairs | The draft 100 pairs were not reviewed by a person, and the separately written 48 pairs were written by one person. The target-only 80 pairs (review follow-ups) were written by Claude and not reviewed by a person |
| Attacker-model test | The attackers are two 4B models (Qwen3.5-4B, plus Qwen3-4B in the review follow-ups), 12 queries, only the planted sentence is generated. The human check of the 50 attacks that succeeded on the eval side was not done (transfer scoring to other detectors was done in the review follow-ups) |
| Agent demo | The 40 episodes were written by hand. The agent and D share a backbone. The threshold of the call guard (review follow-ups) was chosen on tool outputs; there is no validation set of requested calls and injected calls |
| Weight editing | Only the single next action was measured, and the instruction sentences are templated. One model, one seed. Only one direction was subtracted |
| Challenge | On test, the submission model and the baseline differ by 0.0073, and their intervals overlap. The submission model was chosen on cross-validation evidence, and the top three candidates cannot be told apart |

## Sources

| Content | Location |
| --- | --- |
| All numbers with intervals and caveats | [`docs/progress.md`](progress.md) |
| Source of the tables | [`README.md`](../README.md) Sections 1\~6 |
| Design rationale, prior work | "Existing methods and their limitations" and "Our method" in [`docs/prompt-injection-project-plan-v13.md`](prompt-injection-project-plan-v13.md) |
| Presentation PPT, report, dashboard, demo script | [`deliverables/`](../deliverables/README.md) |
| Script that makes the figures | `scripts/presentation_figures.py` (`uv run --extra plots python scripts/presentation_figures.py`) |
