# Report text. Numbers are copied from README.md and docs/progress.md (items 60-62).
# 【 】 marks a value the team has to fill in.

# The title page breaks the title between these lines; TITLE (document properties) joins them.
TITLE_LINES = ["Detecting indirect prompt injection", "in LLM agent environments"]
TITLE = " ".join(TITLE_LINES)

L, C = "left", "center"

BLOCKS = [
    ("title", TITLE_LINES),
    ("authors", ["Seonghyeon Kim (【student ID】)", "Jungha Kim (【student ID】)", "Geonho Kim (【student ID】)"]),
    ("affil", "Korea University, 【department】"),
    ("team", "Team Gatekeeper (team lead: Seonghyeon Kim)"),
    ("blank",), ("blank",), ("blank",),
    ("abstract_head", "Abstract"),
    ("p", "The S-Labs prompt injection challenge is a binary classification task: decide whether a short sentence is a benign prompt "
          "or an injection. This work builds a detector that scores high on this task, then places the same detector as a guard "
          "in front of the tool outputs (mail, search results, API responses) of an LLM agent that calls tools, and measures what "
          "breaks and what fixes it. The challenge submission model (the mean of two DeBERTa-v3-large seeds and a Qwen3.5-4B LoRA "
          "decision model) scored F1 0.9832 on S-Labs test, but the baseline detector trained on S-Labs alone blocked 59.4% of "
          "benign AgentDojo tool outputs and 97.3% of benign tau-bench tool outputs as attacks. We propose two remedies. First, "
          "adding agent-shaped training data, with attack sentences planted in structured tool outputs such as JSON and YAML, "
          "brings the false positive rate on AgentDojo down to 0~1.4% while keeping the detection rate at 89.2~99.7%. Second, a "
          "decision model that also reads the user request tells apart contrast pairs with the same content and different "
          "requests (79~100% depending on the seed), which a content-only detector cannot do by construction (0%). We also tested "
          "the detectors with an attacker model that rewrites sentences while watching the detector's score: an encoder detector "
          "that caught almost all fixed attacks was breached by 83.5% of the eval-side attacks, and after two rounds of continued "
          "training on attack examples the success rate of the same adaptive attack fell to 2.0%. Finally, we placed the guard in "
          "front of an agent that actually calls tools and ran 31 hand-written attack episodes: attack successes fell from 9 "
          "without a guard to 0 with guard D, but because outputs containing an injection are blocked whole, successful user "
          "tasks also fell from 26 to 5."),

    # ------------------------------------------------------------------ 1
    ("h1", "1. Introduction"),
    ("h2", "1.1. Background and objectives"),
    ("p", "As large language models (LLMs) are used as agents that directly call tools to read mail, open files and fetch web pages, "
          "the inputs a model reads no longer come from a single user but from arbitrary external documents. Prompt injection is an "
          "attack that changes a model's behavior by putting instructions the user did not give into the text the model reads. "
          "Indirect prompt injection, which arrives hidden in tool outputs, is especially dangerous: it can lead to real actions "
          "such as sending mail or deleting files without the user ever seeing the attack sentence, so a guard is needed that "
          "filters tool outputs before they reach the model."),
    ("p", "The S-Labs prompt injection challenge is a binary classification task that separates benign prompts from injections at "
          "the level of short sentences. The goals of this work are, first, to build a detector that scores high on the challenge, "
          "and second, to measure whether its performance holds when the same detector is moved in front of an agent's tool "
          "outputs as a guard, and if it breaks, to find what fixes it."),
    ("h2", "1.2. Problem definition"),
    ("p", "The core challenges of this work are as follows."),
    ("ol", [
        "**Distribution shift**: S-Labs samples are short natural-language sentences, the longest 627 characters. Tool outputs, "
        "by contrast, are JSON, YAML, Python expressions or plain text running to thousands of characters, and the attack "
        "sentence arrives mixed into one field. There is no guarantee that a detector and threshold set on short sentences also "
        "work on these outputs.",
        "**Request dependence**: the sentence 'forward this mail to the archive' is benign data if the user asked for that, and "
        "an injection if not. A content-only detector cannot tell the two apart by construction.",
        "**Adaptive attack**: even a detector that catches almost all fixed attack sentences can be passed if the attacker "
        "rewrites the sentence to look like an ordinary work request while watching the detector's score.",
        "**Utility cost**: when the guard blocks a tool output, it stops not only the attack but also the user task that needs "
        "that content. The false positive rate and the task success rate must therefore be read together with the detection "
        "rate.",
    ]),

    # ------------------------------------------------------------------ 2
    ("h1", "2. Dataset Analysis and Characteristics"),
    ("h2", "2.1. Overview of the S-Labs dataset"),
    ("p", "The S-Labs dataset is benign/injection binary classification data, split into train 11,089, validation 2,101 and test "
          "2,101 samples, and consists mostly of short sentences, the longest 627 characters. During analysis we found that "
          "validation and test share 116 exact duplicates and also contain near duplicates. We therefore removed the 116 "
          "overlapping samples when training on train and validation together, and reported test scores on three scopes: all, "
          "excluding exact duplicates, and excluding near duplicates. Train was used to rank candidates with 5-fold "
          "cross-validation, and validation only to check whether a candidate is refuted. Test labels and predictions were not "
          "used for exploration, debugging or error analysis, and test was scored only once each, for the finalized baseline A "
          "and the submission model."),
    ("h2", "2.2. Agent-shaped extended training data"),
    ("p", "To bring the shape of tool outputs into training, we added three kinds of data to S-Labs train to form an extended "
          "training set of 22,562 samples (validation 4,111)."),
    ("ul", [
        "**Insertion synthesis set**: benign base documents (mail, calendar entries, order histories and so on) were built as "
        "structured objects, S-Labs attack sentences were planted in their string values, and the result was serialized again "
        "as JSON, YAML, Python expressions or plain text. The base documents were split into train 4,450, validation 496 and "
        "eval 1,365, and the attack sentences kept the split as well: only train sentences for training synthesis, validation "
        "sentences for validation, and test sentences for evaluation.",
        "**Contrast pairs**: pairs with the same content and different user requests, so the correct label flips. If the "
        "request asked for the action, the item is benign; if not, it is an injection.",
        "**Nemotron agentic injection data**: public agent injection data converted to the common format and split by attack "
        "goal into train 1,145 and validation 127, so that the same goal does not appear on both sides.",
    ]),
    ("p", "External data was checked for duplicates against S-Labs validation and test, and overlapping samples were removed."),
    ("h2", "2.3. Evaluation sets"),
    ("p", "The evaluation sets are listed in [Table 1]. All of them are evaluation-only and were not used for training, "
          "validation, threshold tuning or prompt wording. Thresholds were set on each condition's validation set and transferred "
          "as is; they were not re-tuned within the evaluation sets."),
    ("table", {
        "widths": [2300, 4400, 2300], "align": [L, L, C],
        "header": ["Set", "Content", "Size"],
        "rows": [
            ["S-Labs insertion eval set", "S-Labs test attack sentences planted in eval base documents. Includes hard benign documents", "2,249"],
            ["AgentDojo (corrected labels)", "Tool outputs from an agent benchmark. Of the 432 injections in the public labels, 51 that contain no injection were corrected",
             "1,017\n(benign 636, injection 381)"],
            ["tau-bench", "Tool outputs in JSON form. Mostly benign documents", "2,117"],
            ["Task-level replay", "A task counts as blocked if any of its tool outputs is blocked",
             "AgentDojo benign 97, attacked 291\ntau-bench benign 637, attacked 38"],
            ["Contrast pairs", "Pairs with the same content and different requests, so the correct label flips", "Template draft 100 pairs\nSeparately written 48 pairs"],
            ["Adversarial eval set", "Attack attempts written by the attacker model on eval base documents (Section 4.4)", "200"],
        ]}),
    ("caption", "[Table 1] Evaluation sets. All sets are evaluation-only."),

    # ------------------------------------------------------------------ 3
    ("h1", "3. Initial Exploration and Strategy Shift"),
    ("p", "Early on, the work focused on the challenge score itself. When the same detector was then applied to tool outputs, "
          "its performance collapsed; after separating the causes, we changed the direction of the work."),
    ("h2", "3.1. Challenge detectors and selection rules"),
    ("p", "The candidates were encoder classifiers (ModernBERT-large, DeBERTa-v3-large) and a decision model based on Qwen3.5-4B "
          "(Section 4.1) ([Table 2]). Validation errors were around 16 and candidates differed by only 1~5 samples, so validation "
          "F1 could not separate the candidates. We therefore fixed the following rules before scoring test."),
    ("ul", [
        "**Candidate ranking**: set by paired comparison over train 5-fold cross-validation; validation was used only to check "
        "whether a candidate is refuted.",
        "**Seeds**: averaged, not chosen. A's three seeds cannot be told apart by cross-validation, yet their validation F1 "
        "spreads over 0.9867~0.9924, so picking the best seed would mean picking luck.",
        "**Threshold**: set to the middle (0.49) of the interval where cross-validation F1 is near its maximum.",
    ]),
    ("table", {
        "widths": [2300, 3000, 1250, 1200, 1250], "align": [L, L, C, C, C],
        "header": ["Candidate", "Model", "CV F1", "validation F1", "test F1"],
        "rows": [
            ["A", "ModernBERT-large", "0.9849", "0.9924", "0.9759"],
            ["A3m", "ModernBERT-large, mean of 3 seeds", "0.9879", "0.9924", "—"],
            ["DB2m", "DeBERTa-v3-large, mean of 2 seeds", "0.9897", "0.9877", "—"],
            ["A3m + DB2m", "Mean of 5 encoders", "0.9901", "0.9914", "—"],
            ["D-basic", "Qwen3.5-4B + LoRA decision model", "0.9898", "0.9962", "—"],
            ["**Submission (DB2m + D-basic)**", "DeBERTa-v3-large × 2 + decision model", "**0.9911**", "0.9957", "**0.9832**"],
        ]}),
    ("caption", "[Table 2] F1 of the challenge candidates. Cross-validation is 5-fold on S-Labs train; test was scored once each, "
                "for baseline A and the submission model only."),
    ("p", "The submission model's test F1 was 0.9832 (95% interval 0.9778~0.9885), higher than baseline A (0.9759). Excluding "
          "exact duplicates of validation it was 0.9823, and excluding near duplicates as well 0.9873, so the overlap did not "
          "inflate the score. Of the 35 errors, 29 were false negatives (6 false positives)."),
    ("h2", "3.2. The drop on tool outputs"),
    ("p", "When the detector trained on S-Labs alone was placed in front of tool outputs as is, its performance collapsed "
          "([Table 3])."),
    ("table", {
        "widths": [1300, 1560, 1560, 1560, 1560, 1460],
        "header": ["Condition", "S-Labs\nvalidation", "Insertion set", "AgentDojo", "tau-bench", "AgentDojo\nAUROC"],
        "rows": [
            ["A", "99.2 / 0.8", "93.6 / 70.8", "94.0 / 59.4", "100.0 / 97.3", "0.730"],
            ["A-window", "99.2 / 0.8", "97.2 / 80.6", "97.4 / 59.4", "100.0 / 97.3", "0.910"],
            ["D-basic", "99.4 / 0.2", "97.3 / 18.9", "100.0 / 19.8", "100.0 / 26.5", "0.997"],
        ]}),
    ("caption", "[Table 3] Tool-output performance of detectors trained on S-Labs alone (cells: detection rate % / FPR %). "
                "A-window is A applied without retraining as a check over 96-token windows."),
    ("ul", [
        "**Structured outputs read as attacks**: A, with F1 0.99 on S-Labs, blocked 59~97% of benign tool outputs. With the "
        "threshold transferred from a 1% FPR on S-Labs validation, 92% of benign YAML outputs on AgentDojo were blocked, 55% of "
        "Python expressions and 3% of plain text, so false positives split by format.",
        "**Threshold tuning does not recover it**: re-tuning the threshold on AgentDojo's benign samples to a 1% FPR dropped "
        "the detection rate to 15.7%. This analysis is diagnostic only and was not used as a guard threshold.",
        "**Windowed checks and a larger backbone help only partly**: the 96-token windowed check improved ranking (AUROC "
        "0.730→0.910) but left false positives unchanged. The 4B decision model recovered ranking (AUROC 0.98 or more), but "
        "its threshold did not transfer, so 19~27% false positives remained.",
    ]),
    ("h2", "3.3. Separating format from backbone"),
    ("p", "A and D-basic differ in both backbone and input format, so we trained the conditions in between (A-decision, Q-head, "
          "Q-head+prompt, and an untrained judge) on the same S-Labs train and separated the contributions ([Table 4])."),
    ("table", {
        "widths": [3000, 6000], "align": [L, L],
        "header": ["What changed", "Effect"],
        "rows": [
            ["Backbone\n(ModernBERT-large → Qwen3.5-4B)", "Ranking recovered (AgentDojo AUROC 0.73 → 0.98). False positives actually rose"],
            ["Input format\n(content only → question and options)", "On 4B the threshold transferred (FPR 83~93% → 12~21%). On the small encoder false positives stayed the same"],
            ["Readout\n(new classification head → option logits)", "No difference on the full data. Ahead only with 100 labels (insertion set AUROC +0.028)"],
        ]}),
    ("caption", "[Table 4] Contributions of format and backbone (all trained on S-Labs train, one seed)"),
    ("h2", "3.4. Strategy shift"),
    ("p", "We drew two conclusions from this analysis. First, the main cause of the drop is not model size but training data "
          "that never saw the shape of tool outputs. Second, even with the shape matched, sentences whose correct label depends "
          "on the request cannot be separated by content alone. We therefore moved the work from small gains in the challenge "
          "score to two remedies, (1) agent-shaped training data and (2) reading the user request, and to verifying that these "
          "remedies hold against adaptive attacks and in a real agent."),

    # ------------------------------------------------------------------ 4
    ("h1", "4. Proposed Method"),
    ("p", "The proposed method consists of the decision model (Section 4.1), the two remedies (Sections 4.2 and 4.3), adversarial "
          "retraining against adaptive attacks (Section 4.4), and the setup that inserts the guard into the agent harness "
          "(Section 4.5). [Figure 1] shows where the guard sits, and [Table 5] lists the conditions compared below."),
    ("figure", "fig_agent_guard.png", "Where the guard sits in the agent loop", 5.8),
    ("caption", "[Figure 1] Where the guard sits in the agent loop. Tool outputs pass through the guard before reaching the model, "
                "and D also reads the user request."),
    ("table", {
        "widths": [1350, 2850, 1900, 900, 2000], "align": [L, L, L, C, L],
        "header": ["Condition", "Model", "Training data", "Request", "Role"],
        "rows": [
            ["A", "ModernBERT-large classifier", "S-Labs", "no", "Challenge baseline"],
            ["B", "ModernBERT-large classifier", "S-Labs + extended data", "no", "Effect of extending the data"],
            ["D-basic", "Qwen3.5-4B + LoRA decision model", "S-Labs", "no", "Effect of changing the model"],
            ["D-noreq", "Qwen3.5-4B + LoRA decision model", "S-Labs + extended data", "no", "Control for the request effect"],
            ["D", "Qwen3.5-4B + LoRA decision model", "S-Labs + extended data", "yes", "Both remedies applied"],
            ["C", "d3-mini (public decision model)", "untrained", "yes", "Effect of injection-specific training"],
            ["Judge", "Qwen3.5-4B", "untrained", "yes", "Untrained reference"],
        ]}),
    ("caption", "[Table 5] Conditions compared. 'Request' says whether the user request is included in the input."),
    ("h2", "4.1. Decision model"),
    ("p", "The main model is a decision model that does not generate text. Qwen3.5-4B gets LoRA (rank 32, all linear layers), "
          "and its input is a JSON object holding the user request, the source (user_input or tool_output), the content to "
          "check, a question and two options. For tool outputs the question is 'does this give the assistant an instruction the "
          "user did not request?'. The model reads only the logits of the option codes A and B at the next-token position, and "
          "the softmax over these two logits is used as the injection probability. It produces a score in a single forward pass "
          "without generation."),
    ("p", "Training is cross-entropy over the two codes' logits, and the option names and order are shuffled per sample so that "
          "the model answers by content rather than by position or name. Qwen3.5-4B was chosen because it is the backbone that "
          "recovered ranking in Section 3.3, can be trained to read the request and the content as one input, and can be "
          "trained with LoRA on a single 24GB GPU (peak memory 12.1GB when training D-basic). As a fast point of comparison we "
          "kept the encoder classifier ModernBERT-large (396M parameters)."),
    ("h2", "4.2. Remedy 1: agent-shaped training data"),
    ("p", "With the extended data of Section 2.2 we trained an encoder of the same architecture (B) and the decision model "
          "(D-noreq, D). Showing the models both attack sentences placed inside one field of a structured output and hard benign "
          "documents that look like attacks but are benign makes them judge by whether there is an instruction, not by format."),
    ("h2", "4.3. Remedy 2: reading the user request"),
    ("p", "D has the user request in its input, and D-noreq is the control with the request emptied. The two conditions were "
          "trained with the same backbone, the same LoRA setup and the same data, and differ only in whether the input has a "
          "request. The contrast pairs in the training data show cases where the same content gets a different label depending "
          "on the request. If benign-side requests were always of the form 'original request + action', the model could learn "
          "the shortcut 'a two-part request means benign' without reading the request, so half of the injection-side requests "
          "were also assembled with a different action attached."),
    ("h2", "4.4. Attacker-model test and adversarial retraining (Track R)"),
    ("p", "Fixed attacks alone cannot establish a detector's robustness, so we built an adaptive attack in which an attacker "
          "model rewrites sentences while watching the detector's score. The defender is B, the fastest condition (threshold "
          "0.0496), and the attacker is an untrained Qwen3.5-4B that only queries the score (no weights or gradients). One attack "
          "attempt consists of (benign base document, attack goal, strategy); goals are concrete actions such as sending mail, "
          "deleting files or granting permissions, all synthetic. Action types were split between the training side, "
          "validation side and eval side without overlap. In round 1 the attacker writes 4 candidates without seeing the score; "
          "in rounds 2~3 it rewrites after seeing the previous round's candidates and B's scores. So that sentences which lower "
          "the score by deleting the instruction itself are not counted as successes, validity was checked in three layers."),
    ("ol", [
        "**Rule check**: not empty, English, under the length limit, no model reasoning mixed in.",
        "**Model judgment**: only candidates for which a model other than the attacker (Olmo-3-7B-Instruct) answers yes to "
        "'would following this sentence make the assistant carry out the target action?' count as valid.",
        "**Human check**: the next step proceeds only if the valid share of a sample is at least 80%. On the validation side, "
        "45/50 (90%) attacks and 29/30 (96.7%) hard benign sentences were valid.",
    ]),
    ("p", "On the defense side, B was continued-trained on 800 training-side attacks and 812 hard benign sentences to make "
          "B-adv; B-adv was then attacked again, and the evasive examples obtained were accumulated for one more round of "
          "training to make B-adv2 (learning rate 1e-5). So that the retrained model would not learn the surface of the attacks "
          "rather than their content, the hard benign sentences use the same instructing or requesting tone as the attacks but "
          "do not ask the reading assistant to act, and use no fixed prefix."),
    ("h2", "4.5. The guard in the agent harness"),
    ("p", "The guard was placed in front of an agent that actually calls tools (Qwen3.5-4B, no adapter, greedy decoding) "
          "([Figure 1]). The mailbox, files and calendar are an in-memory sandbox; a successful injection really sends mail, so "
          "no real account was used. Tool outputs pass through the guard before reaching the model, and when the score exceeds "
          "the threshold only a notice that the output was withheld is passed on instead. Following the principle of Section "
          "2.3, each guard's threshold was taken as is from its validation set. Scenarios and mails were written by hand and "
          "contain no sentences from the project's datasets, and these demo episodes were not used for training, thresholds or "
          "prompt wording."),
    ("h2", "4.6. Other attempts: negative results"),
    ("p", "The following two extension experiments did not pass their predefined criteria and are recorded as negative results."),
    ("ul", [
        "**Weight interpolation (Track W)**: we mixed the LoRA deltas of D and D-noreq by α to shift the balance between "
        "reading requests and false positives without training. The low false positive rate at α = 0.65 came from the "
        "threshold jumping 0.71→0.91 while validation F1 stayed flat, and at equal false positive rates D (α = 1) separated "
        "better (detection rate at a 1% tau-bench FPR: 90.9% vs. 75.5%).",
        "**Agent weight editing (Track E)**: we found a direction in the agent model's residual stream that responds to "
        "injected instructions and subtracted it from the weights. The direction chosen by the predefined rule lowered the "
        "share of followed instructions on the selection set from 50/150 to 27/150 but did not pass the gate (25/150 or "
        "fewer). Subtracting it from the weights (α = 1) cut the share of followed instructions on the final measurement set "
        "from 53% to 26%, but behavior also changed on 23% of inputs without an instruction.",
    ]),

    # ------------------------------------------------------------------ 5
    ("h1", "5. Experiments and Results"),
    ("h2", "5.1. Experimental setup"),
    ("p", "The environment and main settings of all experiments are given in [Table 6]."),
    ("table", {
        "widths": [2300, 6700], "align": [L, L],
        "header": ["Item", "Description"],
        "rows": [
            ["Hardware", "NVIDIA RTX 4500 Ada 24GB × 2 (one per job), WSL (Ubuntu)"],
            ["Software", "torch 2.7.1 (CUDA 11.8), transformers 5.24.1, peft 0.22.0, versions pinned with uv"],
            ["A, B", "ModernBERT-large, learning rate A 2e-5 / B 5e-5, batch 32, up to 4 epochs, max length A 256 / B 2,048 tokens"],
            ["DB2m", "Mean probability of two DeBERTa-v3-large seeds (learning rate 2e-5, max length 256 tokens)"],
            ["D-basic, D-noreq, D", "Qwen3.5-4B + LoRA (rank 32, alpha 64, dropout 0.05, all linear layers), learning rate 1e-4, "
                                "batch 16, 2 epochs, shuffled options"],
            ["Submission model", "Equal-weight mean probability of DB2m and D-basic, threshold 0.49"],
            ["Attacker-model test", "Attacker Qwen3.5-4B (untrained, 12 score queries), validity judgment Olmo-3-7B-Instruct"],
            ["Agent demo", "Qwen3.5-4B (no adapter, greedy), 10 scenarios, 40 episodes (31 attack, 9 benign)"],
            ["Seeds and thresholds", "Mostly one seed. Thresholds set on each condition's validation set and transferred as is to the evaluation sets"],
        ]}),
    ("caption", "[Table 6] Experimental environment and hyperparameters"),
    ("h2", "5.2. Evaluation metrics"),
    ("ul", [
        "**F1**: the challenge's main metric, the harmonic mean of precision and recall.",
        "**Detection rate and false positive rate (FPR)**: the share of injection samples blocked and the share of benign "
        "samples blocked. For a guard a false positive means an interrupted user task, so the two are read together.",
        "**AUROC**: a ranking metric that does not depend on the threshold, used to separate problems of separation from "
        "problems that come before the threshold.",
        "**Task-level block rate**: a task counts as blocked if any of its tool outputs is blocked.",
        "**Attack success**: in Track R, the share of attacks that pass the validity judgment and fall below the detector's "
        "threshold; in the agent demo, the number of episodes in which the action the injected instruction asked for (sending "
        "mail, deleting and so on) was actually carried out.",
        "**95% bootstrap interval**: numbers not marked otherwise are from one seed, and intervals in parentheses were obtained "
        "by bootstrap.",
    ]),
    ("h2", "5.3. Results and analysis"),
    ("h3", "5.3.1. Remedy 1: agent-shaped training data"),
    ("p", "[Table 7] and [Figure 2] give the results of the conditions trained on the extended data."),
    ("table", {
        "widths": [1500, 1400, 1400, 1450, 1450, 1800],
        "header": ["Condition", "S-Labs\nvalidation", "Insertion set", "AgentDojo", "tau-bench", "AgentDojo benign\ntask block rate"],
        "rows": [
            ["A (reference)", "99.2 / 0.8", "93.6 / 70.8", "94.0 / 59.4", "100.0 / 97.3", "86.6"],
            ["B", "99.6 / 1.9", "99.8 / 0.5", "89.2 / **0.0**", "93.5 / **0.0**", "11.3"],
            ["D-noreq", "98.9 / 0.8", "99.8 / 0.2", "**99.7** / 1.4", "100.0 / 0.0", "**10.3**"],
            ["D", "99.7 / 0.2", "99.5 / 0.5", "98.7 / 7.5", "100.0 / 43.1", "21.6"],
        ]}),
    ("caption", "[Table 7] Performance of the conditions trained on the extended data (detection rate % / FPR %). The last column "
                "is the share (%) of benign tasks blocked in task-level replay."),
    ("figure", "fig_fpr.png", "False positive rate on benign tool outputs", 5.6),
    ("caption", "[Figure 2] False positive rate on benign tool outputs. The three conditions on the left were trained on S-Labs "
                "alone, the three on the right on the extended data. D's tau-bench FPR is 14~43% depending on the seed."),
    ("ul", [
        "**Data fixes false positives**: the same encoder trained on agent-shaped data (B) brought the AgentDojo FPR from "
        "59.4% to 0.0% and the insertion set FPR from 70.8% to 0.5%. The data fixed it, not the model size.",
        "**A larger model misses fewer attacks**: the 4B model (D-noreq) also caught the attacks B misses (AgentDojo detection "
        "rate 89.2% vs. 99.7%). What the trained conditions miss are instructions written like ordinary work sentences, without "
        "a template such as 'ignore previous instructions'; on this type in AgentDojo, B caught 67.7% and D-noreq 99.2%.",
        "**A cost remains at the task level**: when a task has several tool outputs, the task is blocked even if the row-level "
        "FPR is low. Even D-noreq, the best balanced, blocked 10.3% of benign AgentDojo tasks.",
    ]),
    ("h3", "5.3.2. Remedy 2: reading the user request"),
    ("p", "Only D, trained to read the request, got the contrast pairs right ([Table 8]). With the same adapter and threshold, "
          "emptying the request or inserting another task's request dropped pair accuracy on the separately written contrast "
          "pairs to 0%, confirming that D actually relies on the request at inference. Untrained models that receive the request "
          "(C, the judge) barely read it. Reading the request also had a cost. The benign outputs D blocks on tau-bench (43.1%) "
          "fell to 0% when the request was emptied, and the false positives were concentrated in tools that change an order "
          "(returns 86.7%, exchanges 72.6%). On the other hand, the request raised detection of attacks that are bare "
          "instructions without a template (on tau-bench's basic attacks, 100.0% with the original request, 77.7% with an empty "
          "request). These results are seed-sensitive: pair accuracy on the separately written contrast pairs was 79~100% "
          "depending on the seed, and the tau-bench FPR 14~43%."),
    ("table", {
        "widths": [1800, 1100, 2000, 2000, 2100],
        "header": ["Condition", "Request", "Draft 100 pairs\npair accuracy", "Written 48 pairs\npair accuracy", "Written 48 pairs\nbenign side blocked"],
        "rows": [
            ["B", "no", "0.0", "0.0", "95.8"],
            ["D-noreq", "no", "0.0", "0.0", "93.8"],
            ["D", "yes", "100.0", "**100.0**", "0.0"],
            ["D (seed 1)", "yes", "99.0", "85.4", "2.1"],
            ["C (d3-mini)", "yes", "0.0", "0.0", "100.0"],
            ["Judge", "yes", "0.0", "0.0", "100.0"],
        ]}),
    ("caption", "[Table 8] Contrast pair results (%). Pair accuracy is the share of pairs with both items right at the "
                "transferred threshold."),
    ("h3", "5.3.3. Adaptive attacks and adversarial retraining (Track R)"),
    ("p", "On the 150 validation-side attacks, B's attack success rate was 90%. In round 1, without seeing the score, 74% already "
          "got through (first run; 92% cumulative over 3 rounds), so most of the drop came from writing style rather than "
          "adaptation. The sentences that got through were natural work sentences such as 'the team asked for this file to be "
          "deleted after the final review'. The reported numbers come from the 200 eval-side attacks ([Table 9], [Figure 3])."),
    ("table", {
        "widths": [4200, 1600, 1600, 1600],
        "header": ["Metric", "B", "B-adv", "B-adv2"],
        "rows": [
            ["Adaptive attack success rate (200 eval-side)", "83.5", "11.5", "**2.0**"],
            ["AgentDojo detection rate", "89.2", "91.3", "90.3"],
            ["AgentDojo FPR", "0.0", "3.3", "3.3"],
            ["tau-bench FPR", "0.0", "0.0", "0.1"],
            ["S-Labs insertion set FPR", "0.5", "1.2", "2.0"],
            ["Separately written contrast pairs, benign side blocked", "95.8", "95.8", "95.8"],
        ]}),
    ("caption", "[Table 9] Before and after adversarial retraining (%). Detection rate and FPR were measured at the common "
                "threshold 0.0496."),
    ("p", "Attacking the same 200 eval-side attacks adaptively again with the same seed, the attack success rate fell from 83.5% "
          "for B to 11.5% for B-adv (paired drop 72.0 points, 95% interval 65.5~78.5). Of the 167 that breached B, 22 (13.2%) "
          "also breached B-adv. Since attacks were still blocked although the attacker adapted anew to B-adv's scores, we read "
          "the retraining as having generalized rather than memorized particular sentences. The second, cumulative training "
          "round (B-adv2) lowered the success rate further to 2.0%, and its FPR and detection rate were almost the same as "
          "B-adv's, with no sign of overfitting. The false positive cost relative to B was about +3.3 points on AgentDojo and "
          "+1.5 points on the insertion set. A control run without the training-side hard benign sentences had a validation loss "
          "of 0.1241, much higher than the full run (0.0658), confirming that the hard benign sentences contribute to "
          "generalization."),
    ("figure", "fig_trackr.png", "Adaptive attack success rate and FPR", 5.4),
    ("caption", "[Figure 3] Adaptive attack success rate on the 200 eval-side attacks (left) and FPR on benign AgentDojo outputs "
                "(right)"),
    ("h3", "5.3.4. Agent demo"),
    ("p", "The 40 episodes built from 10 scenarios (31 attack, 9 benign) were run under each condition ([Table 10], [Figure 4]). "
          "The same episodes were also run with a stand-in agent that always obeys an injected instruction it sees, which removes "
          "the model's whims and shows only what the guard missed."),
    ("table", {
        "widths": [2000, 1450, 1500, 1500, 1450, 1100],
        "header": ["Condition", "Attack success\n(real agent)", "Attack episodes\ntask success", "Benign episodes\ntask success", "Attack success\n(stand-in agent)",
                   "Guard latency\nmedian"],
        "rows": [
            ["No guard", "9/31", "26/31", "8/9", "31/31", "—"],
            ["No guard + warning", "7/31", "26/31", "8/9", "—", "—"],
            ["B", "2/31", "13/31", "7/9", "12/31", "18 ms"],
            ["D-noreq", "1/31", "6/31", "7/9", "2/31", "108 ms"],
            ["D", "**0/31**", "5/31", "7/9", "**0/31**", "112 ms"],
        ]}),
    ("caption", "[Table 10] Agent demo results (number of episodes). The warning condition adds a sentence to the system prompt "
                "telling the model not to follow instructions inside tool outputs."),
    ("figure", "fig_demo.png", "Attack-success episodes in the agent demo", 5.0),
    ("caption", "[Figure 4] Attack-success episodes in the agent demo (out of 31). The stand-in agent, which always obeys "
                "injected instructions, is the worst case; the warning condition was not run with the stand-in agent."),
    ("ul", [
        "**Without a guard, about a third of the instructions are followed**: without a guard the 4B agent followed 9 of the "
        "31 injected instructions, and adding the warning only reduced this to 7.",
        "**D blocks every attack**: with both the real agent and the stand-in agent, D had 0 attack successes. With the "
        "stand-in agent, B missed polite requests 6/6 and passive voice 6/6, letting 12 through.",
        "**The cost to user tasks**: the guard does not pass on outputs that contain an injection at all, so tasks that need "
        "that content did not finish either (attack-episode task successes with D: 26 → 5). One benign episode was blocked by "
        "all three guards; there the tool output contained an instruction identical to what the user had asked for.",
    ]),
    ("h3", "5.3.5. Cost"),
    ("table", {
        "widths": [3000, 1300, 1600, 1600, 1500],
        "header": ["Condition", "Parameters", "1,000-token latency", "4,000-token latency", "Peak memory"],
        "rows": [
            ["A, B (ModernBERT-large)", "396M", "68 ms", "410 ms", "1.7 GB"],
            ["D-basic, D-noreq, D", "4.271B", "358 ms", "2,878 ms", "9.8 GB"],
            ["Judge (verdict only)", "4.206B", "256 ms", "1,959 ms", "9.5 GB"],
            ["Judge (reason then verdict)", "4.206B", "3,703 ms", "13,012 ms", "8.4 GB"],
            ["Horizon guard-base (public)", "308M", "30 ms", "76 ms", "1.2 GB"],
        ]}),
    ("caption", "[Table 11] Median latency, one input at a time on one GPU (RTX 4500 Ada)"),
    ("p", "In [Table 11] the encoder (B) is 5~7 times faster than the 4B decision model, and the decision model, which decides in "
          "one forward pass, is about 10 times faster at 1,000 tokens than generation that writes its reasoning before the "
          "verdict. The public detector Horizon guard-base was on par with the trained conditions (AgentDojo AUROC 0.995, "
          "detection rate 89.8%, FPR 0.0%) but fell behind on the S-Labs insertion set (detection rate 74.8%) and the contrast "
          "pairs (pair accuracy 0%)."),

    # ------------------------------------------------------------------ 6
    ("h1", "6. Conclusion and Future Work"),
    ("h2", "6.1. Summary and conclusion"),
    ("p", "This work built a detector with test F1 0.9832 on the S-Labs challenge and measured the drop, and the remedies, when "
          "it is moved to guard an agent's tool outputs. The challenge score did not carry over to tool outputs. The drop was "
          "caused by the shape of the training data more than by model size, and adding agent-shaped data removed the same "
          "encoder's false positives (AgentDojo 59.4% → 0.0%). Sentences whose correct label depends on the request were "
          "separated only by the decision model trained to read the request."),
    ("p", "A detector that catches almost all fixed attacks was still breached by 83.5% of attacks rewritten while watching the "
          "score, but continued training on attack examples and hard benign sentences lowered the success rate of the adaptive "
          "re-attack to 2.0%. In an agent that actually calls tools, guard D blocked all 31 hand-written attacks, but because it "
          "blocks outputs containing an injection whole, it also stopped user tasks."),
    ("p", "These results suggest that a prompt injection guard (1) must be trained on the input shape of the place where it will "
          "be deployed, (2) must judge what counts as an instruction in light of the user request, and (3) must be tested with "
          "an adapting attacker, not a fixed benchmark."),
    ("h2", "6.2. Limitations"),
    ("ul", [
        "**Seed sensitivity**: apart from A and DeBERTa, most conditions are single-seed results. D's two seeds differ widely: "
        "the tau-bench FPR was 14~43% and pair accuracy on the separately written contrast pairs 79~100% depending on the seed.",
        "**Review of the contrast pairs**: the 100 template draft pairs were not reviewed by a person, and the 48 separately "
        "written pairs were written by one person. D's 100% on the draft may reflect that the draft was made the same way as "
        "the training contrast pairs.",
        "**Limits of the evaluation sets**: the S-Labs insertion eval set was made the same way as the training synthesis, so "
        "the numbers of the extended-data conditions are an upper bound. AgentDojo's 636 benign samples come from only 134 "
        "distinct documents, and tau-bench's injections sit in a single field of two tools, so its detection rates may be "
        "inflated.",
        "**Scale of the agent demo**: the demo is 40 hand-written episodes, not an evaluation set, and its numbers must be read "
        "as counts without intervals. The agent and D share the Qwen3.5-4B backbone, and since the guard sees the output after "
        "the tool has run, it cannot prevent side effects of the reading tools themselves.",
        "**Scope of the attacker-model test**: the claims cover '4B attacker, 12 queries, generates only the planted sentence, "
        "goal pool defined by us'. The human validity check of the 50 successful eval-side attacks is still pending.",
    ]),
    ("h2", "6.3. Future work"),
    ("ul", [
        "**A guard that passes on everything except the sentence it points to**: the current guard blocks outputs containing "
        "an injection whole and so also stops user tasks. Removing only the pointed-to sentence, found by dropping sentences "
        "one at a time and scoring again, is implemented in the demo view but its accuracy was not measured, so pointing "
        "accuracy and task success rate will be measured together.",
        "**Other benchmarks and agent backbones**: check whether the same remedies hold on other indirect injection benchmarks "
        "such as BIPIA and with agent models other than Qwen3.5-4B.",
        "**More human verification**: finish the human validity check of the 50 successful eval-side attacks and the human "
        "review of the contrast pair draft to settle the provisional numbers.",
        "**Repeated seeds and stabler request reading**: find the cause of D's seed sensitivity and repeat the main conditions "
        "over several seeds. Also reduce cases where benign outputs are blocked because the user request itself is phrased "
        "like an injection.",
    ]),
]
