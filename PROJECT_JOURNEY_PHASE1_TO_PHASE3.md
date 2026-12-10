# Project Journey: Phase 1 Through Phase 3

*A plain-language guide to what we tested, why we tested it, what happened, and what the results do—and do not—show.*

**Scope:** This document follows the V4 experimental sequence from Phase 1 through the Phase-3C feasibility review. It summarizes the reports in this repository; it does not replace their full methods, code, audits, or data tables.

---

## The short version

The project asks whether we can predict how a classifier will behave when several image changes are applied one after another, without testing every long combination on that classifier. The method uses measurements from the clean images, individual changes, and selected pairs of changes to forecast longer combinations.

The evidence is **mixed**:

- Early tests on long combinations found that simple baselines could beat the proposed algebraic method. A major issue was that many images became so damaged that model accuracy was already near random guessing.
- Later tests across many small CIFAR models found useful forecasting gains. The strongest results were on a CIFAR-100 benchmark with the project’s own controlled image transformations; those tests passed their preregistered gates.
- When the work moved to six more realistic *categories* of corruption, the method again predicted average errors and model rankings better—but in both CIFAR-100 and CIFAR-10, it was slightly worse at choosing the single best model. Because that selection condition was mandatory, both full gates failed **6/7**.
- The proposed official CIFAR-10-C follow-up was **not run**. The data and model files could not be accessed from the experiment environment. That is no result, not a pass or a scientific failure.

The careful conclusion is therefore: **composition measurements can help forecast several kinds of model behavior in the tested settings, but dependable model selection under realistic corruptions has not been established.**

---

## What the project is trying to predict

Imagine applying transformations to an image in sequence: blur, then noise, then a color change. The order and combination can affect how well a classifier recognizes the image. Testing every possible long sequence on every model is expensive.

The project tests whether measurements on simpler conditions can help forecast the result on a longer sequence. A sequence such as “blur then noise” is sometimes called a *word* in the project code. A reversed sequence—“noise then blur”—is a separate condition because the order can matter.

The experiments gradually changed the question:

1. **Phase 1:** Can the method forecast long sequences for a fixed classifier?
2. **Phase 2:** Do composition measurements help compare and select among different classifiers?
3. **Phase 3:** Do the forecasting gains survive more realistic corruption categories—and do they actually help choose the best model?

The method changed between these stages. The later model-bank forecasters should not be treated as though they were the exact same formula as the original Phase-1 algebra.

---

## A few terms, in plain English

- **Calibration condition:** A simpler condition we deliberately measure first—such as a clean image, one corruption, or a pair. The forecaster uses these measurements as its starting information.
- **Target condition:** A longer corruption sequence whose behavior is held out from fitting, then measured later to see how well the forecast did.
- **Model bank:** A collection of different classifiers being compared.
- **Training lineage:** One independently trained model. Two saved snapshots from different training epochs of the same model are related; they are not counted as two independent training runs.
- **MAE:** Average size of the forecast error. Lower is better. When accuracy is reported in **percentage points (pp)**, for example, 1 pp means a difference such as 80% versus 79% accuracy.
- **Macro normalized MAE:** A combined error across several different measurements. Each measurement is first put on a comparable scale using development data; lower is better. Its value is unitless.
- **Controlled model rank:** How well the method orders models after accounting for obvious clues such as clean performance, architecture, and training recipe. Higher is better.
- **Top-1 selection regret:** How much worse the model chosen by the forecast performs than the genuinely best model for that condition. Lower is better; zero means the chosen model was best.
- **Confidence interval:** A range describing uncertainty in an estimated improvement. If the interval includes zero, the experiment has not clearly ruled out no improvement.
- **Preregistered gate:** A checklist written before the confirmation result is opened. If all items are required, one failed item means the full gate fails—even if other results are favorable.

A terminology caution: the project’s `g0` baseline uses the clean reference behavior plus model/sequence information. It is a useful baseline, but it is **not** a baseline with no measured model behavior at all.

---

## Why the experiments were staged

A good forecast on one test is not enough to show that a method is useful. The later phases were designed to ask harder questions: Does it work on new models? Does it transfer to architectures that were not used to fit it? Does it forecast more than accuracy? Does a better average forecast actually help select a model? Does the result survive another dataset and a different corruption setup?

To limit accidental test-set tuning, the prospective phases used a staged process: define the protocol, data partitions, method, comparisons, and success rules; fit only on development measurements; freeze and record the method; then open the confirmation measurements once. Unfavorable results were kept rather than adjusted away. Phase reports include code and arithmetic checks, but those checks establish that the recorded analysis is consistent—not that a failed scientific gate becomes a pass.

---

# Phase 1 — Test long sequences on fixed models

## Why we did it

The first V4 question was whether the proposed algebra could forecast long transformation sequences on an independent, fixed-word benchmark. This tested the core idea before claiming it would help with deployment or model selection.

The test used six image transformations and a fixed collection of 167 conditions on each of two datasets: CIFAR-10 and balanced EMNIST. Each dataset used one small, fixed classifier. Six individual transformations and all 30 directed pairs supplied calibration information; 130 longer sequences were the forecast targets. Target images were held out from fitting.

## What happened

The transformations were severe. As more were combined, average accuracy fell toward the level expected from random guessing. When most targets are already near that floor, it is hard for a forecast to distinguish which long sequence is a little worse than another.

| Forecast method | CIFAR-10 accuracy MAE | EMNIST accuracy MAE | Average across datasets |
|---|---:|---:|---:|
| Strongest-single-change envelope | **4.664 pp** | **0.457 pp** | **2.561 pp** |
| Proposed potential Shift Algebra | 7.081 pp | 2.267 pp | 4.674 pp |
| Pair-residual baseline | 6.652 pp | 2.262 pp | 4.457 pp |

The proposed algebra had **82.5% more average accuracy error** than the strongest-single-change envelope. The envelope simply asked, in effect, “Which individual change was most damaging?” That simple rule was a stronger predictor here.

By sequence length, CIFAR-10 mean accuracy fell from 23.69% on single changes to 10.15% at length three and 7.76% at length six; chance is 10%. EMNIST fell from 4.33% on single changes to about 2.2% at lengths three through six; chance is about 2.13%. The proposed algebra also made many accuracy forecasts that had to be clipped back into the physically possible range, a sign that its long-sequence estimates were going outside the conditions it had learned from.

**Decision: the Phase-1 method gate failed.** The failure was retained. The lesson was not “composition never matters”; it was that this fixed-severity benchmark often destroyed so much accuracy that a worst-single-change baseline was hard to beat. Any future test should include that simple baseline and preserve enough room for performance to vary.

**Detailed report:** [`v4/phase1/PHASE1_FINAL_REPORT.md`](v4/phase1/PHASE1_FINAL_REPORT.md)

---

# Phase 1B — Make individual changes milder

## Why we did it

Phase 1 could be criticized because individual corruptions were so strong that long sequences quickly reached chance-level performance. Phase 1B was a separately frozen follow-up: weaken each transformation so its single-change damage was more comparable across datasets, then test whether the long-sequence forecast improved.

This was a new protocol, not a retuning of the Phase-1 result. It reused the Phase-1 base image partition, which is disclosed in the technical report; it was not a new independent image sample.

## What happened

The severity adjustment made individual changes milder and reduced the old near-chance problem, but long combinations still damaged accuracy faster than the forecasts expected. A simple pair-residual method did better than the proposed potential algebra.

| Accuracy-forecast result | Average across CIFAR-10 and EMNIST |
|---|---:|
| Pair-residual baseline | **18.837 pp MAE** |
| Potential Shift Algebra | 20.575 pp MAE |
| Difference | Potential method was **1.737 pp worse** |

The 95% interval for the pair-residual advantage was **0.380 to 3.277 pp** in the direction favoring pair residual. A separate “keep enough accuracy range” check also failed: CIFAR-10 length-six accuracy and EMNIST lengths four through six fell below the preregistered floors.

One small secondary result was favorable to the order component: on six measurable reversed pairs, it identified the direction of the accuracy difference correctly on all six, versus one-sixth for the signed-power baseline. That is a very small diagnostic and did **not** rescue the main forecasting result.

**Decision: the Phase-1B dynamic-range and overall method gates failed.** The important lesson was that calibrating singles is not enough to know how damage will accumulate across longer sequences. The project then shifted from forecasting many long sequences for one fixed model to asking whether simple and pair measurements could help forecast behavior across a bank of models.

**Detailed report:** [`v4/phase1b/PHASE1B_FINAL_REPORT.md`](v4/phase1b/PHASE1B_FINAL_REPORT.md)

---

# Phase 2 — Compare many models instead of one

Phase 2 contains a pilot and several follow-up tests. They do not all ask exactly the same question, so their numbers should be read within each phase rather than treated as one pooled score.

## Phase-2 pilot — First encouraging model-bank result

### Why

A forecasting method might be useful even if it struggles to predict every long sequence for one classifier: perhaps its measurements help rank several models and choose a good one for a new condition. Phase 2 tested this deployment-style question on a bank of small CIFAR-10 classifiers.

### Result

The composition-aware forecast reduced accuracy MAE from **3.304 pp to 1.737 pp**, a **47.4% reduction**. The uncertainty interval for improvement was **0.981 to 2.191 pp**, excluding zero under the preregistered analysis.

| Deployment measure | Clean/model/sequence baseline | Composition-aware forecast |
|---|---:|---:|
| Accuracy MAE | 3.304 pp | **1.737 pp** |
| Raw model-rank correlation | 0.242 | **0.665** |
| Rank after controlling for source/family/recipe | -0.235 | **0.657** |
| Top-1 selection regret | 2.158 pp | **0.489 pp** |
| Chosen model within 1 pp of the best | 44.4% | **78.9%** |

The pilot’s four preregistered checks passed. It was still a small pilot: 15 independent training lineages in five lightweight families, with two snapshots per lineage. The models were intentionally cheap two-epoch CPU models, not modern public checkpoints. Also, the order-aware version did not beat the symmetric version. The encouraging result therefore supported composition-aware prediction in that pilot, not a broad non-commutative-law claim or a final large benchmark.

**Detailed report:** [`v4/phase2/PHASE2_PILOT_FINAL_REPORT.md`](v4/phase2/PHASE2_PILOT_FINAL_REPORT.md)

## Phase 2B — Try an adaptive mixture of forecast rules

### Why

Different combinations might behave in different ways: sometimes one change dominates, sometimes effects combine more evenly, and sometimes order matters. Phase 2B tested a forecast that mixed several such rules rather than relying on one fixed rule.

### Result

On a fresh set of models and words, the adaptive mixture reduced MAE from **1.719 pp to 1.593 pp** compared with its preregistered fixed-hazard comparator, a 7.3% point improvement. But the uncertainty interval was **-0.025 to 0.295 pp**, which includes no improvement, and controlled model rank was slightly lower (**0.811 versus 0.822**). It passed two of four required checks and failed the full gate.

The earlier frozen composition method remained stronger on MAE at **1.241 pp**. Pair measurements also mattered: the adaptive mixture’s MAE went from 5.357 pp with no pair groups, to 3.431 pp with five groups, 1.726 pp with ten, and 1.593 pp with all fifteen bidirectional pair groups.

The reversal diagnostic and the disagreement-based uncertainty score were not strong enough to support headline claims. In particular, using disagreement to keep only a subset of predictions made the remaining average error worse.

**Decision: the adaptive-mixture gate failed.** The point improvement was retained, but the method was not declared better overall.

**Detailed report:** [`v4/phase2b/PHASE2B_FINAL_REPORT.md`](v4/phase2b/PHASE2B_FINAL_REPORT.md)

## Phase 2C — Can fewer measured pairs be chosen intelligently?

### Why

Measuring every directed pair for every model takes time. Phase 2C asked whether a development-selected set of just five bidirectional pair groups could beat choosing five groups at random.

### Result

| Five-pair strategy | Accuracy MAE |
|---|---:|
| Development-selected pairs | **3.176 pp** |
| Average of 20 random five-pair designs | 3.636 pp |
| Median random design | 3.818 pp |
| Best random design | 2.592 pp |

The selected set used ten directed measurements (both orders of five pairs). It beat 17 of the 20 random designs. The 95% interval for expected-random MAE minus selected-design MAE was **0.119 to 0.889 pp**, and all four preregistered selector checks passed.

This showed that the tested selection rule did better than a random five-pair budget on that fresh bank. It did **not** show that it found the best possible pairs: three random designs did better, and a full-pair method was substantially more accurate. The selected design was also less accurate than full calibration at every tested word length.

**Decision: the five-pair selection gate passed for this setting only.**

**Detailed report:** [`v4/phase2c/PHASE2C_FINAL_REPORT.md`](v4/phase2c/PHASE2C_FINAL_REPORT.md)

## Phase 2D — Test on architectures not used to fit the method

### Why

A method can look good because it has already seen the kinds of models it is tested on. Phase 2D held out two small architecture families—TinyVGG and TinyDenseNet—to test transfer to model types absent from fitting.

### Result

The frozen composition forecast reduced accuracy MAE from **2.978 pp to 1.800 pp**, improved controlled rank from **0.270 to 0.621**, and reduced selection regret from **2.806 pp to 2.147 pp**. Those point estimates were favorable, but the 95% improvement interval was **-0.042 to 2.293 pp** and included zero. Only six independent model lineages were available, so the uncertainty was wide.

The main architecture-holdout gate passed three of four criteria and therefore **failed overall**. The earlier five-pair selector also did not meet its replication gate on these unseen architectures.

**Lesson:** promising average results are not enough if independent model-family evidence is too limited or inconsistent.

**Detailed report:** [`v4/phase2d/PHASE2D_FINAL_REPORT.md`](v4/phase2d/PHASE2D_FINAL_REPORT.md)

## Phase 2E — Add four more architecture families

### Why

Phase 2D had only two held-out families. Phase 2E added TinyInception, TinySqueezeNet, TinyMixer, and TinyAttention to broaden the test without changing the inherited method.

### Result

The composition method reduced accuracy MAE from **4.443 pp to 2.034 pp**, increased controlled rank from **0.159 to 0.755**, and reduced selection regret from **7.348 pp to 0 pp**. Three of the four family means favored the composition method. TinyAttention did not: its MAE increased from 1.760 pp to 2.402 pp.

Despite those strong average point results, the family/lineage uncertainty interval was **-0.072 to 5.287 pp**, including zero. Four of five gate items passed; the full architecture-breadth gate **failed**. This is evidence of useful transfer in several families, but not a uniform architecture-general result.

**Detailed report:** [`v4/phase2e/PHASE2E_FINAL_REPORT.md`](v4/phase2e/PHASE2E_FINAL_REPORT.md)

## Phase 2F — Predict six kinds of behavior on CIFAR-100

### Why

Earlier phases mostly focused on accuracy. A model’s behavior is broader than accuracy, so Phase 2F restored the project’s complete six-measure output and moved to CIFAR-100 with separate development and confirmation banks.

The six measures were:

1. **Margin:** how much the model favors its most likely answer over its next choice.
2. **Feature drift:** how much an internal representation changes from clean to corrupted images.
3. **ECE:** how closely confidence matches actual correctness (a calibration measure).
4. **Balanced accuracy:** accuracy averaged equally over classes.
5. **Overall accuracy.**
6. **Mean confidence.**

On class-balanced test partitions, balanced and overall accuracy are numerically the same. Both were retained because the protocol required all six outputs; they are not two independent signals in those partitions.

### Result

| Behavior measure | Baseline MAE | Full-composition MAE | Reduction |
|---|---:|---:|---:|
| Margin | 0.01039 | **0.00505** | 51.4% |
| Feature drift | 0.72046 | **0.20796** | 71.1% |
| ECE | 0.02798 | **0.01539** | 45.0% |
| Balanced accuracy | 0.00839 | **0.00493** | 41.2% |
| Overall accuracy | 0.00839 | **0.00493** | 41.2% |
| Mean confidence | 0.02265 | **0.00724** | 68.0% |

The combined normalized six-measure MAE fell from **0.554 to 0.254**. Controlled model rank rose from **0.302 to 0.811**. Accuracy-selection regret fell from **1.560 pp to 0.382 pp**. The hierarchical improvement interval was **0.152 to 0.538**, above zero. All five preregistered full-vector checks passed.

A separate five-pair calibration design also passed its four-item gate: normalized MAE was **0.271** versus **0.338** for expected-random five-pair calibration, with an improvement interval of **0.024 to 0.133**.

This was the strongest full-vector positive result at that point. It was a sealed test within CIFAR-100—not evidence that the exact fitted coefficients would work unchanged on another dataset.

**Detailed report:** [`v4/phase2f/PHASE2F_FINAL_REPORT.md`](v4/phase2f/PHASE2F_FINAL_REPORT.md)

## Phase 2G — Freeze the method and transfer it to six unseen model families

### Why

Phase 2F fitted its forecasting method on CIFAR-100 development data. Phase 2G asked a stricter question: could the exact frozen method work on architecture families that were not present in that earlier experiment, without refitting its coefficients or scales?

### Result

| Behavior measure | Frozen baseline MAE | Frozen composition MAE |
|---|---:|---:|
| Margin | 0.01293 | **0.00541** |
| Feature drift | 1.54717 | **0.31671** |
| ECE | 0.04188 | **0.02167** |
| Balanced accuracy | 0.01727 | **0.00599** |
| Overall accuracy | 0.01727 | **0.00599** |
| Mean confidence | 0.02625 | **0.00988** |

Across the six measures, normalized MAE fell from **0.912 to 0.326**. Controlled rank rose from **0.054 to 0.779**, and selection regret fell from **2.872 pp to 0.307 pp**. The improvement interval was **0.381 to 0.789**. All six strict-transfer checks passed, as did the four checks for the already-frozen five-pair selector.

This was a strong no-refit result across model families, but it was still on CIFAR-100, with the same transformation system and substantial per-model pair calibration. It was not transfer to official CIFAR-C or to models with no calibration measurements.

**Detailed report:** [`v4/phase2g/PHASE2G_FINAL_REPORT.md`](v4/phase2g/PHASE2G_FINAL_REPORT.md)

## Phase 2H — Does explicitly adding transformation order help?

### Why

The project’s name and original theory emphasized order. Phase 2H directly compared a method that ignores order with one that adds a directed order feature, using fresh models, images, and reversed sequences.

### Result

Adding order reduced normalized MAE from **0.3524 to 0.3494**, a small 0.84% relative gain. It improved four of six measure-specific errors and reduced reversal-contrast error from **0.1886 to 0.1629** (13.7%). Its improvement interval was slightly above zero: **0.00031 to 0.00722**.

However, controlled model rank slipped from **0.7320 to 0.7285**. Because rank was a required part of the gate, the order-awareness gate failed **5/6**. Selection regret was unchanged at 0.650 pp.

**Interpretation:** order can carry signal for some measures, but this experiment did not show a reliable overall benefit. Order awareness should not be the headline claim.

**Detailed report:** [`v4/phase2h/PHASE2H_FINAL_REPORT.md`](v4/phase2h/PHASE2H_FINAL_REPORT.md)

---

# Phase 3 — Test common-corruption categories, then attempt an official benchmark

Phase 3 asked whether the composition-forecast pattern from the earlier work survived a corruption setup intended to resemble common image corruptions. It also tracked a crucial practical question: can better forecasts reliably identify the model with the best accuracy?

## Phase 3A — CIFAR-100, clean-room common-corruption categories

### What was tested and why

Phase 3A introduced six deterministic, clean-room corruption operators in familiar categories: brightness, Gaussian noise, JPEG-style compression, diagonal motion blur, pixelation, and a shot-noise approximation. The aim was to move beyond the earlier controlled transformations while keeping the experiment feasible on CPU.

Each model was measured on clean images, all six single changes, all 30 directed pairs, and 60 longer target sequences arranged as 30 reversal pairs. Development and confirmation used separate models, image partitions, and target words. The fitted method was developed only on the development bank and confirmation was opened once.

These operators were **not** the official CIFAR-C or ImageNet-C implementations or severity levels. They were clean-room category proxies.

### Six-measure results

| Behavior measure | Baseline MAE | Symmetric-composition MAE | Relative reduction |
|---|---:|---:|---:|
| Margin | 0.007467 | **0.006688** | 10.4% |
| Feature drift | 0.679988 | **0.550282** | 19.1% |
| ECE | 0.018555 | **0.015983** | 13.9% |
| Balanced accuracy | 0.012737 | **0.009312** | 26.9% |
| Overall accuracy | 0.012737 | **0.009312** | 26.9% |
| Mean confidence | 0.012636 | **0.011019** | 12.8% |

Combined normalized MAE fell from **0.576501 to 0.471656**, an 18.2% reduction. Controlled model rank rose from **0.191236 to 0.613512**. The combined improvement interval was **0.050407 to 0.154644**. All six point errors and all six family-level average errors favored the composition method.

But accuracy-selection regret increased from **0.1083 pp to 0.1367 pp**. The difference was small, about 0.0283 pp, but the preregistered rule required regret to be no worse and specified no tolerance. That was the one failed item, so the full gate failed **6/7**. A low-error forecast does not automatically choose the best model.

The post-outcome verifier passed **35/35** checks. That supports the integrity of the saved calculations; it does not change the gate decision.

**Detailed report:** [`v4/phase3a/PHASE3A_FINAL_REPORT.md`](v4/phase3a/PHASE3A_FINAL_REPORT.md)

## Phase 3B — Prospective CIFAR-10 replication

### Why we did it

Phase 3B tested whether Phase 3A’s favorable error-and-ranking pattern would appear on CIFAR-10 as well as CIFAR-100. It used fresh development and confirmation model banks, seeds, target sequences, and disjoint within-phase image partitions. The corruption code and the seven-part gate were held fixed; the CIFAR-10 accuracy chance floor was changed to 10% as required for that dataset.

The method was fitted on development behavior only, frozen before confirmation training, and confirmation behavior was opened once. This was prospective replication of the protocol—not a chance to modify Phase 3A or to tune toward its regret failure.

### Six-measure results

| Behavior measure | Baseline MAE | Symmetric-composition MAE | Relative reduction |
|---|---:|---:|---:|
| Margin | 0.058991 | **0.041519** | 29.6% |
| Feature drift | 0.581925 | **0.428119** | 26.4% |
| ECE | 0.064706 | **0.047189** | 27.1% |
| Balanced accuracy | 0.027605 | **0.018341** | 33.6% |
| Overall accuracy | 0.027605 | **0.018341** | 33.6% |
| Mean confidence | 0.046269 | **0.032125** | 30.6% |

Combined normalized MAE fell from **0.517437 to 0.362973**, a 29.9% reduction. Controlled rank rose from **0.184997 to 0.666781**. The combined improvement interval was **0.108865 to 0.195970**. All six point errors and all six family-level average errors improved.

Again, the model-selection result went the other way: regret increased from **0.7125 pp to 0.7275 pp**. That 0.0150 pp strict worsening was the only failed criterion, so the unchanged gate again failed **6/7**. No tuning was done to rescue it.

Phase 3B agreed with Phase 3A on the direction of all **6/6** measure improvements and all **7/7** gate decisions. This is useful descriptive replication across two datasets, but it does not turn the failed selection gate into a pass.

The verifier passed **40/40** checks. Balanced and overall accuracy were identical on the balanced partitions, so the six named measures contain five distinct numerical coordinates for these experiments. Also, some CIFAR-10 images had appeared in historical Phase-1 work; Phase 3B’s images were disjoint within Phase 3B, but they were not claimed to be globally untouched across the entire project.

### Important limitation

Phases 3A and 3B used the **same clean-room corruption source**. Phase 3B tested a second dataset and fresh model/target banks, but it did not independently reproduce the corruption implementation. These results are not official CIFAR-C or ImageNet-C evaluations.

**Detailed report:** [`v4/phase3b/PHASE3B_FINAL_REPORT.md`](v4/phase3b/PHASE3B_FINAL_REPORT.md) and [`v4/phase3b/INFORMATION_AUDIT.md`](v4/phase3b/INFORMATION_AUDIT.md)

## Phase 3C — Official CIFAR-10-C follow-up was not run

### Why it was proposed

After two clean-room corruption studies, the natural next question was whether the results would hold with an official corruption benchmark and a broader bank of public pretrained models.

### What happened

The official CIFAR-10-C archive and suitable pretrained checkpoint files were not available locally. The download locations that host the archive and model weights could not be reached from this sandbox. The required runtime packages were also absent at the feasibility check.

No Phase-3C protocol was frozen, no confirmation outcomes were opened, no models were evaluated, and no scientific gate was computed. We did not substitute another clean-room corruption and call it official.

**Status: NOT RUN.** This is a practical access limitation, not evidence for or against the method.

**Feasibility report:** [`v4/phase3c/FEASIBILITY_AND_STOP_REPORT.md`](v4/phase3c/FEASIBILITY_AND_STOP_REPORT.md)

---

# What the full sequence tells us

## Results that were favorable

- In the Phase-2 pilot, adding composition measurements improved accuracy forecasts, rankings, and model selection on the tested small CIFAR-10 model bank.
- Phase 2C showed that one development-selected five-pair strategy beat the average of random five-pair strategies in its test, though it was not optimal and full calibration was better.
- Phase 2F passed a sealed six-measure test on CIFAR-100; Phase 2G then passed a stricter test on six unseen architecture families without refitting the forecasting method.
- Phase 3A and Phase 3B consistently improved the average six-measure error and controlled ranking on their clean-room common-corruption tests.

## Results that limit the claim

- The original long-sequence forecasting method did not beat simple baselines in Phases 1 and 1B.
- Several architecture and adaptive-method gates in Phase 2 failed because evidence was too uncertain or results varied across families.
- Adding order-awareness in Phase 2H gave a small error improvement, but did not pass its full gate because model ranking worsened.
- In both realistic-category tests, the symmetric method’s top-1 selection regret was strictly worse. The full 3A and 3B gates therefore failed 6/7.
- CIFAR-10-C, ImageNet-C, natural shifts, and modern public checkpoints have not been evaluated in this project sequence.

## Is this a publishable idea?

There is a worthwhile research idea here, but the strength of the idea and the strength of the current evidence are different questions.

### Why it could make a good paper

1. **It addresses a real cost problem.** Testing every long sequence of image changes on every classifier can become expensive. A method that predicts some of those outcomes from a smaller calibration budget could be useful.
2. **It asks a measurable question.** We do not rely only on an appealing algebraic story: the project compares forecasts against simpler baselines, tracks accuracy and other behaviors, and measures whether model ranking and selection actually improve.
3. **The experimental sequence is unusually transparent.** Many tests were frozen before confirmation results were opened, and failed gates were retained rather than tuned away. This makes the mixed story more credible than a collection of only favorable examples.
4. **There is a useful practical finding.** Better average prediction error does not necessarily mean better selection of the single best model. Phase 3A and 3B show that difference directly. That is a meaningful caution for anyone using forecast scores to choose a deployed model.
5. **There is a strong, bounded positive result.** Phase 2F passed its six-measure CIFAR-100 confirmation gate, and Phase 2G transferred the frozen method to six unseen lightweight architecture families without refitting. Those results can support a carefully limited claim.

### Why it is not yet a strong broad-claim paper

1. **The headline theory is not established.** The original long-sequence method failed Phases 1 and 1B. The order-awareness gate failed in Phase 2H. The evidence does not justify claiming a universal non-commutative algebra or a general law of distribution shift.
2. **The most realistic tests did not pass their full gates.** Phase 3A and 3B improved error and ranking, but both were worse on the preregistered model-selection-regret criterion. A paper cannot describe those results as successful robust model selection.
3. **The corruption benchmark is still a proxy.** Phase 3A and 3B used clean-room category approximations and shared the same corruption code. Official CIFAR-C, ImageNet-C, and natural shifts were not tested; the proposed Phase 3C did not run.
4. **The models are small and the independent evidence is limited.** Most banks use small, two-epoch CPU models. Several family-holdout intervals include zero, and snapshots from the same training run cannot substitute for more independent model families or sources.
5. **The method needs substantial calibration.** It uses measured clean, single, and directed-pair behavior. That can be useful, but it is not a no-calibration shortcut; the paper must compare the cost of these measurements with the target evaluations it might save.
6. **Novelty and baseline coverage still need a formal review.** Before claiming a new general method, the related literature and the strongest fair comparisons under the same information access should be checked carefully.

### A realistic publication position

The **research question is promising** and the carefully recorded mixed evidence could form a publishable empirical or benchmark paper if framed honestly. The strongest story is conditional forecasting value plus an important warning: error and rank gains do not guarantee selection gains. A workshop or specialized empirical venue is a more realistic near-term target than presenting the current record as a proven universal method at a top general ML conference.

For a stronger main-conference submission, the most important upgrade is a prospective evaluation on an official corruption benchmark with a broader, independently sourced model bank, while preserving the failed Phase-3A/3B results and the unchanged selection-regret test. That evaluation has not yet happened. Publication or acceptance cannot be guaranteed by any one result.

## The strongest safe conclusion

> **Using clean, single-change, and pair-change calibration can improve forecasts of several classifier behaviors and controlled model ranking in the tested settings. On the CIFAR-100 synthetic-corruption tests, it also improved model selection. But on both prospective clean-room common-corruption tests, the method failed the preregistered selection-regret requirement. Reliable selection under realistic corruption, official CIFAR-C performance, natural-shift transfer, and a universal Shift Algebra are not established.**

One final caution: Phase 2F/2G and Phase 3A/3B use different corruption setups and different scales, so their normalized MAE values should not be compared as if they were one continuous score. The right comparisons are each phase’s method against its own frozen baseline and gate.

---

## Technical reports and reproducibility

The detailed phase reports, protocol files, frozen methods, result tables, and verification scripts are retained in their phase folders:

- [Phase 1](v4/phase1/PHASE1_FINAL_REPORT.md) and [Phase 1B](v4/phase1b/PHASE1B_FINAL_REPORT.md)
- [Phase 2 pilot](v4/phase2/PHASE2_PILOT_FINAL_REPORT.md), [2B](v4/phase2b/PHASE2B_FINAL_REPORT.md), [2C](v4/phase2c/PHASE2C_FINAL_REPORT.md), [2D](v4/phase2d/PHASE2D_FINAL_REPORT.md), and [2E](v4/phase2e/PHASE2E_FINAL_REPORT.md)
- [Phase 2F](v4/phase2f/PHASE2F_FINAL_REPORT.md), [2G](v4/phase2g/PHASE2G_FINAL_REPORT.md), and [2H](v4/phase2h/PHASE2H_FINAL_REPORT.md)
- [Phase 3A](v4/phase3a/PHASE3A_FINAL_REPORT.md), [3B](v4/phase3b/PHASE3B_FINAL_REPORT.md), and [3C feasibility review](v4/phase3c/FEASIBILITY_AND_STOP_REPORT.md)
- [Current scientific conclusion](v4/CURRENT_SCIENTIFIC_CONCLUSION.md) and [V4 reproducibility guide](v4/CPU_BENCHMARK_README.md)

The compact CSV/JSON result artifacts and code are retained in Git. Large dataset caches and model checkpoints are intentionally kept outside Git; hashes and protocol records preserve the provenance that was available during each experiment.
