# Known Limitations and Claim Boundaries

**Applies to:** historical V1--V3 evidence and prospective V4 work
**Status:** audit document; limitations are not silently repaired retroactively
**Last updated:** 2026-10-07

## 1. Scope of the evidence

1. The main V3 result is a six-primitive CIFAR-10 corruption experiment, not a universal law of distribution shift.
2. Fashion-MNIST, CIFAR-100, and ViT-PatchMixer are useful stress tests but do not constitute the broad multi-model, multi-environment protocol used by ODP-Bench.
3. The project has not yet evaluated natural temporal, geographic, demographic, camera, or subpopulation shifts.
4. V4 now tests length-four through length-six words on one frozen classifier each for CIFAR-10 and EMNIST. Both Phase 1 and severity-calibrated Phase 1B failed their method gates, so this evidence limits rather than extends the positive V3 claim.
5. The Phase-2 CPU pilot transfers across new seeds/lineages but uses only 15 independent confirmation lineages, five lightweight architecture families, three recipes, and weak two-epoch CIFAR-10 models. It is not the planned 75+ model CIFAR-10/CIFAR-100 final bank.
6. The fresh Phase-2B ACHM gate failed: MAE improved by 7.3% over ordered hazard, but the clustered interval included zero and controlled model rank declined. The prior frozen `g1` remained stronger. Phase 2B is lineage/word transfer, not architecture- or recipe-family holdout.
7. Phase 2C found that one development-selected five-pair design beats expected random five-pair calibration on fresh models/words, but three of twenty random subsets are better. This supports calibration efficiency over random selection, not optimal design.
8. Phase 2D gives encouraging `g1` transfer to TinyVGG/TinyDenseNet, but the formal architecture-holdout gate fails because its six-lineage clustered interval includes zero. The active-selector replication also fails.
9. Phase 2E adds four unseen families and large point improvement, but its formal family-hierarchical gate also fails: TinyAttention is negative and the interval includes zero.
10. The accuracy-only cross-phase synthesis covers 63 lineages and five frozen banks, but all remain CIFAR-10 with related low-level transformations and weak CPU models.
11. Phase 2F adds canonical CIFAR-100 and all six behavior coordinates, but its full-vector coefficients were developed on a CIFAR-100 development split. Accuracy and balanced accuracy are redundant on its balanced test partition.
12. Phase 2G confirms strict no-refit transfer of those coefficients to six unseen architecture families, but remains on CIFAR-100 with the same synthetic transformations, known recipes, small two-epoch models, and per-model pair calibration. It is not independent-dataset or natural-shift transfer.
13. Phase 2H finds a small, statistically positive order-aware MAE and reversal-contrast gain, but its all-required gate fails because controlled model rank declines. Order awareness is not supported as a headline contribution.
14. Phase 3A moves to six clean-room common-corruption categories and improves all six errors, aggregate uncertainty, controlled rank, and every family sign, but its all-required gate fails because top-1 accuracy-selection regret worsens from 0.1083pp to 0.1367pp. These operators are not official ImageNet-C, the models remain tiny, and the experiment remains within CIFAR-100.
15. Phase 3B prospectively replicates the favorable Phase-3A error/rank pattern with fresh CIFAR-10 banks, images, seeds, and target words: all six errors and family signs improve and the aggregate interval is positive. Its unchanged gate nevertheless fails 6/7 because accuracy-selection regret worsens from 0.7125pp to 0.7275pp. It reuses the same clean-room corruption source, and some images were used by historical Phase 1, so it is neither official CIFAR-C nor globally untouched evidence.
16. The V1--V3 research loop repeatedly inspected related benchmark families. These results are development evidence, not an untouched final confirmation.
17. Phase 3C's official CIFAR-10-C follow-up was assessed but not run: the archive and candidate pretrained checkpoints were absent locally, and their download hosts were inaccessible from the sandbox. This is an operationally missing experiment, not a scientific failure. Official CIFAR-C, ImageNet-C, and modern public-checkpoint performance therefore remain untested.

## 2. Metric comparability

1. Historical BPE is a project-specific, mixed-unit behavior loss. It is not directly comparable with accuracy MAE, mCE, or ODP-Bench Spearman.
2. Current `rho_m` ranks composition environments for a model. ODP-Bench primarily ranks models for an environment. These are different estimands.
3. Current statistical clusters are composition families from a small number of trained classifiers; they are not independent datasets or architecture families.
4. High raw across-model rank can be explained by source accuracy, architecture, or training recipe. V4 therefore requires source-controlled and within-family analyses.
5. Statistical significance does not establish practical deployment value. Model-selection regret and calibration cost must also be measured.
6. Phase-2 epoch-one and epoch-two snapshots are correlated; its bootstrap correctly clusters them by 15 training lineages rather than presenting 30 snapshots as independent replicates.
7. The Phase-2 `g1` pilot improves MAE and rank, but an accuracy-space pair score has slightly lower top-1 regret. No single method dominates every deployment endpoint.
8. Phase-2B expert disagreement was negatively correlated with absolute error and selective risk worsened under abstention; it is not calibrated uncertainty.

## 3. Information-access boundary

1. Historical Shift Algebra uses primitive behavior labels and pair calibration labels.
2. “Zero-shot” means no images from the held-out *composed* target are run through the classifier; it does not mean no shift labels or no calibration data are used.
3. ATC, Agreement, COT/COTT, and related ODP methods normally see unlabeled samples from the actual target. They belong to a different, information-advantaged regime.
4. Comparisons must be labeled R0--R4 according to `v4/benchmark/schema.py`.

## 4. Mathematical boundaries

1. Matrix multiplication, non-commutativity, associativity, semigroups, commutators, and Heisenberg groups are established mathematics and are not novelty claims.
2. The historical numerical `phi`/`phi_inv` pair was not exactly inverse because the stabilizer was placed differently. V4 fixes this in a new module; historical code remains frozen for reproduction.
3. The V3 matrix core is associative. Its triple readout additionally averages recursive decoding trees. Matrix-core associativity must not be used to claim that every historical end-to-end path is one exact homomorphism.
4. Matrix extraction and the all-pairs closed form are algebraically equivalent. Matrix form provides a streaming closed state and order bookkeeping, not empirical superiority over the equivalent formula.
5. The potential commutator imposes a transitive latent ordering. It cannot represent arbitrary cyclic rock-paper-scissors order effects.
6. Primitive marginals alone cannot identify arbitrary pair behavior. Pair calibration or structural assumptions are necessary.
7. Error can grow with word length because omitted third- and higher-order interactions need not vanish.
8. Natural metadata intersections are generally commutative factors, not physical ordered operators.

## 5. Model and optimization boundaries

1. The current 518-dimensional fingerprint is tied to a 128-dimensional feature representation and is not architecture independent.
2. The historical full model has about 103k composition parameters but only about 125 aggregate pair conditions in its main fit. Parameter-count and family-level sample size must both be disclosed.
3. `M_Lp_only` beats `M_B` on the mean of the three historical primitive-holdout experiments. Interaction modeling is not uniformly beneficial.
4. `M_B` is not the lowest-BPE method in every external dataset table.
5. Zero-initializing every directional generator and readout can create a zero-gradient saddle. V4 uses small non-zero output weights.
6. Historical `LAMBDA_REPR=0.2` acts as an enable flag while executable training uses a coefficient of `0.5`. V4 coefficients must be single-source and tested.
7. Historical code contains an unused or ambiguously used `W_ord` pathway in some models. V4 must not retain dead scientific parameters.
8. Learned exponents require a declared domain. V4 constrains `p >= 1`; any future relaxation must be preregistered and interpreted.
9. Phase-1 pair residual and potential interactions are normalized by pair count. Phase 1B shows that this intensive correction can systematically underestimate extensive higher-order damage, even when every single primitive is mild.

## 6. Data and mechanism boundaries

1. Synthetic image corruptions provide controlled operators but may not represent deployment shifts.
2. Some stochastic corruptions can create artificial order differences when reverse words do not share their random field. V4 requires paired deterministic fields for reversal tests.
3. Apparent order effects can arise from clipping, interpolation, or implementation details. Those are valid operator mechanisms only if declared and reproduced across libraries/settings.
4. The counterfactual `H` study supports one filter/write mechanism; it does not prove all order effects are spectral.
5. FaceScrub and other external datasets require a fresh license and redistribution review before use.
6. Robust-model checkpoints differ in preprocessing and label mappings. Provenance must be recorded per model.

## 7. Reproducibility boundaries

1. The historical experiments are reproducible from committed summaries and runners, but large checkpoints/data are intentionally not in Git.
2. No LaTeX engine is installed in the current sandbox, so `MATHEMATICAL_TUTORIAL.tex` received structural rather than PDF-compilation validation.
3. Future final manifests must include source commits, checksums, random fields, model preprocessing, and exclusions.
4. A sealed final benchmark must be evaluated once after code and analysis hashes are frozen.

## 8. Current safe claim

The strongest claim supported today is:

> On the audited V3 synthetic-corruption testbed, a signed-power saturation component and an antisymmetric order component improve prediction of held-out composed-shift behavior over the tested baselines, without using images from those held-out compositions at prediction time.

The independently frozen V4 evidence does **not** support superiority for one-model length-six extrapolation: max-envelope wins the severe Phase-1 protocol, and pair residual wins severity-calibrated Phase 1B. A separate Phase-2 CPU pilot supports a narrower across-model claim: on 15 held-out CIFAR training lineages, frozen composition forecasts improve accuracy MAE, controlled model rank, and selection regret beyond source/model/word metadata. Fresh Phase 2B found that adaptive mixing modestly improves fixed-hazard MAE on longer words but does not pass its complete gate and does not beat the prior `g1`. Fresh Phase 2C supports a distinct budgeted-calibration claim: one development-selected five-pair design improves expected MAE over uniform-random five-pair designs, while remaining materially worse than full pair calibration. Phases 2D and 2E show favorable aggregate point transfer of `g1` across six unseen families, but both formal architecture gates fail because their hierarchical intervals include zero; TinyAttention is negative; five of six family means favor `g1`, but the independence-assuming one-sided family sign test is p=0.1094. Across five frozen banks, `g1` reduces macro-bank MAE from 3.292pp to 1.644pp, with descriptive hierarchical sensitivity interval [1.072, 2.301]pp. The banks share one dataset, shift semantics, and some architectures; they are not five independent dataset replications (the independence-assuming 5/5 sign test is one-sided p=0.03125). Phase 2F provides a separate positive result on CIFAR-100: all six behavior coordinates improve on sealed lineages/words/images, the full-vector gate passes, and magnitude-based five-pair selection beats expected random calibration. Phase 2G then transfers the exact Phase-2F method to six unseen architecture families without refitting: all six coordinate and family means improve, the full-vector gate passes 6/6, and the frozen magnitude design passes 4/4. This supports broad architecture transfer within the tested CIFAR-100 regime, but not transfer across datasets, transformation systems, model scale, or information regimes. Phase 2H shows a small positive order signal in aggregate error and reversal contrasts, but its complete gate fails because controlled rank declines; order should remain a secondary ablation rather than a headline claim. Phase 3A then finds favorable transfer to six clean-room realistic-corruption categories: fitted symmetric composition improves all six point MAEs, aggregate uncertainty, controlled rank, and all six family signs, but the complete 6/7 gate fails because accuracy-selection regret worsens slightly. Phase 3B prospectively reproduces all six metric directions and all seven gate directions with fresh CIFAR-10 banks: error, rank, interval, and family signs are favorable, while the same strict regret criterion fails. Together these support a narrow cross-dataset error/rank replication claim, not official CIFAR-C/ImageNet-C, robust selection, modern-model, natural-shift, globally untouched-data, or independent-corruption-implementation generalization. The evidence still does not support broadly reliable order benefit, calibrated expert-disagreement uncertainty, globally optimal pair selection, natural-shift generalization, or superiority to official ODP-Bench methods.
