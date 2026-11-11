# Loss-function experiment (plan fixed before any run)

**Question.** Does a different training loss improve SegFormer-B2 on the weak classes (Crack, Cavity, ExposedRebars)?

**Already tried, not repeated.** Dice + BCE on U-Net, DeepLabV3+ and SegFormer-B2: all inside the seed band
(`docs/EXPERIMENT_SUMMARY.md`).

**Candidates (SegFormer-B2, everything else identical to `seg7_segformer_b2`).**

| run | loss | why |
|---|---|---|
| `seg7_loss_b2_tversky` | 0.5 Dice + 0.5 Tversky (alpha 0.3 on false positives, beta 0.7 on false negatives) | recall is low for Crack and Cavity; Tversky penalises misses more than false alarms |
| `seg7_loss_b2_lovasz` | 0.5 Dice + 0.5 Lovasz | a direct surrogate for IoU, the reported metric |
| `seg7_loss_b2_focal` | Dice + focal | focuses on hard pixels instead of the many easy background pixels |

**Budget.** 3 loss variants x seeds 42, 7 and 123 = 9 runs, 30 epochs each, one A100 job per run.
The baseline's three seeds already exist (`docs/EXPERIMENT_SUMMARY.md`).

**Objective.** Validation mIoU at the original photo size (canonical scorer), mean over the three seeds,
plus validation IoU of Crack, Cavity and ExposedRebars.

**Decision rule.** A loss counts as better only if its three-seed mean validation mIoU exceeds the baseline's
three-seed mean by more than the baseline's seed standard deviation, and no class that matters loses more than
0.02 IoU. Otherwise the recipe stays Dice only.

**Stopping rule.** No further variants and no tuning of the weights after seeing results. The test split is not used.
If one loss wins, it is trained once for SegFormer-B5 (seed 42) and compared on validation before any test evaluation.
