# CIFAR-10 sources: shared text targets and extra width

Authorized 2026-11-09: train **two source pairs with CLIP text targets** and
**two pairs with doubled backbone width**, both on CIFAR-10. Eight new
specialists total. This is two separate changes, not a wide-plus-CLIP
condition. Existing sources and scientific results remain unchanged.

## Fixed settings

Both cohorts retain the same class split (A labels 0–4, B 5–9), validation
split, deterministic calibration/validation preprocessing, C4 image
augmentation, 33x33 RGB input, six preactivation residual blocks, native
steerable convolutions, four identity/two projection shortcuts, group/spatial
pooling, 200 epochs and SGD recipe from [the existing setup](cifar10-residual.md).
Source training uses random crops/flips and uniform C4 augmentation.
Each task has 22,500 training and 2,500 validation images. The held-out
10,000-image test set is reserved.

Pair IDs are 0 and 1 in each cohort: A initialization/training seeds 0/1,
B 10000/10001. Different tasks have independent initializations. Seed IDs
match the existing narrow CE cohort; changing a model's dimensions does
not imply identical parameter tensors or all initialization RNG draws.
Batch 128, LR .1, momentum .9, weight decay .0005; multiply LR by .2 after
60/120/180 completed epochs. Select each checkpoint by minimum own-task
validation CE over all four C4 actions. No test-based selection or early stop.

| Cohort | Regular fields | Scalar channels | Readout | Native trainable parameters |
|---|---|---|---|---:|
| Existing reference | 6/12/24 | 24/48/96 | Learned five-class logits | 87,539 |
| CLIP text targets | 6/12/24 | 24/48/96 | Invariant 512D embedding, fixed text classifier | 100,214 |
| Width x2 | 12/24/48 | 48/96/192 | Learned five-class logits | 348,449 |

Counts exclude the fixed mask and expanded filter caches. The target
experiment also increases readout parameters; it does not isolate semantic
geometry from head parameter count. A future same-dimensional random-target
control could address that, but is outside these eight sources.

## CLIP target construction

Use the OpenAI CLIP revision pinned by the official ZipIt dependency:
`d50d76daa670286dd6cacf3bcd80b5e4823fc8e1`, model ViT-B/32, MIT license.
Encode `a photo of a {class_name}` for the ten CIFAR class names in their
canonical order. L2-normalize FP32 text vectors to build one fixed 10x512
bank. The official weight SHA256 is verified; the small target bank is
separately hashed and checked against the frozen config on every model
construction. [Provenance](../third_party/clip_text_targets.json).

Only the text encoder generates targets. The source image networks use
random initialization and the existing CIFAR input pipeline; CLIP's image
encoder and image preprocessing are not used. Training workers load only
the frozen target bank, requiring neither a CLIP download nor text inference.
The text bank is shared across seeds/tasks. Targets bring pretrained semantic
information and must be identified as an external prior.

For invariant image embedding f(x) and unit target t_c, training scores are
`100 * normalize(f(x)) @ t_c`. Cross-entropy uses only that specialist's
five target columns and local labels 0–4. Source B uses global columns 5–9,
not columns 0–4. Targets are buffers with no gradients. Group/spatial pooling,
the linear 512D head, normalization and fixed classifier preserve output
invariance; internal regular actions remain unchanged. The source checkpoints
include the full prototype bank and ordered training-class indices.

The optimizer/schedule stays equal to our CE control, intentionally differing
from the official ZipIt CLIP training helper. This is an objective/readout
ablation using their targets, not an exact reproduction of their full recipe.

After source training, reload the selected checkpoint and evaluate all
5,000 validation images/four rotations. Save actual task A/B accuracy, mean,
joint accuracy across all ten raw shared-prototype scores, and per-task/global
probability invariance. Every source supports all ten prototypes: opposite
task accuracy is measured, not marked as absent-head zero. Save predictions
and the joint-score definition in `all_tasks_validation*.{json,pt}`.
Ordinary CE sources retain only their own five-class head, as before.

During source preparation the five-logit merge evaluator rejected text-target
sources. The subsequently authorized [prototype-aware merging adapter](cifar10-variant-merging.md)
now preserves 512D embedding semantics and scores the fixed prototype bank.
The wide CE sources fit the existing six-block merging layout.

## Configs and outputs

- CLIP config: `configs/cifar10/stage3_residual_c4_clip_text.json`.
- Wide config: `configs/cifar10/stage3_residual_c4_wide2.json`.
- Frozen targets: `results/stage3/cifar10_clip_text_targets/class_prototypes.pt`.
- Target metadata/checksums: the same directory's `metadata.json`.
- CLIP sources: `results/stage3/residual_cifar10_c4_clip_text/sources/`.
- Wide sources: `results/stage3/residual_cifar10_c4_wide2/sources/`.

Each source uses the existing `endpoints/eq/task_<a|b>/seed_<0|1>/` layout,
with config, best/last checkpoints, history, best-validation and completion
records. Existing source directories are untouched.

## Verification and job gates

All **33 residual tests pass**, including both target subsets, cosine scores,
frozen vectors, gradients, strict reload, a one-epoch source-B fixture,
full-class source evaluation and rejection by the incompatible merge adapter.
Both complete-width real-data CPU checks pass synthetic gradients, residual
identity/projection semantics, all hidden C4 interfaces, output invariance,
reload and dataset shape/count checks. These synthetic checks are not source
accuracy estimates. Output:
`results/stage3/cifar10_variants_preflight_20261109/{clip_text,wide2}/`.

Use the existing `jobs/stage3_residual_cifar10.sh` dispatcher:

1. `CIFAR_STAGE=variant-check`, array 0–1%2: prototype and wide GPU gates.
2. `CIFAR_STAGE=variant-time`, array 0–1%2, after both gates: one real epoch
   on each task for each setting, checking finite training and estimating
   full duration. Require the 1.5x-buffered estimate to fit the declared
   four-hour source limit.
3. `CIFAR_STAGE=variant-train`, array 0–7%2, after timing succeeds: eight
   200-epoch sources. Indices 0–3 are CLIP A0/B0/A1/B1; 4–7 are wide
   A0/B0/A1/B1. The tasks use independent seeds as listed above.

All stages request one A100, eight CPU cores and 32 GB RAM per array task.
At most two A100s concurrently across the dependent chain. Invalid
dependencies cancel. GPU gates/timing have 20-minute limits; source jobs
four hours, a conservative bound rather than a measured run-time estimate.
The script never submits follow-up jobs. No merge jobs or extra seeds are
included in this training request. Receipt/config/source-code/target hashes
and exact submissions are recorded in the cohort launch directory.

Submitted 2026-11-09, tag **20261109T122554Z**, code **91ee5e0**:

| Stage | Job | Array | Dependency | Wall limit |
|---|---:|---|---|---|
| GPU checks | 29024351 | 0–1%2 | None | 20 minutes |
| Real one-epoch timing | 29024354 | 0–1%2 | afterok:29024351 | 20 minutes |
| Eight source specialists | 29024355 | 0–7%2 | afterok:29024354 | 4 hours/source |

All accepted with the scheduler's low-budget warning. At most two A100s
concurrently; stages do not overlap. Timing checks do not choose a training
hyperparameter or select source seeds. The four-hour bound is conservative,
not an estimate of charged compute. Training/timing results pending.
Receipt, frozen configs, old-source references, implementation checksums and
a copy of the small prototype bank and its provenance:
`results/stage3/cifar10_source_variants_launch_20261109T122554Z/`.
No merge jobs or additional source cohorts were submitted.
Both GPU checks subsequently completed 0:0: CLIP 0:32, width x2 0:29.
All source architecture/symmetry/gradient/reload gates pass on A100, with
hidden relative RMS below 9.45e-7. Timing remains queued and full training
depends on timing success; no source-performance or cost estimate yet.
