# Paper evaluation plan

## Seven settings and five pairs each

| Dataset | Groups | Class split | Residual stages | Shared blocks |
|---|---|---|---|---|
| CIFAR-10 | C4, D4 | 5 + 5 | 3 / 3 / 3 | 9 primary, 3 secondary |
| PathMNIST | C4, D4 | 4 + 5 | 3 / 3 / 3 | 9 primary, 3 secondary |
| ModelNet40 | 3D D4, T, O | 20 + 20 | 2 / 2 / 2 | 6 primary, 2 secondary |

Use pair IDs 0–4 with seeds (i, 10000 + i) in every cell. Hold the task split,
preprocessing, training schedule, calibration IDs and BN-recalibration IDs
fixed within each width comparison. Select each checkpoint by own-task
validation cross-entropy. Use the same frozen pairs across methods and depths.
Report seed-level values, mean ± sample SD and paired differences. These
replicates measure initialization variation on a fixed dataset split.

Existing five-pair CIFAR-10, three-pair PathMNIST and single-pair ModelNet40
outputs are pilot evidence for the design. Reuse an existing pair at a
candidate width when its training configuration matches. Every selected
width in the paper must have all five pairs.

## Find the minimum stable source width

1. **Screen on validation.** Keep one source's expanded width as the target
   at every stage and the 1:2:4 field ratio fixed. Use predetermined pairs 0
   and 1 to bracket the transition. Step below the known width first in the
   planar settings. Evaluate intermediate integer field counts as necessary.
2. **Confirm on five pairs.** At the smallest passing candidate and the
   adjacent narrower point, measure the unmerged pair, both ZipIt variants,
   and both EquiZipIt variants. Assess full sharing first. The partial
   condition is a separate operating point.
3. **Proposed first-screen rule.** Require the unmerged pair's Avg. Acc. to
   be no more than 1 percentage point below the reference width, and full unfitted
   EquiZipIt to pass its symmetry audit and average no more than 7.5 points below the
   same-width unmerged pair. At five-pair confirmation require all five
   audits to pass and sample SD of the paired merge loss to be at most
   2 points. These are starting tolerances to agree before screening.
   The unfitted rule gives a stable reference for the fitting ablation.
   Show all tested widths and failed runs. If no width meets the rule,
   report that outcome and the observed trade-off.
4. **Freeze the final widths and protocol before the next test pass.**
   Save the selection rule, methods, depths, seeds and action assignments.
   Existing test results have already been inspected and count as pilot
   evidence where they informed the research design.

| Setting | Initial stage-1 fields (stage 2 is 2× and stage 3 is 4×) |
|---|---|
| CIFAR-10 | C4 18, 26, 35. D4 13, 19, 25 |
| PathMNIST | C4 12, 18, 24. D4 9, 13, 17 |
| ModelNet40 | D4 8, 12, 16. T 8, 12, 16. O 4, 8, 12, 16, 24 |

Expand the grid when needed. Report free parameters and dense export size.
Keep the matched expanded-width ModelNet40 comparison visible as a control
alongside the minimum stable widths.

## Baselines and primary tables

**References.** Individual specialists and the unmerged pair. Show own-task
accuracy for specialist rows. Joint Acc. is undefined for a single specialist.

**Structured merges.** Weight averaging, equivariant alignment + averaging,
ZipIt + projection, ZipIt + fit + projection, EquiZipIt, and EquiZipIt + fit.
Averaging applies at full sharing. Record failed projection and other symmetry
gates explicitly.

**Unconstrained scalar ZipIt block.** Original ZipIt and ZipIt + fit. The fit
alone does not impose equivariance. Use the same source checkpoints and target
widths as the structured merges. Cite original ZipIt for its matching
algorithm and CIFAR-10 5+5 connection. Its original models used CLIP-style
heads. Our comparisons use separate CE heads with a shared joint scoring rule.

1. **FLOPs, Avg. Acc., Joint Acc.** Measure one forward on the actual export,
   including both heads and executed channel maps. Count two FLOPs per
   multiply-add. Avg. Acc. equally weights the two task-aware accuracies.
   Joint Acc. is the accuracy of the highest within-head softmax score across
   all classes, without supplying task ID. Freeze the same rule across
   methods. The unequal PathMNIST head sizes can affect confidence. An
   alternative calibration rule can be fitted on validation and reported as
   a separate sensitivity check. Existing ModelNet40 reports used pooled
   task-aware accuracy, which weights by example count.
2. **Hidden equivariance and output invariance.** Report the maximum
   per-site relative RMS of \(h(gx)-\rho(g)h(x)\), and maximum absolute logit
   change over the prescribed probe and all group elements. Apply the canonical
   action to the scalar rows as a diagnostic. Report the per-dataset probe,
   audited sites and numeric tolerances. The table shows the worst measured
   errors across pairs.

The paper-table command is **python -m evaluation.paper_tables manifest.json table.md**.
The manifest maps each display setting to five test results.json paths in
pair order. Older test outputs lack some new metrics.

## Ablations

- **Reconstruction versus accuracy.** At each setting and depth, keep the
  partition, target width, BN calibration inputs and fit settings fixed.
  Measure per-interface \(\|x-UMx\|^2/\|x\|^2\) on fitting activations and
  on a fixed disjoint subset of the training inputs. Report paired reductions
  alongside paired changes in Avg. and Joint Acc. Compare both fitted families
  to their anchors. Local reconstruction and downstream scores can rank
  methods differently. Freeze the interface list and aggregation.
- **Network scale and merge effectiveness.** At the selected minimum width
  and at least two wider widths, retrain all five pairs and keep one-source
  width as the target. Plot Avg. and Joint Acc. against free source parameters
  and annotate actual merged FLOPs. Include the unmerged and scalar curves.
  Show full versus partial sharing and retain the adjacent narrower point
  on the validation curve. A separate fixed-source target-width sweep
  can isolate merged capacity. [ZipIt §6 and Figure 6b](https://proceedings.iclr.cc/paper_files/paper/2024/file/7dbb5bfab324e3b86af9bd0df15498dd-Paper-Conference.pdf#page=9)
- **Randomly transformed test inputs.** Draw one uniform group element per
  canonical test row from a fixed seed, including identity. Reuse the
  assignment across methods and pairs. Use exact planar rotations and
  reflections or exact ModelNet40 voxel rotations after preprocessing.
  Score one view per sample. Report transformed Avg. and Joint Acc. and
  paired changes from identity. Keep the all-actions symmetry probe separate.
  The test evaluators accept **--transform-seed** and save action IDs and logits.

## Execution order

1. Agree on the stability tolerances, then run the validation width screen.
2. Confirm across five pairs and freeze the selected widths and ablation grids.
3. Complete the standing suite, reconstruction measurements and validation audits.
4. Evaluate the locked models on identity and random-action test sets. Use a
   fresh test output directory per width and give the paper table generator
   the five matching pair results.
5. Produce both main tables, fit-versus-accuracy and width figures, and
   transformed-test results. Retain the seed-level records.
