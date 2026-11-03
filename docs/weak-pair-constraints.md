# Weakest-pair constraint audit

The full explanation of the current reconstruction method and its distinction
from the older whole-field matcher is in
[the meeting notes](orbit-merging-explained.md). This file preserves the
selected-pair diagnostic that motivated it.

Updated 2026-11-02. Pair 1 uses source seeds 1 (digits 0–4) and 10001
(digits 5–9). It was selected after inspecting the five-pair results; every
follow-up here is exploratory. Existing source and five-pair artifacts stay
unchanged. No source models are retrained.

## Completed diagnostic: what changed the result

Job `28824350` completed in 1m37s. All 25 result rows were checked against
their saved predictions, and the three original depth-two accuracies were
recovered exactly. Four focused tests cover quotient actions, mixed-orbit
normalization/ReLU compatibility, native identity recovery and an actual
mixed-orbit shared model. No source training or gradient-based fitting was used.

Two convolution layers are physically shared in the following rows. The old
methods use alpha=0.3/beta=1. The two new reconstruction matchers have no
alpha/beta penalty; their objective and scalar widths are identical to each
other, with only the allowed output orbit types differing.

| Method | Task A | Task B | Mean | Joint | Invariance MSE |
|---|---:|---:|---:|---:|---:|
| official_scalar | 82.27% | 78.49% | 80.38% | 62.02% | 1.82e-01 |
| phase_blind_fields | 69.60% | 60.52% | 65.06% | 47.00% | 2.36e-12 |
| group_aware | 75.40% | 55.52% | 65.46% | 47.04% | 2.75e-12 |
| orbit_ward_regular | 94.24% | 75.88% | 85.06% | 68.62% | 1.01e-12 |
| orbit_ward_mixed | 94.84% | 77.88% | 86.36% | 69.76% | 1.20e-12 |

The reconstruction-based rule improves the old group-aware result from
65.46% to **85.06% without relaxing regular fields** (+19.60 points). Allowing
mixed permutation orbits then reaches **86.36%**, a further +1.30 points.
It exceeds the scalar mean by 5.98 points, although task B is slightly lower
(77.88% versus 78.49%). These are results on one deliberately selected weak
pair, not a replacement for the five-pair comparison.

The largest improvement therefore comes from the matching objective/greedy
rule rather than the output-type relaxation alone. In layer 1, the old method
selected six two-field clusters. The regular-only reconstruction matcher
instead preserves four source fields unchanged and merges the other eight
into two four-field clusters. The architecture did not require the old
balanced pair choices; reuse penalties and complete-link scoring encouraged
them. This is a concrete algorithmic difference, not a proof isolating which
individual scoring/budget heuristic is responsible.

The mixed output actually uses the added freedom: layer 1 has five size-four
orbits and two size-two orbits (24 coordinates); layer 2 has eleven size-four,
one size-two and two size-one orbits (48 coordinates). The scalar widths match
the old models. There are six additional BN affine parameters versus the
regular-only candidate; convolution widths and readouts are unchanged.

## Localizing the loss

| Current group-aware construction | Mean task accuracy |
|---|---:|
| Project interface 1 only; retain source operators | 91.28% |
| Project interface 2 only; retain source operators | 86.96% |
| Project both interfaces; retain source operators | 68.54% |
| Build the actual shared two-convolution prefix | 65.46% |

The failure already appears when the two compression maps are composed,
before replacing both source computations with a shared prefix. Weight/BN/
nonlinearity fusion adds further loss. This identifies composition as a
target for investigation; individual reconstruction error is not a complete
predictor of downstream accuracy. With the new mixed-orbit maps, projecting
both interfaces reaches 87.58% and the actual shared prefix reaches 86.36%.

The frozen variants have now been evaluated on all five pairs and at 2/4/6
shared convolutions; see [the current findings](disjoint-cnn-findings.md).
The depth-two means are 83.19% regular and 83.79% mixed, versus scalar 84.80%.
The selected-pair improvement therefore does not establish a seed-robust
advantage. The rows in this diagnostic retain task-specific four-layer suffixes
and readouts. The expanded-filter storage limitation remains.

Artifacts: `results/stage1/disjoint_c4/weak_pair_orbits/report.md`,
`map_audit.json`, `results.json`, saved predictions and merged checkpoints.

## Current methods

Both methods build a physically shared convolution prefix using
`W* = M_A W_A U_A + M_B W_B U_B`, preserve the source task suffixes/readouts,
and reset BN statistics with the same training-only data. They differ in:

| Component | Scalar control | Current group-aware method |
|---|---|---|
| Matching units | Individual scalar coordinates | Complete four-component regular C4 fields |
| Output feature type | Arbitrary coordinate clusters; no symmetry guarantee | Fixed number of regular C4 fields |
| Similarity | Per-coordinate Pearson correlation | Whole-field Pearson over examples, positions and orientations, maximized over allowed right shifts |
| Clustering | Pinned, unchanged official greedy matcher | Our complete-link/phase matcher with separate reuse penalties and budget rules |
| Output normalization | Independent scalar BN | BN parameters and normalization sets tied over four-component fields |
| Maps | Cluster means and coordinate copying, official normalization epsilon | Cluster means with right-regular alignments, inverse copying |

Thus the comparison is not solely the same matcher with a legality mask.
The custom-scalar and same-matcher no-phase controls are retained to expose
these differences. Source BN tying matters as much as the linear maps.

## Accuracy and symmetry on this pair

These are the actual depth-two, alpha=0.3/beta=1 validation results.
Probability invariance MSE is averaged over both tasks and all four rotations.
Hidden error is relative RMS at the shared prefix, including spatial and fiber
transformation, on the 16-image training probe.

| Method | Task A | Task B | Mean | Probability invariance MSE | Hidden equivariance relative RMS |
|---|---:|---:|---:|---:|---:|
| Official scalar matcher | 82.27% | 78.49% | 80.38% | 1.82e-1 | 7.65e-1 |
| Phase-blind fields | 69.60% | 60.52% | 65.06% | 2.38e-12 | 3.12e-7 |
| Current group-aware | 75.40% | 55.52% | 65.46% | 2.75e-12 | 3.06e-7 |

The scalar partition also fails the test for *any consistent induced quotient
action*: the residual of `rho_source U - U (U^dagger rho_source U)` is 2/3 at
both interfaces. This is a real failure of invariant-kernel/partition closure,
not merely using the wrong canonical ordering for an otherwise equivariant
compressed representation. The structured partitions have residual ~3.3e-16.

The distinction is important: accuracy retention and symmetry preservation
are separate measurements. Here the structured construction preserves symmetry
but loses more predictive information.

## What the saved maps show

First layer: 48 source coordinates (12 regular fields) become 24 coordinates.
Current group-aware matching insists on six regular output fields. Scalar
matching produces 24 coordinate clusters. Twelve of those clusters contain
coordinates from just one original field: ten two-coordinate clusters and two
singletons. Thus ten coordinate reductions occur within original fields, and
six original fields retain exclusive output clusters. This describes final
clusters, not the chronological matching trace.
Current group-aware maps have no single-original-field output coordinate
clusters. The scalar map has four cross-source coordinate clusters, versus
sixteen for the group-aware map. This suggests it spends its coordinate budget
differently, preserving more source-specific feature identities while reducing
some orientation detail.

On natural training post-ReLU observations, relative reconstruction RMS for
scalar/current group-aware maps is 28.87%/31.79% at layer 1 and 40.40%/41.42%
at layer 2. These are feature errors from stored raw moments, not classification
errors or evidence that the entire shared nonlinear block is preserved.

## Which restrictions are necessary?

The necessary linear requirement is that M and U intertwine the assigned
source and merged actions. The surviving normalization, nonlinearity and
pooling must also respect those actions. Arbitrary scalar clusters do not
satisfy this automatically.

Requiring every output feature orbit to have four components is optional.
So are the current single-shift block form, equal cluster weights/copy decoder,
correlation score, complete-link rule, and alpha/beta bookkeeping. These are
algorithmic choices, not consequences of the equivariance theorem. Broader
linear maps may require an activation change if their output action is not a
permutation. A dense irrep-space PCA cannot simply inherit pointwise ReLU.

A conservative relaxation preserves the permutation action needed by ReLU but
allows C4 feature orbits of sizes one, two and four. For example, for a field
(a,b,c,d), the two coordinates ((a+c)/2, (b+d)/2) are swapped by a quarter-turn.
A half-turn acts trivially on their fiber coordinates while still rotating
spatial positions. This is a representation of the full C4 group, not replacing
C4 with a smaller input symmetry group.

## Generalized hard-cluster construction

Let C_k partition the source coordinates. Require every group element to map
each whole cluster onto another cluster. Define U as cluster membership (copy)
and M as the corresponding row-normalized averages. The induced action permutes
clusters. Cluster sizes are constant along each output orbit, so both M and U
intertwine; U=M^dagger and MU=I by disjointness. Conversely, for these hard
partitions, a compatible induced permutation action requires this cluster
closure. Whole-field plus phase matching is a sufficient special case.

Pointwise ReLU commutes with the new permutation action. BN is replaced by
normalization over each *actual* output orbit, with tied affine parameters and
running statistics. Retained suffixes use their original regular-field action
and normalization. The decoder is absorbed only into the next convolution;
it is not pushed through a nonlinear operation as an exact identity.

## Controlled experiment

Job `28824350`, output `results/stage1/disjoint_c4/weak_pair_orbits/`:

- Current scalar, phase-blind and group-aware maps at interfaces 1, 2 and both.
- Projection-only rows retaining both source computations, to distinguish
  compression loss from loss caused by building a single shared prefix.
- Actual one- and two-convolution shared-prefix rows.
- A new orbit-closed Ward matcher, tested with only regular four-component
  output orbits and with mixed one/two/four-component output orbits. Both use
  the same standardized reconstruction objective and scalar width. This is a
  new matcher, not a claim of unmodified ZipIt alpha/beta behavior.
- Exact intertwining, normalization/nonlinearity compatibility, native-model
  recovery, actual mixed-orbit model symmetry, strict checkpoint reload, and
  reproduction of the existing depth-two baselines are checked.

The mixed-orbit method has additional flexibility but no accuracy guarantee.
Inspect whether the constraint relaxation actually changes the partitions,
then compare its predictive performance to the matched regular-only control.
These models store expanded filters; no native-checkpoint storage advantage is
claimed. The completed results and their limited interpretation are at the top of this
note; no broader accuracy guarantee follows from the quotient construction.
