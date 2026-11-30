# The current merging method, from activations to a shared network

Meeting notes, 2026-11-03. Implementation: `task_study.py`, `orbit_merging.py`
and `finite_group.py` under `experiments/mnist/`.

## The central idea

We retain ZipIt's affine merge/unmerge operation. We select the maps by a new
greedy reconstruction rule, requiring every coordinate identification to be
consistent under the entire group. The output may carry a different
permutation representation. The regular-only and mixed-orbit versions share
the same objective and scalar feature budget.

This distinguishes three algorithms: original scalar ZipIt, our older
whole-field/phase-aware matcher, and our current reconstruction matcher.
The latter is a ZipIt-style construction, not the unchanged official matcher.

## 1. What the source activations are

Two independently initialized specialists A/B receive the same calibration
images, transformed by every element of the chosen group. At each convolution
we collect post-BN/post-ReLU features. At the two downsampling interfaces the
statistics are collected before fixed antialiased pooling. Linear fiber maps
commute with this spatial pooling, although the score is measured before it.

For a layer with F regular fields per source and group order q, each image
location has Fq coordinates per model. Concatenate the two sources to form
`x = [f_A; f_B]`, with 2Fq coordinates. A coordinate is a scalar activation
function over calibration observations, not one isolated activation value or
one convolution weight. Observations are shared image/action/spatial samples.
Group action also moves spatial positions; our channel maps are applied in
the same way at every position.

Current calibration uses 1,024 task-balanced training images, all group
actions and up to 512 shared spatial samples per batch. Selection does not
optimize class labels; labels are used for balancing the calibration pool.

## 2. The statistics and reconstruction score

FP64 sums and products give means, covariance and a stabilized scalar Pearson
correlation matrix C. Conceptually, C is the Gram matrix of centered,
standardized feature functions z_s. The implementation floors covariance
normalization denominators at 1e-7 and clips correlations; inactive coordinates
are diagnosed separately. Exact standardized-SSE interpretation assumes
nondegenerate statistics; the numerical implementation is a Ward-style
reconstruction surrogate.

For a coordinate partition P={C_k}, define cluster centroids

    zbar_C = (1/|C|) sum_{s in C} z_s.

The surrogate objective is

    E(P) = sum_C sum_{s in C} E_cal[(z_s - zbar_C)^2]
         = sum_s C_ss - sum_C (1/|C|) sum_{s,t in C} C_st.

For an ordinary two-cluster merge A,B, its increase is

    Delta E = |A||B|/(|A|+|B|) * E_cal[(zbar_A-zbar_B)^2].

Ward and average-link Pearson both use this scalar correlation matrix. For
unit-variance singleton pairs, the Ward cost is 1 minus Pearson correlation.
For regular-only proposals in this singleton regime, averaging this cost
over the aligned coordinates gives the same ordering as averaging their
Pearson correlations. After clusters grow, Ward accounts for cluster sizes
and the squared distance between their centroids, including the coherence
within each cluster. A regular group-closed proposal changes one cluster pair
per orientation simultaneously. Evaluating its aggregate activation error
gives an objective aligned with the mean/copy reconstruction map.

The expanded entries of an equivariant kernel are tied across orientations,
so a field-level merge can affect several orientation channels and their
incident kernels together. Every regular-only proposal removes the same
number of coordinates, so a uniform group-size multiplier leaves the ranking
unchanged. Whether the coupled choices make Ward more useful is empirical.
Ward uses standardized activation reconstruction, and the functional effect
also depends on the raw activation scales and on the downstream weights.

The score-only CIFAR ablation uses the same legal proposals and right
alignments for regular Ward and regular average-link Pearson. The latter
averages pairwise Pearson correlations across the two current clusters and
across the aligned orientations. A scalar comparison on the same source
pairs measures whether the Ward advantage changes with group closure.
Compare the scores at fixed width with mean/copy maps and with the same
reconstruction fit, using held-out raw activation error and development
joint accuracy. The earlier weak-pair comparison also changed linkage,
reuse penalties and within-source rules.

The older whole-field score flattened orientations into observations and used
a field-wide mean/scale; the current rule uses the scalar-coordinate matrix
derived from the same raw observations. These scores are not identical by
definition. Standardization affects selection; deployed maps average original
activations without whitening them. Small surrogate error is not a bound on
raw reconstruction error or task accuracy, and offsets/scales can still matter.

## 3. Which identifications are legal

Initially every source coordinate is its own cluster. A proposal identifies
two current clusters. We also identify their images under every g in G, then
take transitive closure. Overlapping identifications are consolidated before
scoring. Consequently the group sends each whole cluster onto another whole
cluster: g C_k = C_{pi_g(k)}.

For C4, identifying coordinate 0 with 2 in a regular field also identifies 1
with 3. Identifying 0 with 1 forces all four into one cluster. These remove
two and three coordinates respectively, not necessarily one per proposal.

We score the complete group-consistent proposal by

    (increase in E) / (number of coordinates removed).

The lowest score wins. We reject proposals that overshoot the target width
or strand the remaining width. The process is greedy, not globally optimal.
There is no alpha reuse penalty or beta within-source budget. Features may
combine within a source, across sources, or within original regular fields.

For D4, all rotations AND reflections are used. Rotation-consistency alone
can accept an invalid partition. Output orbits may have size 1,2,4,8, and
equal-size orbits can have different group actions. Budget feasibility tracks
stabilizer-conjugacy types G/H and possible equivariant quotients, not just
orbit sizes. The exact lookahead can quotient one orbit or map two orbits
onto a common quotient. Every surjective G-map factors into such steps.
This feasibility computation does not change the reconstruction objective.

## 4. Merge maps, unmerge maps and the theorem

Every final cluster defines one output scalar coordinate:

    M[k,s] = 1/|C_k| if s belongs to C_k, otherwise 0;
    U[s,k] = 1       if s belongs to C_k, otherwise 0.

M averages; U copies the merged coordinate back to each source member. Cluster
sizes can exceed two, and source singletons can remain. Thus coefficients
are 1/|C_k|, not always 1/2.

Disjointness gives M M^T = diag(1/|C_k|), so

    M^dagger = M^T (M M^T)^(-1) = U;   M U = I.

In the opposite direction U M averages within each source cluster and
generally loses information. It is an orthogonal projection, not the identity.

The merged action rho*(g) permutes clusters according to pi_g. It can be
computed as M rho_source(g) U, but that expression is not a guarantee for an
arbitrary M: group closure is what makes it a genuine permutation action.
The group identities hold, including rho*(g)rho*(h)=rho*(gh).

Cluster sizes are equal along an output group orbit. Transforming before
averaging therefore agrees with averaging before transforming. Copying has
the same property:

    M rho_source(g) = rho*(g) M;
    U rho*(g)       = rho_source(g) U.

These verify the hypotheses of Theorem 1. Zeros and averaging coefficients
alone do not establish them. This construction is sufficient for the theorem;
it does not cover every possible linear intertwiner.

### Why fewer group coordinates still permit the full group action

The group order is not a minimum representation dimension. A regular field
has |G| coordinates, but a general output orbit can have fewer. In particular,
the number of fields and the number of coordinates in each field/orbit are
different quantities.

The precise guarantee is a representation of the **same full group**, rather
than equivalence to the original regular representation. To see this directly,
the partition condition gives g C_k = C_{pi_g(k)}. Then

    (gh) C_k = g (h C_k) = C_{pi_g(pi_h(k))}.

Distinct nonempty clusters imply pi_gh = pi_g composed with pi_h, and pi_e is
the identity. The induced matrices therefore obey the full group law. The
averaging/copying identities above make the compression an equivariant map
onto this representation. No assumption of invertibility is made.

For a cluster C_k, let H_k = {g : g C_k = C_k}. This is its stabilizer subgroup.
The orbit of C_k is identified with the left cosets G/H_k by gH_k -> g C_k,
so its size is |G|/|H_k|. Every g still acts. For C4, opposite-pair averaging
has a two-coordinate orbit: quarter-turns swap the two averages, while a
half-turn fixes both. This loses orientation information and the fiber action
is not faithful, but the action is a valid representation of C4. Spatial
positions still transform. A smaller orbit need not be nonfaithful: the
four-coset D4 action for a reflection stabilizer is faithful. In any case,
equivariance alone promises neither injectivity nor preservation of accuracy.

This is why smaller orbits do not need to be discarded. They need a defined
output action, a proof of the group/intertwining identities, and compatible
operations throughout the network. An arbitrary truncated regular field
without these properties would not be justified.

## 5. A concrete two-source example

Let A=(a0,a1,a2,a3), B=(b0,b1,b2,b3) be two regular C4 fields, with opposite
orientations similar within each source. Both methods compress eight scalars
to four, but may spend that budget differently.

The old whole-field family can average aligned A/B into one four-component
regular field. The new mixed family can instead retain

    ((a0+a2)/2, (a1+a3)/2, (b0+b2)/2, (b1+b3)/2).

It preserves both source field identities while reducing orientation detail.
A quarter-turn swaps the first pair and swaps the second pair: output action
`diag(swap,swap)`. This four-dimensional representation is different from one
four-cycle regular field, but is a valid representation of the full C4 group.
A half-turn still rotates spatial positions even though its fiber action is
the identity. Neither construction guarantees which information the task needs.

For one field the maps are

    M = 1/2 [[1,0,1,0], [0,1,0,1]],
    U =     [[1,0], [0,1], [1,0], [0,1]].

An equivariant circulant linear weight

    W = [[a,b,c,d], [d,a,b,c], [c,d,a,b], [b,c,d,a]]

becomes `M W U = [[a+c,b+d], [b+d,a+c]]`, which commutes with the swap.
This illustrates legal weight transport through compressed input/output
representations. Actual two-source layers use the block-diagonal W_A/W_B rule
below, not this one-source toy matrix.

The D4 analogue can average pairs {g,gs}, where s is a reflection. The four
output coordinates are indexed by cosets g{e,s}; left multiplication permutes
them. G/H here is a G-set and need not be a quotient group: H need not be
normal. This distinction matters for noncommutative groups.

## 6. How weights become one shared prefix

At layer i split M_i=[M_i^A M_i^B] and U_{i-1} vertically by source. The
shared convolution is

    W_i* = M_i^A W_i^A U_{i-1}^A + M_i^B W_i^B U_{i-1}^B.

Read right to left: decode each source input, apply its convolution, then
merge outputs. The channel maps act on every spatial kernel offset. The
first layer receives the common image, so each source input decoder is I.
For biased affine layers b_i*=sum_t M_i^t b_i^t; our backbone convolutions
have no bias.

This weight rule is unchanged from ZipIt. Current candidates store persistent
expanded filters, not edits to escnn's temporary caches. They are fixed
equivariant inference snapshots; unconstrained future training of dense
weights would require enforcing the constraints again.

All prefix convolutions are physically shared. The source prefix modules
are removed from retained suffixes. At a partial boundary U^t is absorbed
into the next source convolution, which is an exact linear absorption given
the compressed features. At depth six the copy decoder is applied BEFORE
each original nonlinear group-max pool; the two task readouts remain separate.

## 7. ReLU and normalization

The induced action is a permutation, so ReLU commutes with it. Nevertheless
ReLU(Mx) generally differs from M ReLU(x). Building a shared nonlinear layer
therefore preserves symmetry without exactly preserving the source functions.
Post-activation matching does not make this nonlinear approximation vanish.

BN must respect the actual induced action. We group coordinates into their
true transitive output orbits; each orbit shares affine parameters and running
statistics, with normalization over batch, its orbit coordinates and space.
Different orbits remain separate. Source suffixes retain regular-orbit tying.
The learned BN affine values are initialized from the merged source values;
running statistics are reset with 4,096 common training images and no gradients.
This recalibration does not change learned parameters or make BN fusion exact.

## 8. Regular versus mixed, and what changed from before

| Choice | Official scalar ZipIt | Older phase-aware fields | New regular reconstruction | New mixed reconstruction |
|---|---|---|---|---|
| Primitive matching units | Scalar coordinates | Complete regular fields | Coordinates with group-closed identifications | Same |
| Output action | Unconstrained | Regular fields | Regular orbits only | Any allowed induced permutation orbits |
| Selection | Official correlation/min updates, alpha/beta rules | Our complete-link phase score, penalties and purity budgets | Ward-style reconstruction per removed coordinate | Same objective |
| Phase alignment | No group-aware requirement | Explicit right-regular search | Implicit in group-consistent identifications | Same, plus within-field quotienting |
| M/U | Cluster means/copies, upstream epsilon | Aligned field means/inverse copies | Exact coordinate means/copies | Same |
| BN | Independent scalar coordinates | Tied regular fields | Actual regular orbits | Actual mixed orbits |
| Affine weight rule | M W U | Same | Same | Same |

The regular-only control is important: on the selected weak MNIST pair the
old method gave 65.46%, new regular 85.06%, new mixed 86.36%. Most recovery
came before allowing smaller output orbits. That comparison changes several
scoring/greedy details and does not isolate one heuristic as the sole cause.
Across seeds/datasets mixed is not consistently better; both controls stay.

## 9. What is established and what remains empirical

Equivariance follows from the map identities and compatible operations; it
is also measured on complete group actions. Accuracy depends on what is lost.
Maps are currently fitted independently on natural-source activations, not
refitted on the already merged prefix, so local errors can interact. The
hard-partition/equal-average family is still an algorithmic restriction;
broader intertwiners can require different nonlinear adapters.

The models merge independent, separate-task checkpoints without gradient
retraining. Our goal is useful performance comparable to scalar ZipIt while
retaining equivariance. The 15-pair D4 shallow means are 72.70% mixed versus
72.53% official scalar; the paired interval remains wide. We assess the
sharing/accuracy trade-off against matched scalar baselines alongside the
added symmetry guarantee. Superior accuracy is not a success requirement.

At source scalar widths, both-head inference saves about 15/38/50% of
convolution/matmul FLOPs at depths 2/4/6. Known-task execution has the same
arithmetic cost as one specialist; latency depends on actual implementation.
Expanded filters do not establish storage savings over native steerable
coefficients. FLOPs, wall time, storage, equivariance and accuracy are separate
measurements, not interchangeable meanings of a successful merge.

## 10. Structural audit after the meeting — 2026-11-04

Audited the first six saved interfaces for all 15 D4 Fashion-MNIST pairs,
six methods, baseline beta=1: 540 maps. No fitting, inference or GPU job.
The repeated reference maps in diagnostic files agree exactly. Input map
file hashes and per-map results are recorded under
`results/stage1/fashion_d4/structural_audit/audit.json`.

| Method | Group-closed maps | All output orbits regular | Maximum M/U intertwiner residual |
|---|---:|---:|---:|
| Older phase-aware whole fields | 90/90 | 90/90 | 0 |
| Phase-blind whole fields | 90/90 | 90/90 | 0 |
| Regular Ward | 90/90 | 90/90 | 1.12e-16 |
| Mixed Ward | 90/90 | 0/90 | 1.12e-16 |
| Official scalar ZipIt | 38/90 | 0/90 | 0.75 |
| Scalar Ward | 11/90 | 0/90 | 0.875 |

For all structured maps, every D4 multiplication identity is verified exactly
on the induced permutations. Regular outputs are reordered using each orbit's
representative and the known group multiplication; both M and U then satisfy
the group-convolution weight-sharing formula exactly. Checking the raw saved
row order without this reordering would be misleading.

Mixed maps have 12 size-one, 32 size-two, 725 size-four and 333 size-eight
output orbits across these interfaces. Each representative row is invariant
under its stabilizer and generates every row in its orbit by input coordinate
permutations, with zero measured residual. Every one of the 90 complete mixed
fiber actions is faithful (kernel contains only the identity), despite having
smaller constituent orbits. Thus these particular maps preserve distinct
actions for all eight elements even on the complete channel space alone.

Some scalar-control partitions happen to be group closed. This is not a
guarantee for the scalar method or its assembled network: the scalar adapter
does not propagate these induced representations through all interfaces and
normalizations. Conversely, closed-map checks are stronger than just testing
whether a chosen canonical regular action fits an arbitrary output ordering.

Copying differs from the numerical pseudoinverse by at most 2.99e-8 for the
structured float32 maps. The official epsilon normalization gives an error
around 1e-5; this is recorded separately from symmetry, as in the theorem notes.

### Which restrictions are mathematical, and which are our algorithm

| Restriction | Reason |
|---|---|
| A representation of the full group at each interface | Required for the stated equivariance guarantee |
| M and U intertwine the chosen actions | Sufficient conditions used by Theorem 1 |
| Nonlinearities, normalization and branches use compatible actions | Required to apply the guarantee to the assembled network |
| Group-closed clusters | Necessary and sufficient within our hard-partition/copying family, not for arbitrary linear intertwiners |
| Regular output fields only | Optional architectural restriction; mixed relaxes it |
| Permutation output actions | Our sufficient choice supporting ordinary pointwise nonlinearities |
| Disjoint clusters, equal averages and copying | Our chosen compression family; not required by equivariance alone |
| Ward objective, Pearson statistics, greedy proposals and half-width budget | Selection/design choices; not assumptions of the equivariance proof |

For regular outputs, the meeting notes' free identity-row kernel and group
weight sharing describe all linear intertwiners. Our whole-field blocks are
a restricted subset. For smaller orbits, a representative row must also be
invariant under its stabilizer, so it is not completely unconstrained.
The score-selection procedure need not itself be equivariant to guarantee
that a structurally admissible selected map is an intertwiner. Robustness of
selection to data/basis changes is a separate question with its own explicitly
specified transformation law.

Reproduce with the existing runner:

```bash
python -m experiments.mnist.task_study audit-maps \
  --config configs/mnist/stage1_fashion_d4_15pairs.json \
  --study-root results/stage1/fashion_d4 \
  --output-dir results/stage1/fashion_d4/structural_audit
```

The local appendix proposition on group-closed partitions now states the full
group law and the coset interpretation explicitly. These are symmetry
guarantees, not a claim of equivalent representations or lossless merging.
