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

The method therefore uses correlation information, but its cluster objective
differs from selecting the largest pair correlation and updating similarities
by minima/reuse penalties. We changed both the selection objective/update and,
for the mixed version, the allowed representations. This is not an isolated
test of correlation versus another completely independent statistic.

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
retraining, retaining useful partial-merge performance comparable to scalar
ZipIt on the current datasets. They do not consistently beat scalar or match
the specialists. These standard sharing/accuracy trade-offs are assessed
against matched scalar baselines, alongside the added symmetry guarantee.

At source scalar widths, both-head inference saves about 15/38/50% of
convolution/matmul FLOPs at depths 2/4/6. Known-task execution has the same
arithmetic cost as one specialist; latency depends on actual implementation.
Expanded filters do not establish storage savings over native steerable
coefficients. FLOPs, wall time, storage, equivariance and accuracy are separate
measurements, not interchangeable meanings of a successful merge.
