# Unfitted equivariant merging: code and proof guide

Checked against the working implementation on 2026-11-18. This is an explanation
and proof worksheet for writing the method yourself, not a completed paper section.
The canonical residual experiments use regular C4 fields. The partition argument
below applies to finite permutation actions and does not require a commutative group.

## 1. What is selected from data, and where?

The unfitted algorithm selects clusters of source feature coordinates using
calibration activations. Once the clusters are fixed, all coefficients of M and U
are determined. It does not optimize a free dense matrix or penalize an equivariance
loss. Call this activation-based constrained matching followed by matrix construction.

Read these functions in order:

| Role | Function |
|---|---|
| Collect source activation sums and second moments | `residual_merging.collect_backbone_statistics` |
| Compute the scalar Pearson correlation matrix | `task_study.similarities(record)[0]` |
| Greedily select a group-closed partition | `orbit_merging.orbit_ward(..., regular_only=True)` |
| Fill copy/average matrices from that partition | final lines of `orbit_ward` |
| Reorder output coordinates into canonical C4 regular fields | `residual_merging.canonical_regular_map` |
| Name the unfitted result `regular_equal` | `residual_merging.benchmark_maps` |
| Check intertwining identities and group law | `orbit_merging.dense_map_checks` |
| Check canonical 4x4 block weight sharing | `residual_merging.regular_map_audit` |
| Absorb maps into convolution weights | `residual_merging.transport_conv` |
| Handle branches, normalization, and heads | `residual_merging.ResidualBackboneMerge` |

`residual_merging.make_maps` calls the matcher and produces `equal_mean`;
`benchmark_maps` exposes these maps under `regular_equal`. The same helper also
constructs fitted variants, but they are separate maps. The fitting code is
`orbit_merging.fit_equivariant_decoder` and `common.reconstruction.fit_decoder`.
Those functions are not needed to define or prove the unfitted construction.

The central construction in the implementation is literally:

```python
u = torch.zeros(n, target)
for i, members in enumerate(clusters):
    u[members, i] = 1
m = (u / u.sum(0, keepdim=True)).T
```

Here `n` is the total number of scalar source coordinates across both models and
`target` is the number of scalar output coordinates, not the number of fields.
The current matcher uses a Ward-style standardized reconstruction score. It
retains ZipIt's merge/unmerge transport, but it does not retain ZipIt's original
alpha/beta matching recurrence. Do not describe this as changing only the
matrix constraint while leaving the complete original algorithm unchanged.

## 2. Use one convention consistently

Work at one feature interface, initially suppressing spatial positions.
Concatenate the two source features into x in R^n. Their group action is
R(g) = diag(rho_A(g), rho_B(g)). Let z in R^k have target action S(g).
Maps have shapes M in R^(k x n), U in R^(n x k).

Define the action on coordinate indices by R(g)e_i = e_(g.i). Thus
[R(g)x]_i = x_(g^-1.i). For regular fields, i=(field,h), and g.i=(field,gh).
The equations to prove are:

    M R(g) = S(g) M,        U S(g) = R(g) U,   for every g.

These are intertwining equations between potentially different-dimensional
representations. “Commutes with the group action” is a useful informal phrase,
but MR=RM is dimensionally wrong when source and target sizes differ.

## 3. Partition closure is the actual constraint

Let P={C_1,...,C_k} be a partition of the n source coordinates into nonempty,
disjoint clusters. Require that, for every g and every j, g.C_j is another
cluster. Write g.C_j = C_(pi_g(j)). Then pi_g is a permutation of the clusters.

The algorithm starts from singleton clusters, which satisfy this condition.
If it proposes identifying clusters C_a and C_b, it also identifies
C_(pi_g(a)) with C_(pi_g(b)) for EVERY g. The union-find code computes the
transitive closure of these identifications. This is the finest coarsening
forced by the proposed identification and all its translates.

Why closure survives each step: acting by h on the generating pair indexed by g
produces the generating pair indexed by hg. Therefore the set of generating
identifications is invariant. Applying h to a chain of identifications produces
another such chain, so the equivalence classes are permuted by h. Their unions
are exactly the new clusters. Induction from singleton clusters proves closure
of the returned partition. This argument does not depend on the data or score.

`regular_only=True` adds an output-representation restriction. C4 output orbits
must have four coordinates; D4 output orbits must have eight. Target feasibility
checks reject steps that overshoot or strand the requested budget. If no legal
step remains, the code raises an error instead of relaxing symmetry. This is a
greedy algorithm, with no claim of global matching optimality.

For a general group, an orbit of size |G| has trivial stabilizer and is a copy
of its regular action. Smaller orbits can still be equivariant, but are outside
the regular-only construction described here.

## 4. Proposition: the resulting M and U intertwine

Define U_ij = 1 if i belongs to C_j, and 0 otherwise. Define
M_ji = U_ij / |C_j|. Thus (Mx)_j is the cluster average and (Uz)_i copies the
cluster value to coordinate i. Define S(g)e_j = e_(pi_g(j)).

First check that S really is a representation. Since
(gh).C_j = g.(h.C_j), uniqueness of the cluster labels gives
pi_(gh) = pi_g composed with pi_h and pi_e = identity. Hence S(g)S(h)=S(gh).
Every group element maps clusters bijectively, so |C_(pi_g(j))|=|C_j|.

For the averaging map, directly compute:

    [M R(g)x]_j
      = (1/|C_j|) sum_(i in C_j) x_(g^-1.i)
      = (1/|C_(pi_(g^-1)(j))|) sum_(i in C_(pi_(g^-1)(j))) x_i
      = [Mx]_(pi_(g^-1)(j))
      = [S(g) Mx]_j.

This proves MR(g)=S(g)M for arbitrary x.

For the copying map, suppose i belongs to C_j. Then g^-1.i belongs to
C_(pi_(g^-1)(j)). Consequently

    [R(g)Uz]_i = [Uz]_(g^-1.i) = z_(pi_(g^-1)(j))
              = [S(g)z]_j = [U S(g)z]_i.

This proves R(g)U=US(g) for arbitrary z. The proof needs partition closure,
not invariant calibration data, a particular matching score, or fitting.

The implemented induced action S(g)=MR(g)U follows immediately from these
identities and MU=I below. Computing MRU for an arbitrary unstructured partition
would not establish the identities: the code explicitly checks them.

## 5. Copying and averaging are pseudoinverses

Because the clusters are disjoint and nonempty,

    U^T U = D = diag(|C_1|,...,|C_k|),
    M = D^-1 U^T = U^dagger,
    MU = I_k.

U has full column rank, so this is the usual full-column-rank pseudoinverse
formula. Equivalently U=M^dagger. In contrast, UM is the orthogonal projector
onto vectors that are constant within each cluster. Generally UM != I_n.

MU=I alone does not prove equivariance: a non-group-closed partition also has
that identity. The structural closure argument is indispensable.

These equalities use exact cluster averages. The official scalar ZipIt baseline
uses an epsilon in its averaging denominator; its copying map is then only an
approximate pseudoinverse. Our regular mean/copy constructor above uses exact
cluster-size division. Floating-point computations still have rounding error.

## 6. Connection to the structured matrices in the notes

`canonical_regular_map` does not fit or project weights. It permutes the output
coordinates so each free C4 orbit is ordered by g -> g.C_representative. If P is
that coordinate permutation, then M_new=P M, U_new=U P^T and
S_new(g)=P S(g) P^T. Intertwining is unchanged, while S_new is now a direct sum
of standard regular actions. This particular helper is C4-specific.

In canonical regular bases, each source-to-target field block B obeys
B L_g = L_g B. Equivalently B_(gh,gk)=B_(h,k) for every g,h,k. Setting g=h^-1
proves that B_(h,k)=a(h^-1 k), where a(t)=B_(e,t). Conversely, that formula
makes the entries invariant under simultaneous left translation and therefore
implies the intertwining equation.

For C4, these are circulant blocks, for example:

    a b c d
    d a b c
    c d a b
    b c d a

“Matrix of circulant blocks” is precise. Ordinary Toeplitz blocks lack the
required wraparound constraint and are insufficient. The cyclic example also
depends on a consistent ordering convention; reversing the generator changes
the displayed shifts without changing the theorem.

An equivalent finite-group description uses right translations
`[T_q f](h)=f(h q^-1)`. They commute with the left action because
L_g T_q f(h)=f(g^-1 h q^-1)=T_q L_g f(h). No interchange of g and q is used,
so this is valid for noncommutative groups too. General regular intertwiners are
linear combinations of right translations.

The UNFITTED regular partition maps form a smaller family: each nonzero M block
is a cluster-average coefficient times one right-translation permutation; its
U block is the inverse permutation. Why only one? The assignment from a source
regular orbit to a target regular orbit is equivariant and surjective; both
have |G| coordinates, so it is a bijection. A source field therefore contributes
exactly one coordinate to each corresponding target cluster. Within each target
field, the averaging coefficient is the reciprocal of the number of source
fields assigned there. General dense signed combinations arise in the fitted
extension, not in this unfitted construction.

A concrete C4 example makes this easy to explain. For two fields a,b in R^4
and a cyclic permutation P,

    z = (a + P b)/2,
    M = (1/2)[I  P],       U = [I; P^-1].

M averages after alignment; U copies back with the inverse alignment. For every
C4 action L_g, P L_g=L_g P, so both maps intertwine. Also MU=I. The actual matcher
chooses which fields align and how; its closure rule guarantees an equivalent
regular-field structure without explicitly optimizing the displayed blocks.

## 7. Theorem: transport preserves network equivariance

At consecutive interfaces, assume the source linear operator W_i obeys
W_i R_(i-1)(g)=R_i(g)W_i, and its bias obeys R_i(g)b_i=b_i. For two networks,
W_i is their block-diagonal operator. For convolution, treat W_i as the whole
spatial operator; M_i and U_i act identically at every spatial position.
Require the map intertwining identities at both interfaces. Define

    W_i* = M_i W_i U_(i-1),    b_i* = M_i b_i.

Then, moving the action through one factor at a time,

    W_i* S_(i-1)
      = M_i W_i U_(i-1) S_(i-1)
      = M_i W_i R_(i-1) U_(i-1)     [U intertwines]
      = M_i R_i W_i U_(i-1)         [source layer equivariance]
      = S_i M_i W_i U_(i-1)         [M intertwines]
      = S_i W_i*.

Also S_i b_i* = S_i M_i b_i = M_i R_i b_i = M_i b_i = b_i*.
Thus each transported affine operator is equivariant. This proof works with
rectangular maps; invertibility is not required.

For the whole graph, use induction over its operations:

- ReLU and other shared pointwise activations commute with permutation actions.
  This is sigma(Sz)=S sigma(z), NOT sigma(Mx)=M sigma(x).
- Evaluation normalization must have equivariant scale/statistics and invariant
  offset. OrbitBatchNorm pools and ties within actual permutation orbits. Spatial
  normalization/pooling sets must also be preserved by the spatial action.
- Both inputs to an addition must carry the same output action. A source identity
  skip transports to M_out U_in; a projection skip to M_out W_skip U_in. Only replace
  a transported skip by identity if M_out U_in=I in the chosen common coordinates.
- The common external input is duplicated into the sources by an equivariant map.
  At a partial-merge boundary, U feeds each retained source suffix. Heads and pooling
  must respect the chosen output action; invariant class logits are a special case.
- Spatial strides, padding, masks and exported kernels must satisfy the source
  equivariance assumption. A channel-map proof cannot repair a non-equivariant
  spatial discretization or an unsupported operator replacement.

This proves an equivariance guarantee for the resulting architecture under these
conditions. It does not prove equality to either source or to an ensemble, exact
commutation of nonlinearities with averaging, or preservation of classification
accuracy. An invariant output alone does not certify hidden equivariance.

## 8. How to turn this into a concise method section

Introduce M/U and the ordinary zip transport first. State the two intertwining
identities as the design requirement. Give the partition rule and average/copy
construction, with the C4 example beside it. State the partition proposition and
network theorem; move extended entrywise proofs to an appendix if space is tight.
Then describe the Ward score and implementation choices. Keep matching quality,
symmetry, reconstruction, and predictive accuracy as separate claims.

For the Ward score, let C be the scalar calibration correlation matrix and
E(P)=tr(C)-sum_j (1/|C_j|) sum_(a,b in C_j) C_ab. A legal proposal is ranked by
its increase in E divided by the number of removed coordinates. This is the
cluster-mean reconstruction objective on standardized features when C is their
Gram matrix. The actual correlation routine floors small denominators and clamps
values for numerical stability; avoid claiming exact raw-activation SSE or a
global optimum. Those numerical choices do not affect the closure proof.

A focused claim to develop in your own words: the algorithm searches only over
group-closed feature partitions, making the induced mean/copy maps intertwiners;
transport through these maps preserves equivariance when all remaining network
operations respect the induced actions.
