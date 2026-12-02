# Anchored reconstruction fitting: derivation and attribution

Historical launchers and plotting scripts referenced below may require an
earlier Git revision to replay.

This note describes the current canonical regular/full-fit method, not the
historical mixed-representation default. Implementation: `common/reconstruction.py`;
group averaging: `fit_equivariant_decoder` in `experiments/planar/orbit_merging.py`.

## Variables and starting point

Let x in R^n concatenate two source features at a corresponding spatial site.
The target has k coordinates. U0 in R^(n x k) copies each cluster value to
its members; M0=U0^dagger in R^(k x n) takes exact cluster means.
M0 U0=I_k and P0=U0 M0 is the orthogonal projector onto cluster-constant vectors.
The official unfitted scalar ZipIt map retains its normalization epsilon;
M0 here denotes the exact regression anchor, not that epsilon-perturbed map.

Define y=M0 x and r=x-U0 y=(I-P0)x. Fit the information discarded by
cluster copying from the retained cluster means:

    min_D E ||r-D y||_2^2 + lambda ||D||_F^2.

Equivalently, with U=U0+D:

    min_U E ||x-U M0 x||_2^2 + lambda ||U-U0||_F^2.

This is ordinary multivariate ridge regression with a prior centered at U0.
The choice of its predictor y and its anchor is a modeling decision; the
closed form is forced once this objective is chosen.

## Normal equations

Write Q=E[xx^T], G=E[yy^T]=M0 Q M0^T and
C=E[r y^T]=(I-P0)Q M0^T. Expanding the objective gives

    constant - 2 tr(D C^T) + tr(D G D^T) + lambda tr(D D^T).

Its gradient is 2[D(G+lambda I)-C]. Since lambda>0, the unique minimizer is

    D=C(G+lambda I)^(-1)
     =(I-U0 M0) Q M0^T (M0 Q M0^T+lambda I)^(-1).

The code uses a linear solve, not an explicit matrix inverse. The current
choice is lambda=max(1e-4 tr(G)/k, 1e-12). Scaling by average predictor energy
makes the ridge relative to activation scale (except when the floor is active).
The value 1e-4 is a fixed design choice supported by ablations, not a theorem.
Raw second moments include nonzero activation means because the objective
has no fitted intercept. Centering would define a different objective.

## Why change the encoder afterwards?

After U=U0+D is fixed, for each x solve min_z ||x-Uz||^2. The least-squares
code is z=U^dagger x; therefore the final encoder is M=U^dagger.
This is a second optimization step. It is not a claimed joint global optimum
over all rank-k encoder/decoder pairs or all nonlinear merged networks.

M0 D=0 follows from M0(I-P0)=0. Hence M0 U=I, so U retains full column rank
and the coordinate labels remain anchored to the cluster means. Consequently
M U=I as well, but U M is a rank-k projection, not I_n.

Keeping U0 fixed and only optimizing the encoder cannot improve its subspace:
U0^dagger x already gives its pointwise best reconstruction. Fitting U allows
the reconstructed subspace to change while keeping its dimension and action.

Since D=0 is feasible, optimal residual regression satisfies
E||x-U M0 x||^2 <= E||x-U0 M0 x||^2. The final pseudoinverse further gives

    E||x-U M x||^2 <= E||x-U M0 x||^2 <= E||x-U0 M0 x||^2.

The same inequality holds for the original calibration moment before group
averaging. Each residual operator B in {I-U M, I-U M0, I-U0 M0} commutes
with the orthogonal source action, so ||B R(g)x||^2 = ||R(g) Bx||^2 = ||Bx||^2.
Its raw and symmetrized empirical losses are therefore equal. This conclusion
requires the exact intertwining assumptions and concerns that same calibration
sample; it does not imply held-out generalization or classification improvement
after nonlinear transport. The expanded manuscript proof spells out this step.
The half-strength historical variant uses U0+0.5D; full strength is the default.

## Symmetry and the shape of M

For orthogonal source/target actions Rs(g), Rt(g), legal anchors satisfy
M0 Rs=Rt M0 and U0 Rt=Rs U0. Use

    Qsym = mean_g Rs(g) Qraw Rs(g)^T.

Then Qsym commutes with Rs, G commutes with Rt, and C Rt=Rs C.
Thus D Rt=Rs D, U Rt=Rs U and M Rs=Rt M. The last statement follows from
orthogonal equivariance of the Moore-Penrose pseudoinverse. Isotropic ridge
preserves these relations; arbitrary coordinate-dependent penalties need not.

For canonical C4 regular fields, every target/source field block of M has form

    [a b c d]
    [d a b c]
    [c d a b]
    [b c d a].

Each block is a real linear combination of cyclic permutation matrices;
it need not itself be a permutation or a single shifted diagonal. Coefficients
may be signed, and many source fields may contribute to one target field.
For a noncommutative regular group, rows are group-index permutations determined
by g^(-1)h, not ordinary cyclic shifts. Other representations require their
own intertwiner structure. This block assertion is specific to regular bases.

The plotting script `scripts/visualize_regular_map.py` audits every saved M/U
block in the selected canonical C4 run without changing or refitting maps.

## What can be said about provenance

Git first introduces `fit_equivariant_decoder` in commit 2d60de2
(2026-11-04), with the objective and argument in `docs/fitted-equivariant-maps.md`.
Commit 888e07b subsequently extracts the shared solver into common/reconstruction.py.
The introduction examined here does not attribute the formula to a paper.
This documents repository history; it does not establish independent invention
or rule out an earlier equivalent construction. The original conversation
leading to the proposal is not reconstructed from the commit.

Relevant established work:

- Jin et al., RegMean, *Dataless Knowledge Fusion by Merging Weights of Language
  Models*, https://arxiv.org/abs/2212.09849. Section 3.2 derives merged layer
  weights by least squares against source layer outputs. Our unknown is an
  anchored feature decoder followed by its pseudoinverse, so its objective
  is different; activation-moment regression for merging is established prior art.
- Jordan et al., *REPAIR: REnormalizing Permuted Activations for Interpolation
  Repair*, https://arxiv.org/abs/2211.08403. Repairs activation statistics after
  alignment/interpolation; relevant to normalization repair, not evidence for
  the origin of this decoder formula.
- Nguyen et al., *RegMean++*, https://arxiv.org/abs/2508.03121. Incorporates
  features from preceding merged layers. Relevant to the limitation that our
  fits use natural-source activations rather than the propagated merged stream.

Do not claim that ridge regression, pseudoinverse encoding, or regression-based
model merging is new. Any novelty claim for their symmetry-compatible anchored
combination requires a broader related-work comparison and empirical controls.

## Additional prior-art audit — 2026-11-21

The provenance check confirmed the introduction commit 2d60de2 (4 November)
and shared-solver extraction 888e07b (5 November). This records when the code
entered this repository, not independent invention or priority. No copied-source
attribution appears in the introducing function; that absence is not proof of
independent origin. A targeted literature check found further relevant work:

- Kinderman et al., *Foldable SuperNets* (FS-Merge),
  https://arxiv.org/html/2410.01483v2. Local/global reconstruction objectives
  optimize merge/unmerge matrices with frozen source weights and then fold the
  resulting operations. Thus learning M/U through feature reconstruction is
  established prior art, including distinct model initializations.
- Nasery et al., *PLeaS — Merging Models with Permutations and Least Squares*,
  https://arxiv.org/html/2407.02447v2. Combines partial feature alignment with
  layer-wise least-squares fitting of merged weights. Alignment followed by
  regression is not a new general idea.
- Li et al., *Bayesian Model Merging*,
  https://arxiv.org/html/2605.12843v1. Uses activation regression with an
  anchor-centered prior and a closed-form weight-update estimator. Even
  anchor-regularized regression already appears in model-merging literature;
  their anchor is a model/task-vector anchor, whereas ours is the cluster-copy
  feature decoder.

The candidate contribution is narrower: start from group-closed mean/copy maps,
fit the residual decoder from frozen cluster means using group-averaged moments,
set M=pinv(U), and establish preservation of the assigned output action and
full-column-rank decoder before transporting the residual network. The ridge
normal equations, pseudoinverse encoding and group averaging are standard
mathematical ingredients. This targeted check did not establish whether the
exact combination has appeared previously. Do not claim a novel regression
solver or first reconstruction-based merging method.

Suitable descriptive wording (without a priority claim): "We augment equivariant
feature matching with a closed-form, cluster-anchored reconstruction step that
preserves the assigned group action." Cite ZipIt and the reconstruction/regression
merging predecessors explicitly. The fitted method is calibration-based and
requires no gradient fine-tuning; it is not data-free or optimization-free.

FS-Merge additionally reports initializing its M/U maps from ZipIt and then
optimizing them (Appendix E.1). Consequently, even "refining ZipIt maps through
reconstruction" needs attribution; the candidate distinction is the particular
closed-form, fixed-action equivariant construction, not that broad recipe.

Bibliography update (21 November): arXiv:2605.12843 is now titled *ReForge:
Refining Merged Models with Anchor-Regularized Regression* (v3, October 2026).
The earlier Bayesian Model Merging entry above describes the v1 consulted in
the provenance audit; the manuscript cites the current title and version.
