# Exact coordinate changes for the QM9 Platonic Transformer pilot

This note derives a **sufficient, implementable family of reversible coordinate
changes**, within the field permutations/group shifts used by our merger. It is
not a classification of every possible invertible symmetry, accidental parameter
degeneracy, or continuous basis change. These changes preserve the function of
one checkpoint. Averaging two aligned checkpoints is a separate, lossy operation.

Scope: pinned upstream `fd4b2c86e3d00d8f80dfbb67f8c600dbcf793f22` and
`configs/qm9/pilot.yaml`. Scalar-only QM9 alpha prediction; octahedral rotations
G of order 24; residual features `[atom, g, c]` with C=16; four blocks; two
independent attention heads per frame, each of width D=8; four rotary pairs per
head; FFN hidden width 64 per frame. The configured `num_heads=48` counts the
24 frame copies of those two heads. Dropout, stochastic depth, LayerScale,
Q/K normalization, EMA, and separate value RoPE are disabled. APE and RoPE
frequencies are learned. Keys before RoPE are fixed to ones (`use_key=false`).
The result concerns eval-mode predictions; it does not transform optimizer state
or establish identical future SGD trajectories.

## 1. Conventions and linear-layer closure

Let Q_g be the 3x3 matrix of g. The physical group action on a scalar field is
left translation, `(L_a x)(g,c)=x(a^-1 g,c)`. Our coordinate maps are

    (S x)(g,c) = x(g q_c, pi(c)),

where pi is a field permutation and q_c is one group element per output field.
All these maps are orthogonal permutations and commute with L_a. No spatial
positions or atom indices are changed by S.

In native `PlatonicLinear`, the expanded weight block at output frame h and
input frame g is `K[g^-1 h,o,i]`. To implement

    W' = S_out W S_in^-1,

write `(pi_in,q_in)` and `(pi_out,q_out)` for the maps. Direct substitution gives

    K'[r,o,i] = K[q_in[i]^-1 r q_out[o], pi_out(o), pi_in(i)],
    b'[o]    = b[pi_out(o)].

Indeed the old input frame is `g q_in[i]` and the old output frame is
`h q_out[o]`, so their relative coordinate is
`q_in[i]^-1 (g^-1 h) q_out[o]`. This proves closure inside the native kernel
parameterization. Multiplication order is essential for this noncommutative
24-element group. Group tables/buffers are not relabelled.

## 2. LayerNorm restricts the residual stream

The implementation normalizes C channels separately at each frame g:

    N(x)(g,:) = gamma * LN(x(g,:)) + beta.

A shared frame shift q and any channel permutation pi satisfy

    N'(S x) = S N(x),
    gamma'[c] = gamma[pi(c)],  beta'[c] = beta[pi(c)],
    (S x)(g,c) = x(g q, pi(c)).

Proof: the input to each normalization is exactly the old C-vector at gq with
its entries permuted; its mean and variance are unchanged. Epsilon is unchanged.

Field-dependent q_c generally fail: the mean would become
`sum_c x(g q_c, pi(c))/C`, mixing different old frames, instead of a permuted
old normalization group. Reindexing gamma and beta cannot repair those input-
dependent statistics for all x. Within this monomial family, generic LN therefore
requires a common q across the normalized fields. Special weights/inputs can
have extra accidental symmetries; the adapter must not rely on them.

## 3. Residual additions tie the stream across blocks

For a retained identity skip, `x_out=x_in+f(x_in)`, preservation of the skip as
identity requires `S_out=S_in=S`. Then `f'=S f S^-1` gives the same block in new
coordinates. We use one residual S through all four blocks, both sublayers in
each block, and the input to the readout. Internal branch maps can differ from S.

## 4. Absolute positional encoding further restricts S

APE adds, at each frame g, the vector

    A(g,p) = [cos(p^T Q_g nu_j)]_j concatenated with
             [sin(p^T Q_g nu_j)]_j.

It is added directly into the residual stream, with no following learned APE
projection to absorb arbitrary channel permutations. A sufficient residual map is

    pi = diag(tau,tau),       nu'_j = Q_q nu_tau(j),

where tau permutes the eight frequency indices, identically in the cosine and
sine halves. Then `A'(g,p)=S A(g,p)` because `Q_g Q_q=Q_gq`.
The input embedding uses `W_embed'=S W_embed`, with the physical scalar input
coordinates unchanged. Its native kernel is updated by section 1.

For generic distinct nonzero frequencies, an arbitrary permutation that splits
these cosine/sine correspondences is not implementable by merely changing the
base frequencies. In particular, cos and sin cannot simply be interchanged:
there is no trainable additive phase parameter in this APE. The family above
is sufficient and excludes such unsupported permutations and sign changes.

Combining LN, skips, and APE gives a usable residual family `G x S_8`, acting
by one shared right shift and a coupled frequency permutation. This is much
smaller than allowing 16 unrelated field shifts. If APE frequencies were held
fixed, allowed changes would have to stabilize them; here we transform the
learned parameters along with the weights.

## 5. FFN hidden coordinates are substantially freer

The FFN is `linear2(GELU(linear1(N(x))))`. There is no normalization between
linear1 and linear2. For any internal map B made from arbitrary permutations
of the 64 hidden fields and independent right shifts for those fields,

    W1' = B W1 S^-1,      b1' = B b1,
    W2' = S W2 B^-1,      b2' = S b2.

GELU commutes with B because B only permutes scalar entries. Both linear layers
remain native PlatonicLinear layers by section 1, so the FFN is exactly S times
its old output when fed S times its old input. Each block can choose its own B.
This is a suitable place for the original field-level gauge search. Replacing B
by a many-to-one merge later preserves the group-compatible linear construction,
but loses this invertible function-preservation argument.

## 6. Attention: heads and rotary pairs must move together

Native attention tensors have shape `[atom,g,a,d]`: a is one of H=2 heads and
d is one of D=8 features. Scores contract d; softmax is over neighboring atoms,
independently for each (g,a). Thus g is a frame/head-batch axis, not the feature
axis contracted by the query-key dot product.

Choose:

- a permutation eta of the two heads;
- one right shift t_a per head;
- a permutation sigma_a of the four rotary pairs in each head;
- an optional swap of the two coordinates in each pair, encoded by
  epsilon_(a,f) in {+1,-1}, with -1 meaning a swap.

Define an orthogonal coordinate permutation T by

    (T z)(g,a,2f+b) = z(g t_a, eta(a), 2 sigma_a(f) + j_(a,f)(b)),

where j(b)=b for epsilon=+1 and j(b)=1-b for epsilon=-1.
The frame shift must be common to the whole head, rather than chosen separately
for each feature: a score sums all D feature products at the same frame/head.
Pair permutations cannot move individual coordinates across unrelated pairs.

RoPE uses angle `theta_(g,a,f)(p)=p^T Q_g omega_(a,f)` and the standard 2x2
rotation R(theta) on each pair. Transform the base frequencies by

    omega'_(a,f) = epsilon_(a,f) Q_t_a omega_(eta(a),sigma_a(f)).

The identity `J R(theta)=R(-theta) J` for a coordinate swap J proves

    RoPE_omega'(T z,p) = T RoPE_omega(z,p).

It also holds for inverse RoPE. Crucially `T ones = ones`, so this respects the
fixed pre-RoPE keys in this pilot. Arbitrary orthogonal changes would not in
general preserve those fixed keys or the rotary-pair parameterization.

Use the SAME T for Q, K, and V in this sufficient family. This respects the
shared Q/K/V RoPE frequencies and the common frame/head labels used by scores
and values. Absorb the maps as

    Wq'   = T Wq S^-1,    Wv'   = T Wv S^-1,
    Wout' = S Wout T^-1,

with biases transformed by their output map. There is no learned Wk here.
After RoPE, pair permutations/swaps preserve each dot product; frame/head
permutations reorder its labels. Softmax commutes with that label reordering.
The weighted sum of V is correspondingly T times the original sum. Inverse
value RoPE also intertwines with T, and Wout returns to residual coordinates S.
This proves the complete attention branch transforms by S.

Changing head labels without the frequencies, changing V's frame labels without
the score labels, or shifting contracted features independently is not covered
and generally changes predictions. Larger V-only or continuous symmetry families
may exist; they are not needed for this first adapter. A head contains HIDDEN
feature fields, so t_a is distinct from the global residual shift q. Projections
absorb the difference. Each attention layer can choose its own T.

## 7. Pooling, readout, and external coordinates

Atom pooling is a linear sum with a scalar normalization; it commutes with the
same coordinate permutation S applied to every atom. Keep avg_num_nodes fixed.
The scalar readout is PlatonicLinear -> GELU -> PlatonicLinear. Its hidden layer
can use an arbitrary independent B, as in section 5. Set the final field map to
identity, so the final group mean returns exactly the original scalar prediction.
A pure right shift of the final scalar field would also disappear under that
mean. Do not relabel target coordinates or change target shift/scale buffers.
Vector outputs, alternate normalizations, nonzero dropout, separate value RoPE,
and other upstream settings require separate derivations.

## 8. Consequences for merging and validation

These formulas provide an explicit reversible alignment adapter for the pilot,
not a proof that merging two trained models preserves MAE. Start with S=identity
if desired: this avoids residual/APE matching while retaining attention head/pair
freedom and all FFN hidden-field shifts. Nontrivial S can be introduced within
the restricted family above.

An exact coordinate change and a symmetry-preserving merge are different
requirements. Averaging native group-convolution kernels and base frequencies
still produces an instance of the same equivariant architecture; it need not be
an exact coordinate transport or preserve source predictions. Conversely, the
exact transports above allow us to align features without damaging a source
function before we perform that lossy averaging.

For an implementable first merger: restrict residual matches to the shared S,
match heads/pairs jointly with their frequencies using T, allow arbitrary
field-level shifts in FFN/readout hidden layers, and preserve the scalar output
meaning. Reversible alignment can be checked on one checkpoint before any
many-to-one clustering or parameter averaging. Compare merged validation MAE
against both endpoints, direct native-parameter averaging, and their prediction
ensemble. Check finite-O invariance separately from arbitrary SO(3) rotations.

Run the executable check with the isolated environment:

```bash
python experiments/qm9/run.py check coordinates
```

It verifies the native kernel transport, combined full-model coordinate changes,
and a counterexample to independent frame shifts through LayerNorm, on synthetic
molecular graphs. Numerical checks support the derivation and implementation;
they do not establish exhaustive maximality or useful merged accuracy. The
training jobs/checkpoints are not modified by this check.

Validation on 2026-10-19 with Python 3.11 / PyTorch 2.6 CPU float32, the full
four-layer pilot architecture, two synthetic molecular graphs, and three random
combined coordinate changes: maximum native linear transport discrepancy
1.91e-6; maximum scalar prediction discrepancy 7.75e-7. The smallest of the
three LayerNorm counterexample discrepancies was 1.54. These absolute errors
refer to raw normalized model outputs for an untrained model, not QM9 MAE.
