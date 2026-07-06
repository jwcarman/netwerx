# Netwerx redesign: a neural network as a chain of differentiable tensor functions

- **Date:** 2026-07-06
- **Status:** Draft v4 (implementation-ready; two Fable 5 review rounds folded in)
- **Author:** James Carman (with Claude)

> **History.** v2 resolved internal inconsistencies from a Fable 5 review (unified
> gradient routing, chain-level `freeze()`, `TensorFactory` seam, exhaustive
> primitive SPI, combinators + RNN-as-one-link, batch-first as a semantic
> migration). v3 ruled on four forks (weight decay in optimizer; keep sub-batch
> parallelism; optimizer step index; fused softmax+CE loss) and generalized dropout
> elision into peephole lowering. **v4** closes the correctness gaps a second Fable
> review found in those four decisions: `freeze(loss)` supplies the output
> activation (§4.8); the lowering IR is now introspectable nodes with a single drop
> mechanism (§4.8); the sub-batch fold is a size-weighted mean and the BatchNorm
> caveat is split into race + per-shard-statistics (§4.6); weight decay skips
> biases/BN params and **L1/elastic-net is kept as a loss-level penalty** (§4.4);
> `scatter` added (§4.2); the multi-input combinator claim is narrowed (§4.5).

---

## 1. Motivating thesis

A neural network is *merely a chain of differentiable functions* that support a
forward pass and backpropagation for training. At inference time we lock in the
weights and the same chain becomes a plain function from input to output. Each
function in the chain is a **link**.

Netwerx already has this shape — `LayerTrainer.forwardPass` returns a
`LayerBackprop` that holds activations and exposes
`apply(outputGradient) → (inputGradient, weightUpdates)`, which is exactly
forward + reverse-mode. This redesign makes that shape the **explicit, central
abstraction** and generalizes the data type from a 2-D `Matrix` to an N-D
`Tensor`, so convolutional and recurrent layers fit the same contract.

Every fork was decided by asking: **which option most faithfully represents the
mathematics and established conventions of the domain?**

---

## 2. Guiding principles

1. **Fidelity to the math.** The chain rule operates per function; each link only
   needs its own local Jacobian. The abstraction mirrors that.
2. **Conceptual simplicity over cleverness.** One `Tensor` type, one
   `DifferentiableFunction` contract. "No magic, no black boxes."
3. **Keep the acceleration roadmap open.** Every op is a whole-tensor kernel so
   native/GPU backends can be adapted later. The **primitive vocabulary is the
   backend SPI** (§4.2).
4. **YAGNI.** Build what the current scope needs; leave documented extension points
   (fused kernels, quantization) unbuilt until called for.

---

## 3. Locked design decisions (summary)

| # | Fork | Decision |
|---|------|----------|
| 1 | Granularity | **Layer-as-function**: each link hand-derives its own backward (no autograd tape). |
| 2 | Tensor vs Matrix | **Tensor fully replaces Matrix** (N-D). EJML demoted to a backend. |
| 3 | Backend binding | **CRTP self-type** `Tensor<T extends Tensor<T>>`; backends are concrete subtypes. |
| 4 | Unification level | **A** — activations are first-class links; loss is a *separate* trainer-held functional. |
| 5 | Parameters | **First-class `Parameter`**; strict model / autodiff / optimization split. |
| 6 | Shape contract | **Arbitrary-rank N-D, row-major, batch-first (axis 0).** |
| 7 | Op surface | **Thin primitive vocabulary (33 ops); no scalar element-visitors on the hot path.** |
| 8 | Inference vs training | **Split-as-lowering**: `freeze(loss)` → introspectable IR → peephole → `InferenceModel`. |
| 9 | Regularization | **L2 = decoupled weight decay in the optimizer** (skips biases/BN params); **L1/elastic-net = loss-level penalty** on the objective. |
| 10 | Sub-batch parallelism | **Kept** — gradients merged by **size-weighted mean**; BatchNorm stats are per-shard (§4.6). |
| 11 | Optimizer clock | **`step(int stepIndex, Parameter<T>, T)`** — drives LR schedules. |
| 12 | Softmax + cross-entropy | **Fused into a loss**; training chain ends at logits; `freeze(loss)` appends the loss's output activation. |

---

## 4. Core abstractions

### 4.1 `Tensor<T extends Tensor<T>>` and `TensorFactory<T>`

- **Arbitrary rank N-D.** `shape` is an `int[]`; storage is a row-major flat
  backing array plus strides. A matrix is rank-2, a vector rank-1, a scalar
  rank-0. No rank cap (Conv3D, multi-head attention need rank ≥ 5).
- **Batch-first (axis 0).** Axes `1…k` are the per-sample shape. This flips the
  current *columns-are-samples* convention (see §6) but matches every
  conv/RNN/attention reference (NCHW, `(batch, time, features)`).
- **CRTP self-type** preserved from `Matrix<M extends Matrix<M>>`: operations
  return the concrete backend type, backends cannot be mixed at compile time. Rank
  is runtime data (`shape`), so one type parameter suffices regardless of rank.

**Creation seam** — successor to `MatrixFactory<M>`; a backend-agnostic `Affine`
cannot conjure a concrete `T`:

```java
interface TensorFactory<T extends Tensor<T>> {
    T zeros(int... shape);
    T filled(double value, int... shape);
    T of(int[] shape, double[] rowMajorData);
    T random(Distribution dist, long seed, int... shape);  // bulk RNG, not scalar map
    T iota(int length);                                     // 0..length-1, for one-hot / masks
}
```

### 4.2 The primitive op vocabulary (this list *is* the backend SPI)

A **small, closed, bulk-kernel** set. The current `Matrix.map((r,c,v) -> …)` /
`valueAt` scalar pattern is **banned from the hot path** (fine for tests/debug):
scalar visitors defeat native BLAS (can't dispatch a per-element lambda) and GPU
(round-trips per element). A backend implementing all of the following is fully
functional — conv, RNN, and norm included.

**Elementwise, binary (with NumPy broadcasting):**
1. `add` 2. `sub` 3. `mul` 4. `div` 5. `maximum` 6. `minimum`
7. `greater` / `greaterEqual` / `equal` (→ 0/1 mask) 8. `where(cond, a, b)`

**Elementwise, unary:**
9. `neg` 10. `exp` 11. `log` 12. `sqrt` 13. `pow(scalar)` 14. `abs`
15. `reciprocal` 16. `addScalar` / `mulScalar`

**Axis reductions (`axis`, `keepDims`):**
17. `sum` 18. `mean` 19. `max` 20. `argmax` 21. `variance`
(`min` = `neg∘max∘neg`; composable, not primitive.)

**Contraction:**
22. `matmul` — batched, broadcasting over leading axes; **rank ≥ 2 required**
    (no NumPy rank-1 auto-promotion — see §7 Q4).

**Shape / movement:**
23. `reshape` 24. `permute` 25. `broadcastTo` 26. `slice` 27. `concat`
28. `stack` 29. `pad` (zero-pad — *required* for 'same' conv and conv-backward).

**Structured / indexing:**
30. `gather` / `oneHot` — read values at indices.
33. `scatter` / `scatterAdd` — *write/accumulate* values at indices. Required for
    max-pool backward (route gradient to argmax positions) and embedding backward
    (accumulate into table rows); `gather` alone cannot do either.

**Scalar extraction:**
31. `item()` — rank-0 tensor → `double`.

**Randomness:**
32. `bernoulli(p, seed)` / `uniform(seed)` — bulk RNG (dropout masks).

**All NN ops are compositions of these** — a mathematical fact, not a shortcut:
softmax = `exp → sum(axis) → div` (max-subtract for stability); ReLU =
`maximum(0)`, derivative `greater(0)`; convolution = `pad → im2col → matmul →
reshape`, where `im2col` is itself `slice`/`stack`/`reshape` (or `gather`);
LayerNorm/BatchNorm = `mean`/`variance` + broadcast scale/shift. `tanh`/`sigmoid`
are composed from `exp`/`reciprocal` (numerically weaker than a native kernel —
acceptable for the reference backend; a fused backend may provide native versions).

**Fused high-level kernels** (cuDNN conv, fused softmax/attention, native `tanh`)
are a **future optional capability SPI** — a backend may advertise them and the
composition delegates when present. Not designed now (YAGNI).

### 4.3 `DifferentiableFunction<T>` and the pure backward result

```java
interface DifferentiableFunction<T extends Tensor<T>> {
    Pass<T> forward(T input, Mode mode);   // training: forward + captured state
    List<Parameter<T>> parameters();       // empty for ReLU/Softmax; {W,b} for Affine
    InferenceNode<T> lower();              // per-link lowering to an IR node (§4.8)
}

interface Pass<T extends Tensor<T>> {      // an autodiff "tape node"
    T output();                            // the activations
    BackwardResult<T> backward(T outputGradient);
}

record BackwardResult<T extends Tensor<T>>(
    T inputGradient,                       // dL/d(input)
    Map<Parameter<T>, T> parameterGradients // keyed by Parameter identity
) {}

enum Mode { TRAIN, EVAL }
```

- **Backward is pure** — it *returns* gradients, it does not mutate a shared
  `.grad` slot. Direct descendant of today's `LayerBackpropResult`; required to keep
  concurrent sub-batch training (§4.6) a race-free fold. See §7 Q2.
- `parameterGradients` is keyed by **`Parameter` reference identity** — use
  `IdentityHashMap`; **`Parameter` must not override `equals`/`hashCode`.**
- `forward` captures per-pass state in the returned `Pass` closure (as today's
  `Backprop` inner class captures `aPrev, z, a`): the *function* is reusable, the
  *pass* holds state.
- **`Pass` lifecycle contract:** one `forward` → at most one `backward`; state may
  be released afterward. Retention bugs are contract violations.

### 4.4 `Parameter<T>`, buffers, and regularization

A trainable tensor, its gradient, and its optimizer state are one entity but three
*concerns*, kept from leaking:

- **`Parameter<T>`** — the trainable value; identity persists across steps.
  *(the model)*
- **`BackwardResult.parameterGradients`** — gradients bound to parameters by
  identity. *(autodiff)*
- **`Optimizer`** — holds per-parameter state (momentum/Adam buffers) keyed by
  identity; applies the update rule. *(optimization)*

A flat `parameters()` collection *is* the textbook `θ`.

**Regularization has two homes, by kind (decision #9):**

- **L2 = decoupled weight decay in the optimizer** (AdamW-style): `θ ← θ − η(∇ + λθ)`
  applied *inside* the optimizer step, not folded into the layer's backward — so
  every link's `backward` stays a pure Jacobian product. **Decay skips biases and
  BatchNorm γ/β** (decaying them measurably hurts). Each `Parameter` therefore
  carries a `decayable` flag (true for weight matrices, false for biases / norm
  params); the optimizer applies weight decay only to decayable parameters.
- **L1 / elastic-net = a loss-level penalty on the objective.** A penalty term
  `λ‖W‖₁` is part of the objective `J = L(ŷ,y) + Σ penalty(θ)`, not the optimizer.
  An optional `Regularizer<T>` contributes `penalty(p)` (for the reported objective)
  and `gradient(p)` (e.g. `λ·sign(W)` for L1), which the trainer **adds into each
  parameter's accumulated gradient before the optimizer step**. This preserves the
  current library's L1/elastic-net capability in its mathematically proper place.

**Buffers — a named third state category.** BatchNorm's running mean/variance are
neither `Parameter`s (not gradient-updated) nor per-pass `Pass` state. They are
**non-trainable buffers** owned by the function, read by `freeze()`, copied by the
snapshotter, and updated (carefully) under concurrent TRAIN (§4.6).

**Tensors are immutable values; `Parameter`s and buffers hold replaceable
references** — snapshots copy the references, not the data.

### 4.5 The chain, combinators, and recurrence

The feed-forward network is `List<DifferentiableFunction<T>>` — literally
`f = f_L ∘ … ∘ f_1` — and a prediction is a `reduce`, as `DefaultNeuralNetwork`
does today. Activations are peer links: `[Affine, ReLU, Affine]`.

**The flat list is the degenerate case.** `DifferentiableFunction` *composes*, so
single-input combinators are themselves links:

- `Sequential<T>` — the list-reduce, as a link.
- `Residual<T>(inner)` — `x + inner(x)`; backward sums the two paths' gradients.

**Multi-input combinators need a contract extension (deferred).** `forward(T input,
Mode)` is **unary**. Genuine multi-input topologies — attention (Q, K, V), encoder-
decoder cross-attention — need more than one input tensor, which this contract does
not express. They are **out of current scope**; when needed they require a
tuple/`Tensor[]`-input variant of the function contract. Single-input branching
(Residual) works today; the doc no longer claims multi-input does.

**Recurrence is one link.** An RNN/LSTM is a *single* `DifferentiableFunction`
consuming `(batch, time, features)`, looping over time internally and hand-deriving
BPTT inside its own `backward`. Its `Pass` retains all `T` timestep activations
(O(T) memory — §7 Q1). The recurrence lives *inside* a link, not in the chain
topology.

### 4.6 Loss, the objective, the sweep, and gradient normalization

The loss is a differentiable functional held by the trainer, not a link. It also
declares the **output activation** its predictions imply, so `freeze()` can restore
it (§4.8):

```java
interface LossFunction<T extends Tensor<T>> {
    double value(T prediction, T target);              // data loss (mean over batch)
    T gradient(T prediction, T target);                // dL/d(prediction), batch-normalized
    Optional<InferenceActivation<T>> outputActivation(); // softmax / sigmoid / none
}
```

**Softmax + cross-entropy is fused (decision #12).** `SoftmaxCrossEntropy` takes
*logits* + target, does the stable combined computation, returns the clean gradient
`ŷ − y`, and reports `outputActivation() = softmax`. The training chain ends at
logits; `freeze()` appends the softmax. `BinaryCrossEntropy` → sigmoid;
`MeanSquaredError` → `Optional.empty()` (regression appends nothing).

**Gradient-normalization convention (fixes today's smearing).**

> **The loss uses mean reduction over the batch and the seed gradient carries all
> normalization. Every link's `backward` is a pure Jacobian–vector product with no
> `/m` anywhere.**

**Sub-batch parallelism is kept (decision #10), and the merge is a size-weighted
mean.** Each sub-batch's `loss.gradient` normalizes by *its own* size `m_sub`, not
the mini-batch `M`. Plain-summing per-sub-batch gradients is therefore wrong for
unequal shards. The merge must reconstruct the true mini-batch mean — a
**size-weighted average**, exactly what today's `TrainingResult.aggregate` does
(`scaled(batchSize)` then `scaled(1/totalBatchSize)`):

```
gradient(p) = ( Σ_sub  m_sub · gradient_sub(p) ) / Σ_sub m_sub
```

**BatchNorm under parallelism — two distinct issues, not one:**
1. **Buffer-write race** — concurrent TRAIN forwards updating running mean/variance
   must serialize that update (or use an atomic accumulator).
2. **Per-shard statistics change the forward math** — in TRAIN, BN normalizes by
   the *current batch's* stats; under sharding each sub-batch normalizes by its
   *own* shard's mean/variance, altering both the forward output and the gradients
   (the SyncBatchNorm problem — not merely a running-stat estimate). **Decision:**
   accept per-shard batch statistics as the defined semantics (documented), or a BN
   link may opt to force single-shard execution. This is a real semantic choice, not
   "approximate stats."

**Per mini-batch (sweep):**
1. **Forward** each sub-batch in `TRAIN` mode (in parallel), retaining `Pass`es.
2. **Seed** — `g = loss.gradient(logits_sub, y_sub)`.
3. **Backward** — walk `Pass`es in reverse per sub-batch.
4. **Merge** — size-weighted mean of `parameterGradients` across sub-batches; then
   add each `Regularizer.gradient(p)` (L1/elastic-net) into the parameter's gradient.
5. **Step** — for each `Parameter`, `optimizer.step(stepIndex, parameter, gradient)`
   (optimizer applies L2 weight decay to decayable params here).

**Optimizer clock (decision #11):** `Optimizer.step(int stepIndex, Parameter<T>, T
gradient)`; the step index drives `LearningRateProvider`.

**Global gradient-norm clipping** (if added) is a **trainer-level pre-step
transform** — the trainer holds the full merged `Map<Parameter,T>` and can scale by
a global norm before the per-parameter step loop. It is deliberately *not* an
optimizer concern (the optimizer sees one parameter at a time).

**Validation** runs the same forward in `EVAL` mode (dropout off, BN on running
stats), computes the loss, and does **no** backward.

### 4.7 Mode-dependent functions

Genuinely *different functions* at train vs. inference — why `Mode` is a
first-class `forward` input:

- **Dropout** — `TRAIN`: rescaled Bernoulli mask (`bernoulli`). `EVAL`: identity.
- **BatchNorm** — `TRAIN`: normalize by batch stats, update running buffers.
  `EVAL`: normalize by running buffers.

Stateless links (Affine, ReLU, Conv, Softmax) ignore `Mode`.

### 4.8 `freeze(loss)` — chain-level lowering via an introspectable IR

Inference is the long tail: a model trains once and serves indefinitely, often in
leaner environments. It gets a minimal deployed type, **produced by lowering** the
trained chain — not a hand-maintained parallel hierarchy.

**The lowering IR is a set of concrete, introspectable nodes** (a compiler IR, not
opaque closures) — so peephole passes can *read* weights out of adjacent nodes:

```java
interface InferenceModel<T extends Tensor<T>> { T predict(T input); }

sealed interface InferenceNode<T extends Tensor<T>> {
    T apply(T input);                                  // every node can run
    // permits AffineInference, IdentityInference, ActivationInference, ConvInference, …
}
record AffineInference<T extends Tensor<T>>(T weights, T bias)   // W,b readable → fusible
        implements InferenceNode<T> { public T apply(T x){ /* x·Wᵀ + b */ } }
record IdentityInference<T extends Tensor<T>>()
        implements InferenceNode<T> { public T apply(T x){ return x; } }
```

`freeze` takes the **loss** (for the output activation) and runs two phases:

```java
InferenceModel<T> freeze(LossFunction<T> loss);
```

**Phase 1 — per-link lowering.** Each link's `lower()` returns a concrete
`InferenceNode`. Dropout(EVAL) and linear activations lower to `IdentityInference`;
BatchNorm(EVAL) lowers to `AffineInference` (scale+shift by frozen buffers); Affine
lowers to `AffineInference`. **Everything lowers to a real node — there is one
removal mechanism (phase-2 peephole), not two.**

**Phase 2 — peephole passes** over the node list — the same technique an optimizing
compiler runs over its IR, each provably behavior-preserving:

| Peephole pass | Matches | Why it's safe |
|---|---|---|
| **Dead-node elimination** — drop the node | `IdentityInference` (from dropout, linear activation) | `g ∘ id = g` |
| **Affine fusion** — read `W,b` of both, emit one | adjacent `AffineInference` (incl. BN-lowered) | affine ∘ affine = affine |
| **Output-activation append** — append the loss's activation | `loss.outputActivation()` present | matches training's fused output |

**Dropping needs *identity*; folding needs *closure*.** Dropout → `IdentityInference`
→ eliminated. BatchNorm → `AffineInference` → *fused into* the neighboring affine.
The output-activation append is what makes the logits-training chain produce
probabilities at inference (softmax for `SoftmaxCrossEntropy`, sigmoid for
`BinaryCrossEntropy`, nothing for `MeanSquaredError`) — the chain alone can't know
which, so the **loss supplies it**.

Result: a strictly shorter, branch-free `InferenceModel` with no `parameters()`,
`Pass`, `Mode`, or gradients — trivial to serialize and deploy in a slim module free
of optimizers, losses, and autodiff (cf. TorchScript, SavedModel, ONNX). Weight
pre-layout, constant folding, and optional int8 quantization are further phase-2
passes over the same IR.

**Correctness law (mandated test):** for all `x`,
```
frozen.predict(x) ≈ loss.outputActivation()
                        .map(a -> a.apply(chain.forward(x, EVAL).output()))
                        .orElse(chain.forward(x, EVAL).output())
```
within tolerance. Every peephole pass must preserve this invariant.

---

## 5. Backend & hardware-acceleration strategy

The CRTP seam makes each library a concrete `implements Tensor<XxxTensor>` no
function/optimizer/loss ever sees. **Default: plain-Java/EJML** (no incubator or
native friction). Optional accelerated backends later, as separate modules — **Java
Vector API** (SIMD; still `jdk.incubator.vector`, opt-in), **DJL `NDArray`**
(lowest-effort GPU: CUDA/MPS/CPU), **Project Babylon/HAT** (pure-Java→GPU). The
single design-relevant fact: **the §4.2 primitive vocabulary is the SPI.**

---

## 6. Relationship to existing netwerx code (migration map)

| Today | Redesign |
|-------|----------|
| `Matrix<M extends Matrix<M>>` (2-D, columns = samples) | `Tensor<T extends Tensor<T>>` (N-D, batch-first) |
| `MatrixFactory<M>` | `TensorFactory<T>` (§4.1) |
| `Matrix.map(...)`, `valueAt` scalar API | primitive bulk-kernel ops; scalars test/debug only |
| `LayerTrainer<M>` (holds weights + optimizers, mutates) | `DifferentiableFunction<T>` (holds `Parameter`s + buffers; optimizer external) |
| `LayerBackprop` / `LayerBackpropResult` | `Pass<T>` / `BackwardResult<T>` |
| `LayerUpdate<M>` named bag (`"dW"`, `"db"`) | `Map<Parameter<T>, T>` keyed by identity |
| `Layer<M>` (inference `apply`) | `InferenceModel<T>` via `freeze(loss)` over an introspectable IR |
| `DefaultNeuralNetwork` (`reduce` over `Layer`s) | `InferenceModel<T>` (same `reduce`) |
| `TrainingResult.aggregate` (size-weighted) | preserved as the §4.6 size-weighted gradient merge |
| activation as a field of `DenseLayer` | activation as a first-class link |
| `RegularizationFunction` (L1/L2/elastic in `dW`) | L2 → optimizer weight decay; L1/elastic → loss-level `Regularizer` (§4.4) |
| `Optimizer.optimize(int epoch, …)` | `Optimizer.step(int stepIndex, Parameter, T)` |
| `Softmax` link + separate CE, all-ones derivative hack | `SoftmaxCrossEntropy` fused loss; chain ends at logits |
| EJML backend baked in | EJML = one backend behind the `Tensor` seam |

**Batch-first is a semantic axis-flip, not a `<M>→<T>` rename.** Every carried-over
component encodes columns-are-samples (`binaryClassifierLabels`, `columnShuffle`,
`DenseLayer.apply`'s `W·x + b`). Batch-first inverts the sample axis; dense math
becomes `x·Wᵀ + b` with row-broadcast bias. **Migration plan:** port each component,
then run a **parity test** — old column-major vs new row-major on fixed seeds —
before deleting the old path. Optimizers, parameter initializers (now N-D
fan-in/fan-out), scoring, stopping advisors, normalization, and listeners carry over
under this discipline.

---

## 7. Open questions — resolved

1. **Pass retention / checkpointing.** Full retention, **no checkpointing** — YAGNI
   for a learning library, and checkpointing would hide the mechanism it teaches.
   Formalized via the `Pass` lifecycle contract (§4.3). Caveat: an RNN link's `Pass`
   holds O(T) activations.
2. **Gradient routing.** **`Map<Parameter,T>` returned from `backward`**, not a
   mutable `.grad` slot: keeps concurrent sub-batch training a race-free fold; avoids
   the `zero_grad()` footgun; makes gradient-checking trivial (§4.3).
3. **BN running stats.** Explicit non-trainable **buffers** (§4.4) — a third state
   category. Read by `freeze()`, copied by the snapshotter, updated under concurrent
   TRAIN with the two caveats in §4.6.
4. **Batched matmul.** NumPy broadcast-over-leading-axes, **minus rank-1
   auto-promotion** — require rank ≥ 2 (§4.2 op 22).
5. **Shape validation.** **Always on** — integer comparisons beside O(n³) matmuls
   cost nothing; a toggle creates heisenbugs. Invest in error messages. A separate
   *value*-level NaN/Inf debug flag is the only defensible toggle.

---

## 8. Non-goals / deferred (YAGNI)

- No fine-grained autograd tape — backward is hand-derived per link.
- No fused-kernel SPI yet — thin primitive core only; extension point documented.
- No quantization implementation yet — `freeze()` leaves the phase-2 hook.
- No multi-input combinators yet — attention / encoder-decoder need a tuple-input
  contract variant (§4.5), added when explicitly scoped.
- No new layer types beyond what a spec calls for — Conv/RNN validate the contract
  when scoped.

---

## 9. Worked example (illustrative pseudocode)

```java
TensorFactory<T> tf = ...;                     // backend chosen here, once

// Training chain ENDS AT LOGITS — softmax is fused into the loss (§4.6)
var chain = new Sequential<>(List.of(
    new Affine<>(tf, 784, 128),                // W(128,784) decayable, b(128) not
    new ReLU<>(),
    new Dropout<>(tf, 0.5),
    new Affine<>(tf, 128, 10)                  // logits
));
var loss = new SoftmaxCrossEntropy<T>();       // gradient = ŷ − y; outputActivation = softmax
var reg  = Regularizers.l1(1e-5);              // optional L1 penalty on the objective (§4.4)
var optimizer = Optimizers.adamW(0.001);       // L2 decoupled weight decay, skips non-decayable

// One training step over parallel sub-batches
Map<Parameter<T>, T> merged = trainSubBatchesInParallel(chain, loss, input, target); // size-weighted mean
chain.parameters().forEach(p -> merged.merge(p, reg.gradient(p), Tensor::add));      // add L1 grad
int step = ...;
merged.forEach((p, g) -> optimizer.step(step, p, g));                                // AdamW decay here

// Validation pass (early stopping): EVAL mode, no backward
double valLoss = loss.value(chain.forward(valInput, Mode.EVAL).output(), valTarget);

// Freeze for deployment: dropout dropped, BN folded, softmax appended (§4.8)
InferenceModel<T> model = chain.freeze(loss);  // loss supplies the output activation
T probabilities = model.predict(x);            // (batch, 10), sums to 1 per row
// Law: model.predict(x) ≈ softmax(chain.forward(x, EVAL).output())
```
