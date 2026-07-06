# Milestone 1: Tensor abstraction library — implementation plan

> **For Claude:** Execute one task per loop iteration, in order. Follow the
> **loop-engineering conventions** in
> [`2026-07-06-implementation-roadmap.md`](./2026-07-06-implementation-roadmap.md)
> (TDD, always-green build, one commit per task, objective `mvn test` gate).

**Goal:** Build the N-D `Tensor` abstraction and a dependency-free reference
backend, with the full primitive op vocabulary (design §4.2) and always-on shape
validation — fully tested in isolation, with no neural-network concepts.

**Architecture:** A CRTP interface `Tensor<T extends Tensor<T>>` plus a
`TensorFactory<T>` creation seam (design §4.1). One reference backend,
`NdArrayTensor` (a plain `double[]` flat buffer + `Shape`), implements every op.
The interface and the reference impl **grow together, one op-group per task**, so
the build stays green after each task. EJML is the oracle for `matmul`.

**Tech stack:** Java 23 (preview), JUnit 5 + AssertJ, EJML (test oracle).

**Design refs:** §4.1 (Tensor + TensorFactory), §4.2 (the 33-op SPI), §7 Q4/Q5
(matmul rank ≥ 2, always-on shape validation).

**Package layout:**
- `org.jwcarman.netwerx.tensor` — `Tensor`, `TensorFactory`, `Shape`, `Distribution`
- `org.jwcarman.netwerx.tensor.nd` — `NdArrayTensor`, `NdArrayTensorFactory`
- tests mirror under `src/test/java/...`

**Op-group growth order:** structural core → unary → binary+broadcast →
compare/select → reductions → matmul → shape/movement → indexing → RNG → contract kit.

---

### Task 1: `Shape` value type

Depends on: — Design ref: §4.1, §7 Q4/Q5
**Goal:** A row-major `Shape` (dims + strides + size) with NumPy broadcast
resolution and validation — the pure foundation every op reasons about.

**Files:**
- Create: `src/main/java/org/jwcarman/netwerx/tensor/Shape.java`
- Test: `src/test/java/org/jwcarman/netwerx/tensor/ShapeTest.java`

**Test-first** (`ShapeTest`, `@Nested` by behavior):
- `of(2,3)` → `size()==6`, `rank()==2`, `dimensions()` returns `[2,3]`.
- Row-major `strides()` of `(2,3,4)` == `[12,4,1]`.
- `broadcast(of(3,1), of(1,4))` == `of(3,4)`; `broadcast(of(5), of(3,5))` == `of(3,5)`.
- Incompatible `broadcast(of(3), of(4))` throws `IllegalArgumentException` whose
  message contains both shapes (`"(3)"` and `"(4)"`).
- `flatIndex(int...)` maps coordinates → offset; out-of-range coordinate throws with
  a message naming the axis and bound.

**Implementation:** immutable; `int[] dimensions` (defensively copied),
lazily/eagerly computed `strides`, `long size`. NumPy broadcast rule: right-align
dims; each pair must be equal or one of them `1`; result takes the max. Provide
`toString()` like `(2, 3, 4)` for use in every error message.

**Verify:** `mvn test -Dtest=ShapeTest` → PASS.
**Definition of Done:** suite green; broadcasting + error-message tests pass (the
correctness signal: broadcasting matches NumPy on the tabulated cases).
**Commit:** `feat(tensor): add Shape value type with broadcasting and validation`

---

### Task 2: `Tensor` / `TensorFactory` interfaces + `NdArrayTensor` structural core

Depends on: 1 Design ref: §4.1
**Goal:** The CRTP interfaces (structural methods only) and a reference backend that
can be created, reshaped, and read — establishing the always-green spine the op
tasks extend.

**Files:**
- Create: `src/main/java/org/jwcarman/netwerx/tensor/Tensor.java`
- Create: `src/main/java/org/jwcarman/netwerx/tensor/TensorFactory.java`
- Create: `src/main/java/org/jwcarman/netwerx/tensor/nd/NdArrayTensor.java`
- Create: `src/main/java/org/jwcarman/netwerx/tensor/nd/NdArrayTensorFactory.java`
- Test: `src/test/java/org/jwcarman/netwerx/tensor/nd/NdArrayTensorFactoryTest.java`

**Interface (this task only):**
```java
public interface Tensor<T extends Tensor<T>> {
    Shape shape();
    T reshape(int... dimensions);      // total size must match
    double valueAt(int... coordinates);// TEST/DEBUG accessor only — never on the NN hot path
    double item();                     // rank-0 (size 1) → scalar; else throws
    boolean isCloseTo(T other, double tolerance);
}
public interface TensorFactory<T extends Tensor<T>> {
    T zeros(int... shape);
    T filled(double value, int... shape);
    T of(int[] shape, double[] rowMajorData);   // data length must equal shape size
    T iota(int length);                          // 1-D 0,1,...,length-1
}
```

**Test-first:** `of([2,2],[1,2,3,4])` then `valueAt(1,0)==3.0`; `zeros(2,3)` all
0; `filled(7,2)` all 7; `iota(4).valueAt(2)==2.0`; `reshape` preserves row-major
order and rejects size mismatch (message names both sizes); `item()` on `of([1],[5])`
== 5.0 and on a size-4 tensor throws; `isCloseTo` true within tol, false outside.

**Implementation:** `NdArrayTensor` holds `Shape shape` + `double[] data`
(row-major). `reshape` shares/copies data with a new `Shape`. `valueAt`/`item`
read `data[shape.flatIndex(coords)]`. `NdArrayTensorFactory implements
TensorFactory<NdArrayTensor>`.

**Verify:** `mvn test -Dtest=NdArrayTensorFactoryTest` → PASS; `mvn test` green.
**Definition of Done:** build green; construction/read/reshape behavior verified.
**Commit:** `feat(tensor): add Tensor/TensorFactory interfaces and NdArrayTensor core`

---

### Task 3: Elementwise unary ops

Depends on: 2 Design ref: §4.2 (9–16)
**Goal:** Add pure elementwise unary kernels to the interface + backend.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`src/test/java/org/jwcarman/netwerx/tensor/nd/NdArrayTensorUnaryTest.java`

**Add to `Tensor`:** `T negate(); T exp(); T log(); T sqrt(); T abs(); T
reciprocal(); T pow(double exponent); T plus(double scalar); T times(double scalar);`

**Test-first:** value checks on a known tensor; **property tests:** `exp().log()`
≈ identity on positive inputs (tol 1e-9); `negate().negate()` == identity;
`times(2)` == `plus`-free doubling; shape preserved by all.

**Implementation:** each maps over `data` into a new `double[]` of the same shape.
No scalar visitor is exposed publicly — these are named kernels (design §4.2 ban).

**Verify:** `mvn test -Dtest=NdArrayTensorUnaryTest` → PASS.
**Definition of Done:** green; property tests hold (correctness signal).
**Commit:** `feat(tensor): add elementwise unary ops`

---

### Task 4: Elementwise binary ops + broadcasting engine

Depends on: 3 Design ref: §4.2 (1–6), §4.1 (NumPy broadcasting)
**Goal:** Broadcasting binary field ops — the first ops that combine two tensors.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorBinaryTest.java`

**Add to `Tensor`:** `T add(T o); T subtract(T o); T multiply(T o); T divide(T o);
T maximum(T o); T minimum(T o);` (all broadcast via `Shape.broadcast`).

**Test-first:** same-shape elementwise goldens; **broadcasting cases:** `(2,3) +
(3,)` broadcasts the row vector; `(2,1) * (1,3)` → `(2,3)` outer-product pattern;
incompatible shapes throw with both shapes in the message; `maximum`/`minimum`
elementwise selection.

**Implementation:** a private broadcasting iterator: compute `Shape.broadcast(a,b)`,
then for each output coordinate map back to each operand's coordinate (stride 0 on
broadcast axes). Keep it a single shared helper (`broadcastCombine(other,
DoubleBinaryOperator)`) — internal only, not public API.

**Verify:** `mvn test -Dtest=NdArrayTensorBinaryTest` → PASS.
**Definition of Done:** green; broadcasting matches NumPy on the tabulated cases.
**Commit:** `feat(tensor): add broadcasting elementwise binary ops`

---

### Task 5: Comparison + select ops (masks)

Depends on: 4 Design ref: §4.2 (7–8)
**Goal:** Boolean-as-`{0.0,1.0}` masks and `where` — needed later for ReLU
derivative, dropout, max-pool tie-masking.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorCompareTest.java`

**Add to `Tensor`:** `T greater(T o); T greaterEqual(T o); T equal(T o); T
where(T ifTrue, T ifFalse);` — `where` treats `this` as a 0/1 mask (nonzero == true),
all three broadcast.

**Test-first:** `greater` yields 1.0/0.0 elementwise; `where(mask, a, b)` selects;
broadcasting of a `(3,)` mask over `(2,3)`; `equal` uses exact equality (document
that callers needing tolerance compose `abs(sub) ≤ eps`).

**Verify:** `mvn test -Dtest=NdArrayTensorCompareTest` → PASS.
**Definition of Done:** green; mask + select semantics verified.
**Commit:** `feat(tensor): add comparison masks and where-select`

---

### Task 6: Axis reductions

Depends on: 4 Design ref: §4.2 (17–21)
**Goal:** Reductions along an axis with `keepDims` — the backbone of softmax, norm,
and loss reductions.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorReductionTest.java`

**Add to `Tensor`:** `T sum(int axis, boolean keepDims); T mean(int axis, boolean
keepDims); T max(int axis, boolean keepDims); T argMax(int axis, boolean keepDims);
T variance(int axis, boolean keepDims);`

**Test-first:** on a `(2,3)` tensor, `sum(axis=1,keepDims=true)` → shape `(2,1)`
with row sums; `keepDims=false` → shape `(2,)`; `argMax` returns index-as-double;
`variance` matches population variance `mean((x-μ)^2)`; **rank-3** axis test proves
the axis is applied correctly (reduce middle axis of `(2,3,4)` → `(2,4)`);
out-of-range axis throws naming the axis and rank. (`min` is intentionally absent:
composed as `negate().max(...).negate()` — document this.)

**Verify:** `mvn test -Dtest=NdArrayTensorReductionTest` → PASS.
**Definition of Done:** green; rank-3 axis correctness verified (correctness signal).
**Commit:** `feat(tensor): add axis reductions with keepDims`

---

### Task 7: `matmul` (batched, rank ≥ 2) — with EJML oracle

Depends on: 4 Design ref: §4.2 (22), §7 Q4
**Goal:** Batched matrix multiply, cross-checked against EJML.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorMatmulTest.java`

**Add to `Tensor`:** `T matmul(T other);` — last two axes are the matrix; leading
axes broadcast (batch). **Rank ≥ 2 required** (no rank-1 auto-promotion): a rank-1
operand throws with a "reshape to rank ≥ 2" message. Inner-dimension mismatch throws
naming both shapes.

**Test-first:**
- 2×2 golden by hand.
- **Oracle:** random `(m,k)·(k,n)` for several sizes, compare to
  `SimpleMatrix.mult` within 1e-9 (this is the correctness signal — an independent
  implementation).
- Batched: `(4,2,3)·(4,3,5)` → `(4,2,5)`; broadcast batch `(1,2,3)·(4,3,5)` →
  `(4,2,5)`.
- rank-1 input and inner-dim mismatch both throw with informative messages.

**Implementation:** for each broadcast batch index, standard triple-loop GEMM over
the trailing 2-D slices into the output buffer. (A future EJML/Vector backend will
override this; the reference impl stays plain.)

**Verify:** `mvn test -Dtest=NdArrayTensorMatmulTest` → PASS.
**Definition of Done:** green; EJML oracle agreement across random sizes.
**Commit:** `feat(tensor): add batched matmul with rank>=2 contract`

---

### Task 8: Shape / movement ops

Depends on: 2 Design ref: §4.2 (23–29)
**Goal:** Structural rearrangement: `permute`, `broadcastTo`, `slice`, `concat`,
`stack`, `pad` (`reshape` already exists).

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorMovementTest.java`

**Add to `Tensor`:** `T permute(int... order); T broadcastTo(int... shape); T
slice(int axis, int start, int end); T pad(int axis, int before, int after);` plus
statics/instance `T concat(List<T> parts, int axis); T stack(List<T> parts, int
axis);` (choose instance form `concat(List, axis)` for CRTP simplicity, or a
`Tensors` helper — keep it consistent and documented).

**Test-first:** `permute` of `(2,3)` with order `[1,0]` equals transpose (verify vs
manual); `permute` on `(2,3,4)` order `[2,0,1]` → `(4,2,3)` with correct values;
`pad(axis=1,before=1,after=2)` on `(2,2)` → `(2,5)` with zeros in the pads and
originals centered (this op is required for conv later — test it now); `slice`
extracts the half-open range; `concat` along an axis sums that axis's extent;
`stack` adds a new axis; invalid `permute` order (not a permutation) throws.

**Verify:** `mvn test -Dtest=NdArrayTensorMovementTest` → PASS.
**Definition of Done:** green; `pad` and `permute` value-correctness verified.
**Commit:** `feat(tensor): add permute/broadcastTo/slice/concat/stack/pad`

---

### Task 9: Indexing — gather / oneHot / scatter / scatterAdd

Depends on: 2 Design ref: §4.2 (30, 33)
**Goal:** Read-at-index and write/accumulate-at-index — needed later for
embeddings, one-hot targets, and max-pool/embedding backward.

**Files:** Modify `Tensor.java`, `NdArrayTensor.java`; Test:
`.../nd/NdArrayTensorIndexingTest.java`

**Add to `Tensor`:** `T gather(T indices, int axis); T oneHot(int numClasses); T
scatter(T indices, T updates, int axis); T scatterAdd(T indices, T updates, int
axis);`

**Test-first:** `gather` picks rows/cols by integer indices along the axis; `oneHot`
of `[0,2]` with `numClasses=3` → `[[1,0,0],[0,0,1]]`; `scatter` writes updates at
indices; **`scatterAdd` accumulates** when indices repeat (the property that
distinguishes it from `scatter` — the correctness signal, since embedding backward
relies on it); index out of range throws naming the bound.

**Verify:** `mvn test -Dtest=NdArrayTensorIndexingTest` → PASS.
**Definition of Done:** green; `scatterAdd` accumulation-on-repeat verified.
**Commit:** `feat(tensor): add gather/oneHot/scatter/scatterAdd`

---

### Task 10: Reproducible RNG on the factory

Depends on: 2 Design ref: §4.1 (`random`), §4.2 (32 bernoulli)
**Goal:** Seeded, reproducible bulk random tensors — the dropout-mask and
weight-init source (replaces the banned scalar `map(random.next…)`).

**Files:** Create `src/main/java/org/jwcarman/netwerx/tensor/Distribution.java`;
Modify `TensorFactory.java`, `NdArrayTensorFactory.java`; Test:
`.../nd/NdArrayTensorRandomTest.java`

**Add:** `enum Distribution { UNIFORM, STANDARD_NORMAL }` and to `TensorFactory`:
`T random(Distribution dist, long seed, int... shape); T bernoulli(double p, long
seed, int... shape);`

**Test-first:** **reproducibility** — same seed → identical tensors, different seed
→ different (the key correctness signal for a loop: determinism); `bernoulli(p)`
produces only 0.0/1.0 and, over a large sample, mean ≈ `p` within a loose tolerance;
`STANDARD_NORMAL` large-sample mean ≈ 0, variance ≈ 1 (loose tol); shapes correct.

**Implementation:** back each call with a `java.util.random.RandomGenerator`
seeded by `seed` (e.g. `RandomGeneratorFactory` / `SplittableRandom`). Fill a
`double[]` in row-major order.

**Verify:** `mvn test -Dtest=NdArrayTensorRandomTest` → PASS.
**Definition of Done:** green; same-seed reproducibility verified.
**Commit:** `feat(tensor): add seeded RNG tensor creation (uniform/normal/bernoulli)`

---

### Task 11: `TensorContract` reusable test kit + validation hardening

Depends on: 1–10 Design ref: §4.2 (whole SPI), §7 Q5 (always-on validation)
**Goal:** Freeze the interface's semantics as an **abstract, backend-agnostic test
suite** that any future backend (EJML, Vector API, DJL) must pass — and centralize
the always-on shape-validation/error-message guarantees.

**Files:**
- Create: `src/test/java/org/jwcarman/netwerx/tensor/TensorContract.java` (abstract;
  a `protected abstract TensorFactory<T> factory();` template method + one
  `@Nested`/`@Test` per op-group semantic law and error-message contract).
- Create: `src/test/java/org/jwcarman/netwerx/tensor/nd/NdArrayTensorContractTest.java`
  (extends `TensorContract`, returns `new NdArrayTensorFactory()`).

**Test-first / content:** move the *semantic laws* (broadcasting, `exp∘log`,
reduction axis correctness, `matmul` associativity on conformable shapes,
`scatterAdd` accumulation) and the *validation contract* (every shape-mismatch op
throws `IllegalArgumentException` with both shapes in the message; bad axis names
the axis; matmul rejects rank-1) into `TensorContract` so they are asserted against
*any* backend, not just `NdArrayTensor`.

**Verify:** `mvn test -Dtest=NdArrayTensorContractTest` → PASS; then **full gate**
`mvn test` → all green.
**Definition of Done:** the contract suite passes for `NdArrayTensor`; the milestone
is complete and the Tensor library is independently validated. This suite becomes
the acceptance test for every future backend.
**Commit:** `test(tensor): add backend-agnostic TensorContract suite`

---

## Milestone exit criteria

- `mvn test` green with the full `tensor` + `tensor.nd` suites and the
  `TensorContract` kit passing.
- All 33 primitive ops (design §4.2) implemented on `NdArrayTensor`, each with a
  correctness signal (oracle, property, or golden) — not just a smoke test.
- No scalar element-visitor is exposed on the public `Tensor` API (only `valueAt`
  for tests/debug); all ops are named bulk kernels.
- **Next:** write `2026-07-06-milestone-2-differentiable-core.md` (gradient-check
  harness + `DifferentiableFunction`/`Pass`/`Parameter` + `Affine` + activations),
  which builds directly on this library.
```
