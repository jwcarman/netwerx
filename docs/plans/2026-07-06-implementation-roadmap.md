# Netwerx redesign — implementation roadmap

**Design of record:** [`2026-07-06-tensor-differentiable-functions-design.md`](./2026-07-06-tensor-differentiable-functions-design.md) (v4).
Every task doc references specific `§` sections of that design.

This roadmap sequences the build into **milestones**, each a self-contained task
doc of atomic, loop-executable tasks. It is written for **agentic loop execution**
(one task per iteration, independently verifiable) and states the conventions every
task inherits so individual tasks don't restate them.

---

## Milestones (dependency order)

| M | Milestone | Task doc | Depends on | Why it's a clean unit |
|---|-----------|----------|------------|-----------------------|
| **1** | **Tensor abstraction library** | [`2026-07-06-milestone-1-tensor-library.md`](./2026-07-06-milestone-1-tensor-library.md) | — | Zero NN concepts. Verifiable in isolation against EJML/hand-computed oracles + property tests. |
| 2 | Differentiable-function core + gradient-check harness | *(to be written when M1 lands)* | M1 | `Tensor` exists → build `DifferentiableFunction`/`Pass`/`Parameter`, `Affine`, activations. The finite-difference gradient checker is the confidence backbone for every backward. |
| 3 | Loss, optimizer, training sweep | *(later)* | M2 | `SoftmaxCrossEntropy`, `AdamW`, size-weighted sub-batch merge, end-to-end "loss decreases" tests. |
| 4 | Mode-dependent links + `freeze()` lowering | *(later)* | M3 | `Dropout`, `BatchNorm`, the introspectable IR + peephole passes, the `frozen ≈ softmax(forward EVAL)` law. |
| 5 | End-to-end validation + migration | *(later)* | M4 | Port an existing example (Titanic) onto the new stack; parity-test vs the old Matrix path; retire old code. |
| 6 | Conv / RNN (contract validation) | *(later)* | M5 | Explicitly YAGNI-deferred in the design; added when scoped. |

Each milestone doc is written **only when its predecessor lands**, so downstream
task detail is never guessed ahead of the interfaces it depends on (YAGNI, and it
keeps the loop from executing against stale assumptions).

---

## Loop-engineering conventions (apply to every task in every milestone)

These are the state-of-the-art practices the tasks are built around. They exist so
a loop agent can execute a task **independently and know it did the right thing**.

1. **Atomic, single-responsibility tasks.** One behavior per task, completable and
   verifiable in a single iteration. If a task needs a paragraph to describe its
   scope, split it.
2. **Test-first (TDD).** Write the failing test before the implementation — the
   test *is* the executable spec of "correct." A task is not "done because the code
   looks right"; it is done because a previously-failing test now passes and the
   whole suite stays green.
3. **Objective completion gate.** Every task ends with a deterministic command whose
   pass/fail is unambiguous: `mvn test` (full suite) green. No human judgment in the
   loop's stopping condition.
4. **Verification beyond the unit test, where correctness is subtle.** Numerical code
   is cross-checked against an independent **oracle** (EJML for `matmul`,
   hand-computed goldens) and **property tests** (shape invariants, broadcasting
   laws, `exp∘log ≈ id`). From M2 onward, every hand-derived `backward` is validated
   by a **finite-difference gradient check** — the single most important "am I
   right" signal for autodiff.
5. **Always-green build.** Each task grows the public interface *and* its reference
   implementation *and* its tests together (a vertical slice), so `main` compiles and
   passes after every task. Never leave an abstract method unimplemented "for a later
   task."
6. **Dependency-forward ordering.** A task only uses what earlier tasks already
   built. The loop never needs to look ahead.
7. **One commit per task.** Small, revertible, bisectable. Message form:
   `feat(<area>): <behavior>` (or `test:`/`refactor:`), ending with the trailer:
   ```
   Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
   ```
8. **Context anchoring.** Each task cites the exact design `§` it implements, so each
   iteration re-grounds against the design of record and resists drift.
9. **Definition of Done + "how you know you're right"** are stated per task. The DoD
   is the loop's stop condition; the "how you know" names the oracle/property/parity
   check that makes correctness objective.
10. **Scope guardrail (YAGNI).** Build exactly what the task's acceptance criteria
    require — no scaffolding for future tasks, no speculative generality.

### Repository conventions (inherited, never restated per task)

- **Java 23, preview features enabled** (configured in `pom.xml`; no extra flags for
  `mvn`). Records and `sealed` hierarchies are used freely.
- **Test style (`~/CLAUDE-java.md`):** JUnit 5 with snake_case method names,
  `@DisplayNameGeneration(ReplaceUnderscores.class)`, and `@Nested` classes grouping
  behavior axes. AssertJ (`assertThat`) for assertions.
- **No star imports. No `@SuppressWarnings`. No fully-qualified type names in code**
  (import and use the simple name). Fix the underlying issue rather than suppress.
- **Oracle available:** `org.ejml:ejml-simple` (0.44) is on the classpath — use
  `SimpleMatrix` in tests to cross-check rank-2 `matmul` and other linear algebra.
- **Commands:** full gate `mvn test`; single class `mvn test -Dtest=ClassName`;
  single method `mvn test -Dtest=ClassName#method_name`.

### Per-task shape (the template every task follows)

```
### Task N: <title>
Depends on: <task ids>   Design ref: <§>
Goal: <one sentence>
Files: Create / Modify / Test — exact paths
Test-first: the concrete failing test (or precise spec of it)
Implementation: signatures, math, oracle/algorithm notes
Verify: exact command + expected result
Definition of Done: green gate + the correctness signal
Commit: message
```
