package org.jwcarman.netwerx.tensor;

/**
 * An immutable N-dimensional array of {@code double} values and the vocabulary of bulk operations
 * over it. The type parameter is the concrete backend's own type (the curiously recurring template
 * pattern), so operations return the same backend type without casts.
 *
 * <p>The interface covers structural access (shape, reshape, element reads, scalar extraction,
 * approximate comparison) together with the numerical op-groups. Elementwise numerical ops
 * propagate IEEE 754 results rather than validating their domain: {@code log(0)} is
 * {@code -Infinity}, {@code log} and {@code sqrt} of a negative value are {@code NaN}, and
 * {@code reciprocal(±0.0)} is {@code ±Infinity}. Every backend must match this behavior so the
 * reference backend can serve as a correctness oracle.</p>
 *
 * @param <T> the concrete tensor type
 */
public interface Tensor<T extends Tensor<T>> {

    /**
     * @return the shape of this tensor
     */
    Shape shape();

    /**
     * Returns a view of the same elements (row-major order preserved) with a new shape.
     *
     * @param dimensions the new dimensions; their product must equal this tensor's element count
     * @return the reshaped tensor
     * @throws IllegalArgumentException if the new element count differs from the current one
     */
    T reshape(int... dimensions);

    /**
     * Reads a single element by coordinate. Intended for tests and debugging only, never for the
     * neural-network hot path.
     *
     * @param coordinates one coordinate per axis
     * @return the element at those coordinates
     * @throws IllegalArgumentException if the coordinates do not address a valid element
     */
    double valueAt(int... coordinates);

    /**
     * Extracts the single value of a size-one tensor.
     *
     * @return the sole element
     * @throws IllegalStateException if this tensor does not have exactly one element
     */
    double item();

    /**
     * Tests whether every corresponding element of this tensor and {@code other} differs by no more
     * than {@code tolerance}. Tensors of different shapes are never close.
     *
     * @param other     the tensor to compare against
     * @param tolerance the maximum allowed absolute difference per element
     * @return {@code true} if the shapes match and all elements are within tolerance
     */
    boolean isCloseTo(T other, double tolerance);

    // -------------------------------------------------------------------------
    // Elementwise unary ops — each returns a new tensor of the same shape.
    // -------------------------------------------------------------------------

    /**
     * @return the elementwise negation
     */
    T negate();

    /**
     * @return the elementwise natural exponential
     */
    T exp();

    /**
     * @return the elementwise natural logarithm
     */
    T log();

    /**
     * @return the elementwise square root
     */
    T sqrt();

    /**
     * @return the elementwise absolute value
     */
    T abs();

    /**
     * @return the elementwise multiplicative inverse ({@code 1 / x})
     */
    T reciprocal();

    /**
     * @param exponent the power to raise each element to
     * @return the elementwise power
     */
    T pow(double exponent);

    /**
     * @param scalar the value to add to each element
     * @return the elementwise sum with a scalar
     */
    T plus(double scalar);

    /**
     * @param scalar the value to multiply each element by
     * @return the elementwise product with a scalar
     */
    T times(double scalar);

    // -------------------------------------------------------------------------
    // Elementwise binary ops — the operands are broadcast against each other
    // using NumPy's rule (see Shape.broadcast) and the result takes the
    // broadcast shape. Incompatible shapes throw IllegalArgumentException.
    // -------------------------------------------------------------------------

    /**
     * @param other the tensor to add, broadcast against this one
     * @return the elementwise sum
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T add(T other);

    /**
     * @param other the tensor to subtract, broadcast against this one
     * @return the elementwise difference ({@code this - other})
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T subtract(T other);

    /**
     * @param other the tensor to multiply, broadcast against this one
     * @return the elementwise product
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T multiply(T other);

    /**
     * @param other the divisor, broadcast against this one
     * @return the elementwise quotient ({@code this / other})
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T divide(T other);

    /**
     * @param other the tensor to compare, broadcast against this one
     * @return the elementwise maximum
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T maximum(T other);

    /**
     * @param other the tensor to compare, broadcast against this one
     * @return the elementwise minimum
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T minimum(T other);

    // -------------------------------------------------------------------------
    // Comparison + select — comparisons produce boolean masks encoded as
    // {0.0, 1.0}; where() consumes such a mask. All broadcast (see Shape.broadcast).
    // -------------------------------------------------------------------------

    /**
     * @param other the tensor to compare, broadcast against this one
     * @return {@code 1.0} where this element is strictly greater than the other, else {@code 0.0}
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T greater(T other);

    /**
     * @param other the tensor to compare, broadcast against this one
     * @return {@code 1.0} where this element is greater than or equal to the other, else {@code 0.0}
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T greaterEqual(T other);

    /**
     * Exact elementwise equality using numeric {@code ==} (so {@code -0.0} equals {@code 0.0} and
     * {@code NaN} equals nothing). Callers needing a tolerance compose it explicitly, for example
     * {@code eps.greaterEqual(a.subtract(b).abs())}.
     *
     * @param other the tensor to compare, broadcast against this one
     * @return {@code 1.0} where the elements are exactly equal, else {@code 0.0}
     * @throws IllegalArgumentException if the shapes are not broadcast-compatible
     */
    T equal(T other);

    /**
     * Selects elementwise from {@code ifTrue} or {@code ifFalse} using this tensor as a mask: any
     * nonzero mask element selects {@code ifTrue}, zero selects {@code ifFalse} (a {@code NaN} mask
     * element is nonzero and selects {@code ifTrue}). The mask, {@code ifTrue}, and
     * {@code ifFalse} are all broadcast together.
     *
     * @param ifTrue  the values chosen where the mask is nonzero
     * @param ifFalse the values chosen where the mask is zero
     * @return the selected values, of the broadcast shape
     * @throws IllegalArgumentException if the three shapes are not broadcast-compatible
     */
    T where(T ifTrue, T ifFalse);

    // -------------------------------------------------------------------------
    // Axis reductions — reduce one axis. keepDims=true retains that axis with
    // extent 1 (handy for broadcasting the result back); keepDims=false drops
    // it. Reducing the only axis of a 1-D tensor yields a size-1 tensor.
    // Negative axes are NOT supported (no last-axis shorthand) and throw.
    // (min is intentionally absent: compose as negate().max(axis).negate().)
    // -------------------------------------------------------------------------

    /**
     * @param axis     the axis to reduce
     * @param keepDims whether to retain the reduced axis with extent 1
     * @return the sum along the axis
     * @throws IllegalArgumentException if the axis is out of range
     */
    T sum(int axis, boolean keepDims);

    /**
     * @param axis     the axis to reduce
     * @param keepDims whether to retain the reduced axis with extent 1
     * @return the arithmetic mean along the axis
     * @throws IllegalArgumentException if the axis is out of range
     */
    T mean(int axis, boolean keepDims);

    /**
     * @param axis     the axis to reduce
     * @param keepDims whether to retain the reduced axis with extent 1
     * @return the maximum along the axis; {@code NaN} propagates (any {@code NaN} in the axis yields
     *         {@code NaN}), consistent with the elementwise {@code maximum} op
     * @throws IllegalArgumentException if the axis is out of range
     */
    T max(int axis, boolean keepDims);

    /**
     * @param axis     the axis to reduce
     * @param keepDims whether to retain the reduced axis with extent 1
     * @return the index of the maximum along the axis (as a {@code double}); the first index wins ties
     * @throws IllegalArgumentException if the axis is out of range
     */
    T argMax(int axis, boolean keepDims);

    /**
     * @param axis     the axis to reduce
     * @param keepDims whether to retain the reduced axis with extent 1
     * @return the population variance along the axis ({@code mean((x - mean)^2)})
     * @throws IllegalArgumentException if the axis is out of range
     */
    T variance(int axis, boolean keepDims);

    // -------------------------------------------------------------------------
    // Matrix multiplication — the last two axes form the matrix; any leading
    // axes are batch axes that broadcast (NumPy rule). Both operands must be
    // rank >= 2 (no rank-1 auto-promotion); reshape a vector first.
    // -------------------------------------------------------------------------

    /**
     * Batched matrix multiply. The last two axes of each operand are the matrix ({@code (m, k)} and
     * {@code (k, n)} → {@code (m, n)}); leading axes are batch axes broadcast against each other.
     *
     * @param other the right-hand operand, rank >= 2
     * @return the product, of shape {@code (batch..., m, n)}
     * @throws IllegalArgumentException if either operand is rank &lt; 2, the inner dimensions do not
     *                                  match, or the batch axes are not broadcast-compatible
     */
    T matmul(T other);

}
