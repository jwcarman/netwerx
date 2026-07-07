package org.jwcarman.netwerx.tensor;

/**
 * An immutable N-dimensional array of {@code double} values and the vocabulary of bulk operations
 * over it. The type parameter is the concrete backend's own type (the curiously recurring template
 * pattern), so operations return the same backend type without casts.
 *
 * <p>This task establishes only the structural core: shape access, reshaping, element reads for
 * tests and debugging, scalar extraction, and approximate comparison. The numerical op-groups
 * (unary, binary, reductions, matmul, movement, indexing) are layered on in later tasks.</p>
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

}
